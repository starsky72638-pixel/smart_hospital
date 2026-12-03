#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WHO ICD-11 数据获取脚本（数据层专用，不涉及 RAG / Embedding / Milvus / Agent）。

职责（严格遵守数据规划）：
  1. 通过 OAuth2 client_credentials 获取 Access Token；
  2. 递归抓取 ICD-11 MMS（默认 2026-01 / zh）**全部**实体；
  3. 把每个实体的**原始 JSON-LD 响应**原样保存到 rag-raw/who_icd11/<release>/<lang>/raw/；
  4. 生成 manifest.json（source / release / language / api_version / license / file_hash 等）；
  5. 支持 --test（只验证凭据与 API 连通，不下载）、--limit（限量试跑）、断点续传、
     限速、401 自动刷新 token、429/5xx 指数退避重试。

凭据来源（二选一，绝不写死在源码里）：
  - 环境变量 WHO_ICD_CLIENT_ID / WHO_ICD_CLIENT_SECRET
  - 项目根目录 .env（该文件已被 .gitignore 忽略）

Client Secret 安全要求：脚本绝不打印 secret 或完整 token，日志只显示掩码。

用法示例：
  python scripts/who_icd11/fetch_icd11.py --test          # 只验证凭据与连通
  python scripts/who_icd11/fetch_icd11.py --limit 200     # 试跑 200 个实体
  python scripts/who_icd11/fetch_icd11.py                 # 全量抓取（可断点续传）
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# ---- 常量（来自 WHO ICD-API 官方文档 v2）----
TOKEN_ENDPOINT = "https://icdaccessmanagement.who.int/connect/token"
API_BASE = "https://id.who.int"
API_VERSION = "v2"
DEFAULT_RELEASE = "2026-01"
DEFAULT_LANG = "zh"
DEFAULT_LINEARIZATION = "mms"

USER_AGENT = "smart-hospital-rag-data/1.0 (WHO ICD-11 API client; academic research)"

# 官方文档：ICD-11 MMS 采用线性化接口，linearizationname=mms
MMS_ROOT_URL = (
    f"{API_BASE}/icd/release/11/{DEFAULT_RELEASE}/{DEFAULT_LINEARIZATION}"
)


# =====================================================================
# 配置与凭据
# =====================================================================

def project_root() -> Path:
    """项目根目录：scripts/who_icd11/ 上溯两级。"""
    return Path(__file__).resolve().parents[2]


def load_dotenv(path: Path) -> dict[str, str]:
    """极简 .env 解析（显式 UTF-8 读取，规避 python-dotenv 在中文 Windows 上的 GBK 问题）。

    仅支持 `KEY=VALUE`、`#` 注释、空行、可选 `export ` 前缀，双/单引号会被剥离。
    """
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:]
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def resolve_credentials(env_path: Path | None) -> tuple[str, str]:
    """解析 Client ID / Secret：优先环境变量，其次 .env。缺失则给出清晰指引。"""
    client_id = os.environ.get("WHO_ICD_CLIENT_ID", "").strip()
    client_secret = os.environ.get("WHO_ICD_CLIENT_SECRET", "").strip()

    if not (client_id and client_secret):
        env_file = env_path or (project_root() / ".env")
        dot = load_dotenv(env_file)
        client_id = client_id or dot.get("WHO_ICD_CLIENT_ID", "").strip()
        client_secret = client_secret or dot.get("WHO_ICD_CLIENT_SECRET", "").strip()

    if not (client_id and client_secret):
        hint = (
            "未找到 WHO ICD-11 凭据。请二选一设置（不要把 Secret 发到聊天记录）：\n"
            "  1) 编辑项目根目录 .env，加入两行：\n"
            "       WHO_ICD_CLIENT_ID=<你的 client_id>\n"
            "       WHO_ICD_CLIENT_SECRET=<你的 client_secret>\n"
            "  2) 或设置环境变量（CMD，持久化）：\n"
            "       setx WHO_ICD_CLIENT_ID \"<你的 client_id>\"\n"
            "       setx WHO_ICD_CLIENT_SECRET \"<你的 client_secret>\"\n"
            "设置后重新运行本脚本。"
        )
        raise SystemExit(hint)
    return client_id, client_secret


# =====================================================================
# WHO ICD-11 API 客户端
# =====================================================================

def _mask(s: str, keep: int = 4) -> str:
    if not s:
        return "(空)"
    if len(s) <= keep:
        return "*" * len(s)
    return s[:keep] + "*" * (len(s) - keep)


def get_access_token(client_id: str, client_secret: str) -> tuple[str, float]:
    """OAuth2 client_credentials 换取 Access Token，返回 (token, 过期时间戳)。

    先尝试 body 传 client_id/secret，失败再用 Basic Auth 兜底（WHO 两种写法都见过）。
    """
    base_payload = {
        "grant_type": "client_credentials",
        "scope": "icdapi_access",
    }
    basic = base64.b64encode(
        f"{client_id}:{client_secret}".encode("utf-8")
    ).decode("ascii")

    attempts = [
        # 方式 1：body 携带 client_id / client_secret
        {
            "headers": {"Content-Type": "application/x-www-form-urlencoded",
                        "User-Agent": USER_AGENT},
            "body": urllib.parse.urlencode(
                {**base_payload, "client_id": client_id, "client_secret": client_secret}
            ).encode("utf-8"),
        },
        # 方式 2：Basic Auth
        {
            "headers": {"Content-Type": "application/x-www-form-urlencoded",
                        "Authorization": f"Basic {basic}",
                        "User-Agent": USER_AGENT},
            "body": urllib.parse.urlencode(base_payload).encode("utf-8"),
        },
    ]

    last_err: Exception | None = None
    for idx, att in enumerate(attempts, 1):
        req = urllib.request.Request(
            TOKEN_ENDPOINT, data=att["body"], method="POST", headers=att["headers"]
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            token = data.get("access_token")
            if not token:
                raise RuntimeError(f"响应缺少 access_token，字段: {list(data.keys())}")
            expires_in = float(data.get("expires_in", 3600))
            return token, time.time() + expires_in
        except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError) as e:
            last_err = e
            # 仅当是凭据格式问题时才尝试下一种方式
            if isinstance(e, urllib.error.HTTPError) and e.code not in (400, 401):
                raise
            continue

    raise RuntimeError(f"获取 Access Token 失败（已尝试 body 与 Basic Auth）: {last_err}")


class IcdClient:
    """带自动刷新 token 的 ICD-11 API 客户端（线程安全，可多线程并发抓取）。"""

    def __init__(self, client_id: str, client_secret: str, lang: str):
        self._client_id = client_id
        self._client_secret = client_secret
        self.lang = lang
        self._token: str | None = None
        self._token_exp = 0.0
        self._lock = threading.Lock()

    def _ensure_and_get_token(self) -> str:
        """确保 token 有效并返回（提前 60 秒刷新）。"""
        with self._lock:
            if not self._token or time.time() >= self._token_exp - 60:
                self._token, self._token_exp = get_access_token(
                    self._client_id, self._client_secret
                )
            return self._token

    def _force_refresh(self) -> str:
        with self._lock:
            self._token, self._token_exp = get_access_token(
                self._client_id, self._client_secret
            )
            return self._token

    def get_json(self, url: str, retries: int = 5) -> dict:
        """GET 一个实体并解析 JSON。401 自动刷新 token 重试；429/5xx 指数退避。"""
        url = _to_https(url)
        last_err: Exception | None = None
        for attempt in range(retries):
            token = self._ensure_and_get_token()
            req = urllib.request.Request(url, method="GET", headers={
                "Authorization": f"Bearer {token}",
                "API-Version": API_VERSION,
                "Accept": "application/json",
                "Accept-Language": self.lang,
                "User-Agent": USER_AGENT,
            })
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 401:
                    # token 失效：强制刷新后重试
                    self._force_refresh()
                    continue
                if e.code in (429, 500, 502, 503, 504):
                    _backoff_sleep(attempt)
                    continue
                raise
            except urllib.error.URLError as e:
                last_err = e
                _backoff_sleep(attempt)
                continue
        raise RuntimeError(f"GET {url} 失败（重试 {retries} 次）: {last_err}")


def _to_https(url: str) -> str:
    if url.startswith("http://"):
        return "https://" + url[len("http://"):]
    return url


def _backoff_sleep(attempt: int) -> None:
    time.sleep(min(2 ** attempt, 20))


# =====================================================================
# 实体解析
# =====================================================================

def entity_id(url: str) -> str:
    """从实体 URL 提取 id（最后一段路径），并清洗 query/fragment 与非法文件名字符。"""
    for sep in ("?", "#"):
        if sep in url:
            url = url.split(sep, 1)[0]
    eid = url.rstrip("/").rsplit("/", 1)[-1]
    for ch in '<>:"/\\|?*':
        eid = eid.replace(ch, "_")
    return eid


def child_urls(entity: dict) -> list[str]:
    return [_to_https(u) for u in entity.get("child", []) if isinstance(u, str)]


def extract_meta(entity: dict) -> dict:
    """从原始 JSON-LD 提取索引元数据（不改变原始数据）。"""
    title = entity.get("title", {})
    title_val = title.get("@value") if isinstance(title, dict) else None
    def _ids(urls):
        if not isinstance(urls, list):
            return []
        return [entity_id(u) for u in urls if isinstance(u, str)]
    return {
        "code": entity.get("code"),
        "title": title_val,
        "parent_ids": _ids(entity.get("parent")),
        "child_ids": _ids(entity.get("child")),
        "synonym_count": len(entity.get("synonym", [])) if isinstance(entity.get("synonym"), list) else 0,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# =====================================================================
# 抓取主流程（BFS + 断点续传 + 多线程并发）
# =====================================================================

def fetch_one(
    client: IcdClient, url: str, raw_dir: Path, resume: bool, delay: float
) -> tuple[dict, list[str], bool] | None:
    """抓取单个实体并落盘。返回 (实体索引, 子节点URL列表, 是否新抓)；失败返回 None。

    整个流程（网络请求 + 落盘 + 元数据提取 + 哈希）都包在 try 里，
    任何单个实体失败都只记录告警并返回 None，绝不中断整体抓取。
    """
    eid = entity_id(url)
    out_file = raw_dir / f"{eid}.json"
    try:
        entity: dict | None = None
        is_new = False

        if resume and out_file.is_file():
            try:
                entity = json.loads(out_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                entity = None

        if entity is None:
            entity = client.get_json(url)
            out_file.write_text(
                json.dumps(entity, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            is_new = True
            if delay:
                time.sleep(delay)

        meta = extract_meta(entity)
        entry = {
            "entity_id": eid,
            "code": meta["code"],
            "title": meta["title"],
            "parent_ids": meta["parent_ids"],
            "child_ids": meta["child_ids"],
            "file": f"raw/{eid}.json",
            "sha256": sha256_file(out_file),
        }
        return entry, child_urls(entity), is_new
    except Exception as e:  # noqa: BLE001 - 单个实体失败不应中断整体
        print(f"[warn] 抓取失败 {url}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


def fetch_all(
    client: IcdClient,
    raw_dir: Path,
    resume: bool = True,
    limit: int | None = None,
    delay: float = 0.02,
    workers: int = 4,
    batch_size: int = 200,
) -> tuple[list[dict], dict]:
    """并发 BFS 遍历整个 MMS 线性化树，保存原始 JSON，返回 (实体索引, 统计)。

    采用「限批次并发」：每轮最多取 batch_size 个未去重 URL 交给线程池并发抓取，
    抓完后把子节点并入待抓队列。限制单批大小，避免某层 BFS 展开出海量节点时
    一次性堆积过多任务导致资源压力（此前实测 pending 达 5000+ 时进程崩溃）。
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    pending: deque[str] = deque([MMS_ROOT_URL])
    entries: list[dict] = []
    stats = {"fetched_new": 0, "resumed_existing": 0, "with_code": 0}
    stop = False
    round_no = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending and not stop:
            # 取出本批（最多 batch_size 个未去重 URL）
            batch: list[str] = []
            while pending and len(batch) < batch_size:
                url = pending.popleft()
                eid = entity_id(url)
                if eid not in seen:
                    seen.add(eid)
                    batch.append(url)
            if not batch:
                continue

            # 并发抓取本批
            results = list(
                pool.map(lambda u: fetch_one(client, u, raw_dir, resume, delay), batch)
            )

            # 主线程串行聚合 + 收集子节点
            for res in results:
                if res is None:
                    continue
                entry, children, is_new = res
                entries.append(entry)
                if is_new:
                    stats["fetched_new"] += 1
                else:
                    stats["resumed_existing"] += 1
                if entry["code"]:
                    stats["with_code"] += 1
                for c in children:
                    cid = entity_id(c)
                    if cid not in seen:
                        pending.append(c)
                if limit is not None and stats["fetched_new"] >= limit:
                    stop = True
                    break

            round_no += 1
            print(f"[progress #{round_no}] 已处理 {len(entries)}，"
                  f"新抓 {stats['fetched_new']}，续传 {stats['resumed_existing']}，"
                  f"待抓 {len(pending)}", flush=True)

    if limit is not None and stats["fetched_new"] >= limit:
        print(f"[stop] 已达到 --limit={limit}，停止抓取新实体。", flush=True)
    return entries, stats


# =====================================================================
# manifest
# =====================================================================

def build_manifest(
    raw_dir: Path,
    manifest_path: Path,
    release: str,
    lang: str,
    linearization: str,
    entries: list[dict],
    stats: dict,
) -> None:
    manifest = {
        "source": "World Health Organization (WHO) — ICD-11 API",
        "source_url": MMS_ROOT_URL,
        "release": release,
        "linearization": linearization,
        "language": lang,
        "language_iso": lang,
        "api_version": API_VERSION,
        "token_endpoint": TOKEN_ENDPOINT,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "license": (
            "WHO ICD-API License Agreement (账号持有者已在 https://icd.who.int/icdapi 接受)。"
            "ICD-11 分类内容 © WHO，按 WHO 使用条款发布（官方注明 CC BY-ND 3.0 IGO）。"
        ),
        "license_note": (
            "在二次分发/商用前，请以 WHO 官方条款为准自行复核；本清单仅记录已知信息。"
        ),
        "stats": {
            "total_entities": len(entries),
            "entities_with_code": stats["with_code"],
            "fetched_new": stats["fetched_new"],
            "resumed_existing": stats["resumed_existing"],
        },
        "entities": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[manifest] 已写入 {manifest_path}（{len(entries)} 个实体）")


# =====================================================================
# --test 模式：只验证凭据与 API 连通
# =====================================================================

def run_test(client: IcdClient) -> None:
    print("== WHO ICD-11 API 连通性测试 ==")
    print("[1/3] 获取 Access Token ...")
    token = client._ensure_and_get_token()
    print(f"      token 已获取，掩码: {_mask(token)}，"
          f"过期于 {datetime.fromtimestamp(client._token_exp).isoformat()}")
    print(f"[2/3] 抓取 MMS 根实体 {MMS_ROOT_URL} ...")
    root = client.get_json(MMS_ROOT_URL)
    title = root.get("title", {})
    title_val = title.get("@value") if isinstance(title, dict) else "(无标题)"
    print(f"      根实体标题: {title_val}")
    children = child_urls(root)
    print(f"      根实体子节点（章节）数: {len(children)}")
    print("[3/3] 抽样抓取前 3 个子章节 ...")
    for cu in children[:3]:
        ch = client.get_json(cu)
        ct = ch.get("title", {})
        ct_val = ct.get("@value") if isinstance(ct, dict) else "(无标题)"
        print(f"      - {ch.get('code')}  {ct_val}")
    print("== 测试通过：凭据有效、API 可正常访问 ==")


# =====================================================================
# 入口
# =====================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="WHO ICD-11 数据获取（数据层，仅保存原始数据）"
    )
    parser.add_argument("--release", default=DEFAULT_RELEASE, help="ICD-11 版本，默认 2026-01")
    parser.add_argument("--lang", default=DEFAULT_LANG, help="语言代码，默认 zh")
    parser.add_argument("--linearization", default=DEFAULT_LINEARIZATION, help="线性化名，默认 mms")
    parser.add_argument("--test", action="store_true", help="只验证凭据与 API 连通，不下载")
    parser.add_argument("--limit", type=int, default=None, help="仅抓取前 N 个新实体（试跑用）")
    parser.add_argument("--delay", type=float, default=0.02, help="每个实体抓取后的间隔秒数，默认 0.02")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数，默认 4")
    parser.add_argument("--no-resume", action="store_true", help="忽略已存在文件，重新抓取")
    parser.add_argument("--env", type=Path, default=None, help=".env 文件路径（默认项目根目录 .env）")
    parser.add_argument("--out", type=Path, default=None, help="输出目录（默认 rag-raw/who_icd11/<release>/<lang>）")
    args = parser.parse_args()

    # 校验语言/版本参数与根 URL 一致（release 覆盖根 URL）
    global MMS_ROOT_URL
    MMS_ROOT_URL = (
        f"{API_BASE}/icd/release/11/{args.release}/{args.linearization}"
    )

    client_id, client_secret = resolve_credentials(args.env)
    print(f"[auth] 使用 client_id 掩码: {_mask(client_id)}")

    client = IcdClient(client_id, client_secret, args.lang)

    if args.test:
        run_test(client)
        return 0

    base = args.out or (project_root() / "rag-raw" / "who_icd11" / args.release / args.lang)
    raw_dir = base / "raw"
    manifest_path = base / "metadata" / "manifest.json"

    print(f"[fetch] 目标: {MMS_ROOT_URL}  (release={args.release}, lang={args.lang})")
    print(f"[fetch] 输出目录: {raw_dir}，并发 {args.workers} 线程")
    t0 = time.time()
    entries, stats = fetch_all(
        client, raw_dir, resume=not args.no_resume, limit=args.limit,
        delay=args.delay, workers=args.workers,
    )
    build_manifest(raw_dir, manifest_path, args.release, args.lang,
                   args.linearization, entries, stats)
    elapsed = time.time() - t0
    print(f"[done] 实体总数 {len(entries)}，含编码 {stats['with_code']}，"
          f"本次新抓 {stats['fetched_new']}，续传复用 {stats['resumed_existing']}，"
          f"耗时 {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[abort] 已中断。重新运行可断点续传。")
        raise SystemExit(130)
