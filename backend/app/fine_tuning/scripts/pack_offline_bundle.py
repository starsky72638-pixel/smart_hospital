# -*- coding: utf-8 -*-
"""离线训练包打包器：在**联网机**上一次性产出可 scp 到无网机房的一键包。

产物目录结构（offline_pack/）
----------------------------
    bundle/
      model/Qwen2.5-VL-7B-Instruct/      # 基座权重（含 tokenizer/config，~16GB）
      wheels/                            # 全部离线 wheel（linux/py310）
      wheels.lock.txt                    # 真实解析出的精确版本（pip freeze 口径）
      code/                              # 本仓库 fine_tuning 目录（脚本+配置+数据）
      datasets/sft/**                    # 三类任务 + 混合集 jsonl
      datasets/images/**                 # 四专科图像（vision 任务用）
      meta/*.json*                       # 去污染报告、清单、SFT 报告（可追溯）
      install_offline.sh                 # 远端一键装环境
      remote_train.sh                    # 远端一键训练/合并/量化
      MANIFEST.sha256                    # 全量校验和
      BUNDLE_INFO.json                   # 版本、数量、大小、构建时间

用法
----
    # 1) 只看计划（不下载、不联网，当前环境即可执行）
    python pack_offline_bundle.py --dry-run

    # 2) 真正打包（联网机执行；建议 --skip-wheels 与 --skip-model 分开跑，便于断点续传）
    python pack_offline_bundle.py --all --out offline_pack/bundle
    python pack_offline_bundle.py --model-only
    python pack_offline_bundle.py --wheels-only

    # 3) 校验已有包
    python pack_offline_bundle.py --verify --out offline_pack/bundle

依赖：huggingface_hub（模型下载）/ pip（wheel 下载）/ 系统 tar。
模型下载用 hf-mirror 镜像（HF_ENDPOINT），断点续传由 huggingface_hub 自带。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

FT_ROOT = Path(__file__).resolve().parents[1]
# 实测（2026-09-24）同一 torch wheel 的持续吞吐：aliyun 0.20 MB/s、tencent 3.90 MB/s、
# tsinghua 3.67 MB/s。aliyun 对长连接限速，默认改用 tencent。
DEFAULT_PYPI_INDEX = "https://mirrors.cloud.tencent.com/pypi/simple/"
DEFAULT_OUT = FT_ROOT / "offline_pack" / "bundle"
MODEL_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_DIRNAME = "Qwen2.5-VL-7B-Instruct"
REQUIREMENTS = FT_ROOT / "offline_pack" / "requirements-train.txt"
TARGET_PY = "310"

# ⚠️ 平台标签必须给**全套**，不能只给一个。
# PyPI 上 Linux x86_64 的 wheel 存在两套**互不相交**的命名习惯：
#   · 旧命名 manylinux1_/manylinux2010_/manylinux2014_  → 命中 torch 1.11 … 2.6.0
#   · 新命名 manylinux_2_12/_2_17/_2_24/_2_27/_2_28_   → 命中 torch 2.7.0 … 2.14
# 只传 manylinux2014_x86_64 时（旧版脚本），vllm 0.10/0.11 要求的 torch==2.7/2.9
# **根本不在候选集里**，pip 会拿着 `vllm>=0.7.2` 从 0.11.2 一路回溯到 0.7.x，
# 每个候选版本都先下 400MB 才知道不兼容（实测白耗 >2GB 流量且迟迟不收敛）。
# 这里按 glibc>=2.28 的现代训练机（Ubuntu 20.04+ / CentOS 8+）给出 pip 原生等价集合。
TARGET_PLATFORMS = (
    "manylinux_2_28_x86_64",
    "manylinux_2_27_x86_64",
    "manylinux_2_24_x86_64",
    "manylinux_2_17_x86_64",
    "manylinux2014_x86_64",
    "manylinux_2_12_x86_64",
    "manylinux2010_x86_64",
    "manylinux1_x86_64",
)
# 展示/兼容用的「主平台」（最贴近现代训练机的那个）
TARGET_PLATFORM = TARGET_PLATFORMS[0]

# 打包进 bundle 的数据/元数据（相对 FT_ROOT）
CODE_ITEMS = ["scripts", "configs", "data/sft"]
DATA_ITEMS = ["data/sft", "data/images", "data/text", "data/meta"]
META_KEEP = ["decontamination_report.json", "images_manifest.jsonl", "sft_report.json",
             "download_report.json"]


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"


def dir_size(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def run(cmd: list[str], **kw) -> int:
    print("  $ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, **kw)


def sha256_file(p: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- ModelScope 通道
# 为什么需要它：实测 hf-mirror.com 单流仅 ~105 KB/s 且大文件会卡在 0 字节
# （16.6GB 需 ≈44 小时，不可用）；ModelScope 同一权重单流可达 ≈4.9 MB/s。
# 这里只用标准库实现（urllib + ThreadPoolExecutor），不引入新依赖，
# 且支持**字节级 Range 断点续传**：中断后重跑只补差额。
MS_FILES_API = ("https://modelscope.cn/api/v1/models/{repo}/repo/files"
                "?Revision={rev}&Recursive=true")
MS_RAW_API = ("https://modelscope.cn/api/v1/models/{repo}/repo"
              "?Revision={rev}&FilePath={path}")
MS_UA = "Mozilla/5.0 (compatible; smart-hospital-offline-packer)"


def _ms_list(repo: str, rev: str) -> list[tuple[str, int]]:
    """返回 [(相对路径, 字节数)]，跳过目录项。"""
    import urllib.request
    req = urllib.request.Request(MS_FILES_API.format(repo=repo, rev=rev),
                                 headers={"User-Agent": MS_UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    files = (data.get("Data") or {}).get("Files") or []
    out = []
    for f in files:
        if f.get("Type") == "tree":
            continue
        out.append((f["Path"], int(f.get("Size") or 0)))
    return out


def _ms_fetch_one(repo: str, rev: str, rel: str, size: int, dest: Path,
                  retries: int = 6) -> int:
    """单文件断点下载（Range 续传）；已完整则直接跳过。返回最终字节数。"""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (size == 0 or dest.stat().st_size == size):
        return dest.stat().st_size
    for attempt in range(1, retries + 1):
        cur = dest.stat().st_size if dest.exists() else 0
        if size and cur >= size:
            return cur
        hdr = {"User-Agent": MS_UA}
        if cur:
            hdr["Range"] = f"bytes={cur}-"
        url = MS_RAW_API.format(repo=repo, rev=rev,
                                path=urllib.parse.quote(rel))
        try:
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if (cur and r.status == 206) else "wb"
                if mode == "wb":
                    cur = 0
                with open(dest, mode) as fh:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
            got = dest.stat().st_size
            if size == 0 or got == size:
                return got
        except Exception as e:                                   # noqa: BLE001
            print(f"    [retry {attempt}/{retries}] {rel}: "
                  f"{type(e).__name__}: {e}", flush=True)
        time.sleep(min(2 ** attempt, 30))
    return dest.stat().st_size if dest.exists() else 0


def download_via_modelscope(repo: str, dest: Path, rev: str = "master",
                            workers: int = 5) -> dict:
    """并行下载整个 repo 到 dest（相对目录结构保留）。返回统计。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    files = _ms_list(repo, rev)
    total = sum(s for _, s in files)
    print(f"[model] ModelScope 清单：{len(files)} 个文件 / {human(total)}")
    done = {"ok": 0, "fail": 0}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_ms_fetch_one, repo, rev, rel, sz, dest / rel): (rel, sz)
                for rel, sz in files}
        for fu in as_completed(futs):
            rel, sz = futs[fu]
            try:
                got = fu.result()
            except Exception as e:                               # noqa: BLE001
                print(f"    [FAIL] {rel}: {type(e).__name__}: {e}", flush=True)
                done["fail"] += 1
                continue
            if sz == 0 or got == sz:
                done["ok"] += 1
                print(f"    ✓ {rel}  {human(got)}", flush=True)
            else:
                done["fail"] += 1
                print(f"    ✗ {rel}  只拿到 {human(got)} / {human(sz)}", flush=True)
    dt = max(time.time() - t0, 1e-6)
    got_bytes = dir_size(dest)
    print(f"[model] ModelScope 完成：ok={done['ok']} fail={done['fail']} "
          f"{human(got_bytes)} 用时 {dt/60:.1f} min（{got_bytes/dt/1e6:.2f} MB/s）")
    return {"files_ok": done["ok"], "files_fail": done["fail"],
            "bytes": got_bytes, "seconds": round(dt, 1)}


# ---------------------------------------------------------------- 各阶段
def step_model(out: Path, dry: bool) -> dict:
    """下载基座权重。

    历史坑：huggingface_hub ≥1.0 移除了 `huggingface_hub.commands.huggingface_cli`
    模块入口，用 `python -m` 会直接 ModuleNotFoundError 并静默产出 0 字节。
    这里改用**版本无关**的 `snapshot_download` Python API（1.x/0.x 通用），
    失败时再依次回退到 `hf` / `huggingface-cli` 可执行文件。
    """
    dest = out / "model" / MODEL_DIRNAME
    plan = {"repo": MODEL_REPO, "dest": str(dest),
            "api": "snapshot_download(local_dir=...)",
            "fallback": ["hf download", "huggingface-cli download"],
            "note": "首次约 16GB；HF_ENDPOINT 已设镜像，支持断点续传"}
    print(f"[model] → {dest}")
    if dry:
        return plan
    dest.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    # ---- 主路径：ModelScope 并行断点下载（实测 ≈4.9 MB/s，hf-mirror 仅 ≈0.1 MB/s）----
    if os.environ.get("USE_MODELSCOPE", "1") != "0":
        try:
            ms = download_via_modelscope(MODEL_REPO, dest)
            plan["modelscope"] = ms
            if (dest / "config.json").exists() and ms["files_fail"] == 0:
                plan["bytes"] = dir_size(dest)
                plan["has_config_json"] = True
                plan["ok"] = True
                plan["exit_code"] = 0
                print(f"[model] 完成（ModelScope），{human(plan['bytes'])}")
                return plan
            print(f"[model] ModelScope 未完整（fail={ms['files_fail']}），继续走 HF 回退")
        except Exception as e:                                   # noqa: BLE001
            print(f"[model] ModelScope 不可用（{type(e).__name__}: {e}），回退 HF")

    # ---- 回退路径 1：snapshot_download（跨 huggingface_hub 版本稳定）----
    # 注意：resume_download 在 huggingface_hub 1.x 已移除，故按签名探测后再传，
    #       避免老参数在新版本上 TypeError。
    snippet = (
        "import inspect,os,sys\n"
        "from huggingface_hub import snapshot_download\n"
        "sig = inspect.signature(snapshot_download).parameters\n"
        "kw = {'max_workers': 8}\n"
        "if 'resume_download' in sig:\n"
        "    kw['resume_download'] = True\n"
        "print('snapshot_download kwargs =', kw)\n"
        "p = snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], **kw)\n"
        "print('SNAPSHOT_DIR=' + p)\n"
    )
    rc = run([sys.executable, "-c", snippet, MODEL_REPO, str(dest)], env=env)
    plan["exit_code"] = rc

    # ---- 回退路径 2：CLI 可执行文件 ----
    if rc != 0:
        for exe in ("hf", "huggingface-cli"):
            found = shutil.which(exe)
            if not found:
                continue
            print(f"[model] snapshot_download 失败(rc={rc})，回退 {found}")
            rc = run([found, "download", MODEL_REPO, "--local-dir", str(dest)], env=env)
            plan["fallback_used"] = exe
            plan["exit_code"] = rc
            if rc == 0:
                break

    plan["bytes"] = dir_size(dest)
    n_cfg = (dest / "config.json").exists()
    plan["has_config_json"] = n_cfg
    if rc != 0 or not n_cfg:
        print(f"[model] [FATAL] 基座下载未成功（rc={rc}, config.json={n_cfg}, "
              f"{human(plan['bytes'])}）")
        plan["ok"] = False
        return plan
    plan["ok"] = True
    print(f"[model] 完成，{human(plan['bytes'])}")
    return plan


def step_wheels(out: Path, dry: bool, torch_index: str, extra: str,
                index_url: str = DEFAULT_PYPI_INDEX) -> dict:
    wdir = out / "wheels"
    lock = out / "wheels.lock.txt"
    plan = {"dir": str(wdir), "lock": str(lock),
            "platforms": list(TARGET_PLATFORMS),
            "python_version": TARGET_PY, "torch_index": torch_index,
            "index_url": index_url}
    cmd = [sys.executable, "-m", "pip", "download", "-r", str(REQUIREMENTS),
           "-d", str(wdir), "--only-binary=:all:",
           "--python-version", TARGET_PY,
           "-i", index_url]
    if torch_index:
        # PyPI 上 torch>=2.6 的 Linux 轮子已自带 CUDA 运行时依赖（如 2.8.0 依赖
        # nvidia-*-cu12==12.8.x），因此默认**不**再指 pytorch.org 的 cu121 源
        # （该源最高只有 torch 2.5.1，与 ms-swift 4.5.3 推荐的 CUDA 12.8 不一致）。
        # 仅当显式传入 --torch-index 时才追加（用于 legacy cu121 回退方案）。
        cmd += ["--extra-index-url", torch_index]
    # 全套平台标签（新旧命名都要给，否则 torch 2.7+/xformers 不可见 → pip 无限回溯）
    for plat in TARGET_PLATFORMS:
        cmd += ["--platform", plat]
    if extra:
        cmd += extra.split()
    plan["cmd"] = cmd
    print(f"[wheels] → {wdir}")
    if dry:
        return plan
    wdir.mkdir(parents=True, exist_ok=True)
    plan["exit_code"] = run(cmd)
    # 精确版本锁定：从下载到的 wheel 文件名反解（跨平台下载无法直接 pip freeze 出 linux 版本）
    import re
    ver = {}
    for f in sorted(wdir.glob("*")):
        if f.suffix not in (".whl", ".tar.gz"):
            continue
        name = f.name
        m = re.match(r"([A-Za-z0-9_.\-]+?)-(\d[^-]*)-", name)
        if m:
            pkg = m.group(1).lower().replace("_", "-")
            ver[pkg] = m.group(2)
    lock.write_text("\n".join(f"{k}=={v}" for k, v in sorted(ver.items())) + "\n",
                    encoding="utf-8")
    plan["packages"] = len(ver)
    plan["bytes"] = dir_size(wdir)
    print(f"[wheels] 完成 {len(ver)} 个包，{human(plan['bytes'])}；锁版本 → {lock}")
    return plan


def step_payload(out: Path, dry: bool) -> dict:
    """把代码 + 数据集 + 元数据复制进 bundle（图像目录通常最大）。"""
    print(f"[payload] → {out}")
    info = {}
    if dry:
        for rel in CODE_ITEMS + DATA_ITEMS:
            info[rel] = {"src": str(FT_ROOT / rel), "bytes": dir_size(FT_ROOT / rel)}
        info["meta"] = META_KEEP
        return {"plan": info}
    # 代码
    for rel in ("scripts", "configs"):
        src, dst = FT_ROOT / rel, out / "code" / rel
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            info[rel] = {"dst": str(dst), "bytes": dir_size(dst)}
    # 数据集（sft jsonl）
    for rel in ("data/sft",):
        src, dst = FT_ROOT / rel, out / "datasets" / Path(rel).name
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            info[rel] = {"dst": str(dst), "bytes": dir_size(dst)}
    # 图像（vision 任务依赖；训练机上直接读相对路径）
    src, dst = FT_ROOT / "data" / "images", out / "datasets" / "images"
    if src.exists():
        shutil.copytree(src, dst, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("_raw", "legacy_*"))
        info["data/images"] = {"dst": str(dst), "bytes": dir_size(dst)}
    # 元数据（可追溯）
    mdst = out / "meta"
    mdst.mkdir(parents=True, exist_ok=True)
    for name in META_KEEP:
        p = FT_ROOT / "data" / "meta" / name
        if p.exists():
            shutil.copy2(p, mdst / name)
    info["meta"] = {"dst": str(mdst), "bytes": dir_size(mdst)}
    print(f"[payload] 完成：{ {k: human(v.get('bytes', 0)) for k, v in info.items()} }")
    return info


def step_scripts(out: Path, dry: bool) -> dict:
    """把远端入口脚本放到包根目录，并补上 requirements。"""
    mapping = {FT_ROOT / "train.sh": out / "train.sh",
               FT_ROOT / "scripts" / "remote_train.sh": out / "remote_train.sh"}
    for src, dst in mapping.items():
        if dry:
            continue
        if src.exists():
            shutil.copy2(src, dst)
            os.chmod(dst, 0o755)
    req_src = REQUIREMENTS
    req_dst = out / "requirements-train.txt"
    if not dry and req_src.exists():
        shutil.copy2(req_src, req_dst)
    install = out / "install_offline.sh"
    if not dry:
        install.write_text(INSTALL_SH, encoding="utf-8", newline="\n")
        os.chmod(install, 0o755)
    return {"scripts": [str(x) for x in mapping.values()] + [str(req_dst), str(install)]}


INSTALL_SH = r"""#!/usr/bin/env bash
# 远端一键装环境（完全离线：只用 bundle/wheels）
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
VENV="${VENV:-$HERE/.venv}"

echo "[1/4] 创建虚拟环境：$VENV"
"$PY" -m venv "$VENV"
source "$VENV/bin/activate"
python -V

echo "[2/4] 关闭联网：仅用本地 wheel（--no-index）"
pip install --upgrade pip --no-index --find-links "$HERE/wheels" || true

echo "[3/4] 安装依赖（锁版本 $HERE/wheels.lock.txt）"
pip install --no-index --find-links "$HERE/wheels" -r "$HERE/wheels.lock.txt"

echo "[4/4] 校验关键组件"
python - <<'PY'
import importlib
for m in ("torch", "transformers", "swift", "peft", "deepspeed", "qwen_vl_utils", "autoawq"):
    try:
        mod = importlib.import_module(m)
        print(f"  OK  {m:<16} {getattr(mod, '__version__', 'unknown')}")
    except Exception as e:
        print(f"  !!  {m:<16} {type(e).__name__}: {e}")
import torch
print("  CUDA available:", torch.cuda.is_available(),
      "| device count:", torch.cuda.device_count(),
      "| cap:", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else "-")
PY
echo "环境就绪：source $VENV/bin/activate && bash remote_train.sh --stage train"
"""


def step_manifest(out: Path, dry: bool, info: dict) -> dict:
    """写 BUNDLE_INFO.json 与 MANIFEST.sha256（顺序 + 层合并，见下方两处修复）。

    修复 1（层丢失）：单层跑（如 `--model-only`）曾用本次 `info` **整体覆盖**
        BUNDLE_INFO.json，把先前 `--payload-only` / `--wheels-only` 写下的其它层记录冲掉。
        现改为：先读入既有 `layers`，与本次 `info` 合并后再写，单层重跑不再丢层。
    修复 2（行序 bug）：曾"先 rglob 遍历并哈希全部文件、之后才重写 BUNDLE_INFO.json"，
        于是清单里记的永远是**上一版** BUNDLE_INFO.json，
        `--verify` 必然报 1 处 HASH-MISMATCH 并 return 2（确定性，非偶发）。
        现改为：先把 BUNDLE_INFO.json 写定为最终内容，再遍历哈希。
        为消除自指循环，`BUNDLE_INFO.json` 与 `MANIFEST.sha256` 自身不计入清单与统计，
        因此 `files` / `bytes` 精确等于清单行数与字节和。
    """
    if dry:
        return {"skipped": "dry-run"}
    out.mkdir(parents=True, exist_ok=True)
    bi_path = out / "BUNDLE_INFO.json"

    # ---- 修复 1：合并既有层记录，避免单层重跑冲掉其它层 ----
    merged: dict = {}
    if bi_path.exists():
        try:
            prev = json.loads(bi_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("layers"), dict):
                merged.update(prev["layers"])
        except (OSError, ValueError):
            pass
    merged.update(info)

    # ---- 修复 2：先写定 BUNDLE_INFO.json，再枚举/哈希 ----
    gen = {"MANIFEST.sha256", "BUNDLE_INFO.json"}
    files = [f for f in sorted(out.rglob("*")) if f.is_file() and f.name not in gen]
    n = len(files)
    total = sum(f.stat().st_size for f in files)
    bi = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": n,
          "bytes": total, "human": human(total),
          "counts_exclude": sorted(gen), "layers": merged}
    bi_path.write_text(json.dumps(bi, ensure_ascii=False, indent=2), encoding="utf-8")

    # 此时 BUNDLE_INFO.json 内容已最终确定，下面遍历不会再改动它
    lines = [f"{sha256_file(f)}  {f.relative_to(out).as_posix()}  {f.stat().st_size}"
             for f in files]
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[manifest] {n} 个文件 / {human(total)} → MANIFEST.sha256（层：{sorted(merged)}）")
    return bi


def step_verify(out: Path) -> int:
    man = out / "MANIFEST.sha256"
    if not man.exists():
        print(f"缺少 {man}")
        return 2
    ok = bad = 0
    for line in man.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, rel, _sz = line.split("  ", 2)
        p = out / rel
        if not p.exists():
            print(f"  MISSING {rel}")
            bad += 1
            continue
        if sha256_file(p) == h:
            ok += 1
        else:
            print(f"  HASH-MISMATCH {rel}")
            bad += 1
    model_ok = (out / "model" / MODEL_DIRNAME / "config.json").exists()
    wheels = len(list((out / "wheels").glob("*.whl")))
    sft = sorted((out / "datasets" / "sft").glob("*/*.jsonl"))
    print(f"校验：OK={ok} BAD={bad} | model.config.json={model_ok} | wheels={wheels} | "
          f"sft 文件={len(sft)}")
    return 0 if bad == 0 and model_ok and wheels and sft else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="离线训练包打包器（联网机执行）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model-only", action="store_true")
    ap.add_argument("--wheels-only", action="store_true")
    ap.add_argument("--payload-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    # 默认**空**：PyPI 上 torch 2.8.0 已自带 CUDA 12.8 运行时依赖（nvidia-*-cu12==12.8.x）。
    # 仅 legacy cu121 回退方案才需要传 --torch-index https://download.pytorch.org/whl/cu121
    ap.add_argument("--torch-index", default="",
                    help="额外的 torch 专用 index（默认空）。传 cu121 可回退到 torch 2.5.1")
    ap.add_argument("--index-url", default=DEFAULT_PYPI_INDEX,
                    help="PyPI 镜像源。实测（2026-09-24）同一 torch wheel 的持续吞吐："
                         "aliyun 0.20 MB/s、tencent 3.90 MB/s、tsinghua 3.67 MB/s、"
                         "files.pythonhosted.org 1.59 MB/s → 慢时可换 "
                         "https://mirrors.cloud.tencent.com/pypi/simple/")
    ap.add_argument("--extra-pip", default="", help="追加 pip download 参数")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    if args.verify:
        return step_verify(out)
    do_all = args.all or not (args.model_only or args.wheels_only or args.payload_only)
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)

    print(f"== 离线包目标目录：{out} ==")
    info: dict = {}
    if do_all or args.model_only:
        info["model"] = step_model(out, args.dry_run)
    if do_all or args.wheels_only:
        info["wheels"] = step_wheels(out, args.dry_run, args.torch_index,
                                     args.extra_pip, args.index_url)
    if do_all or args.payload_only:
        info["payload"] = step_payload(out, args.dry_run)
        info["scripts"] = step_scripts(out, args.dry_run)
    bi = step_manifest(out, args.dry_run, info)
    print(json.dumps(bi, ensure_ascii=False, indent=2)[:2000])
    if not args.dry_run:
        print("\n传输到无网机房：")
        print(f"  tar -C {out.parent} -czf bundle.tgz {out.name}   # 或直接用 scp -r")
        print(f"  scp -r {out} user@server:/data/finetune/")
        print("  ssh user@server 'cd /data/finetune/bundle && bash install_offline.sh'")

    # 任一层显式失败（如基座下载 0 字节）→ 以非零码退出，避免"静默成功"
    failed = [k for k, v in info.items()
              if isinstance(v, dict) and (v.get("ok") is False or v.get("exit_code") not in (None, 0))]
    if failed:
        print(f"\n[FATAL] 以下层未成功：{failed}")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
