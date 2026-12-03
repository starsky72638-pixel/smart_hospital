# -*- coding: utf-8 -*-
"""四专科开源医学图像：自动下载 + 预处理（一键拉到 data/images/）。

设计要点
--------
1. **多源回退**：每个专科配 1 主源 + 1 备源，主源失败自动切备源；四专科**均存在免鉴权路径**。
2. **分层抽样**：按标签分层抽样 `--per-specialty` 张（默认 800，落在 500~1,000 区间内），固定随机种子，可复现。
3. **可复现清单**：每张图写入 `data/meta/images_manifest.jsonl`
   （specialty / label / source_dataset / license / orig_id / 尺寸 / sha1 / bytes），后续构 SFT 只认清单。
4. **幂等**：已下载的 parquet / zip 归档跳过；同名输出文件按 sha1 前缀区分，不覆盖。
5. **不臆造**：仓库 ID 与结构均已联网核实（见报告 §2 数据源登记表）。

数据源登记（四专科，全部免鉴权）
--------------------------------
皮肤科 skin  : 主 HF `marmal88/skin_cancer`（HAM10000 皮肤镜，7 类 dx 标签，CC BY-NC 4.0）
               备 HF `j-shen/ISIC2019-256-train`（ISIC2019 256px，8 类）
眼科   eye   : 主 HF `bumbledeep/odir`（ODIR-5K 眼底彩照 6,392 张，8 类，512×512）
               备 Kaggle `andrewmvd/ocular-disease-recognition-odir5k`（需 Kaggle 凭据）
骨科   ortho : 主 HF `KhalfounMehdi/MURA`（Stanford MURA 上肢 X 光，normal/abnormal，按 shard 限量拉取）
               备 HF `Mahadih534/x-ray_bone-fracture-Dataset`（YOLO 标注 X 光骨折 458 张，骨折/无骨折）
耳鼻喉 ent   : 主 GitHub `zcomert/otitis-media`（880 张耳镜，4 类，codeload 直链免 API 限额）
               备 Kaggle `ucimachinelearning/otoscopic-image-dataset`（需 Kaggle 凭据）

用法
----
    python download_medical_images.py --list                     # 打印数据源登记
    python download_medical_images.py --specialty all            # 四专科各抽 800 张
    python download_medical_images.py --specialty skin eye       # 只拉指定专科
    python download_medical_images.py --specialty ortho --per-specialty 500
    python download_medical_images.py --verify                   # 仅统计已下载（校验清单与磁盘一致）
依赖：Pillow、pyarrow（HF parquet 源）；datasets、huggingface_hub 可选；kaggle（Kaggle 源）。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

FT_ROOT = Path(__file__).resolve().parents[1]
IMG_ROOT = FT_ROOT / "data" / "images"
META_DIR = FT_ROOT / "data" / "meta"
MANIFEST = META_DIR / "images_manifest.jsonl"
RAW_DIR = IMG_ROOT / "_raw"

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/126 Safari/537.36"}

# --- 数据源登记 ---
REGISTRY: dict[str, dict] = {
    "skin": {
        "cn": "皮肤科",
        "primary": {"provider": "hf_parquet", "id": "marmal88/skin_cancer",
                    "license": "CC BY-NC 4.0 (HAM10000)",
                    "label_field": "dx", "shards": 2,
                    "note": "HAM10000 皮肤镜图，7 类 dx：actinic_Keratoses / basal_cell_carcinoma / "
                            "benign_keratosis-like_lesions / dermatofibroma / melanoma / "
                            "melanocytic_Nevi / vascular_lesions。"
                            "注意：该仓库分片**按类别分组**（train-00000 仅含 4 类），"
                            "故取 2 片（test-00000 + train-00000）才能覆盖全部 7 类"},
        "fallback": {"provider": "hf_parquet", "id": "j-shen/ISIC2019-256-train",
                     "license": "mixed (ISIC 2019 collection)", "shards": 1,
                     "note": "ISIC2019 256px，8 类（字段结构由脚本自动探测）"},
    },
    "eye": {
        "cn": "眼科",
        "primary": {"provider": "hf_parquet", "id": "bumbledeep/odir",
                    "license": "MIT (HF card) / ODIR-5K 原始条款",
                    "label_field": "label", "shards": 1,
                    "note": "ODIR-5K 眼底彩照 6,392 张 512×512，8 类：normal / diabetes / glaucoma / "
                            "cataract / amd / hypertension / myopia / other"},
        "fallback": {"provider": "kaggle", "id": "andrewmvd/ocular-disease-recognition-odir5k",
                     "license": "see Kaggle",
                     "note": "原始 ODIR-5K，附医生诊断关键词（更适合 VQA 任务）"},
    },
    "ortho": {
        "cn": "骨科",
        "primary": {"provider": "hf_parquet", "id": "KhalfounMehdi/MURA",
                    "license": "Stanford MURA (research use)",
                    "shards": "auto", "max_shards": 2,
                    "label_map": {"0": "normal", "1": "abnormal"},
                    "note": "MURA 上肢 X 光（肘/指/前臂/手/肱骨/肩/腕），normal / abnormal 二分类；"
                            "auto 模式按需续拉分片，直到两类配额都满足。"
                            "label_map 依据原论文 arXiv:1712.06957「y∈{0,1} indicating whether the "
                            "study is normal or abnormal, respectively」——0=normal，1=abnormal"},
        "fallback": {"provider": "hf_files", "id": "Mahadih534/x-ray_bone-fracture-Dataset",
                     "license": "see dataset card (Roboflow 导出)",
                     "roots": ["train", "valid", "test"], "label_from": "yolo",
                     "note": "X 光骨折检测，YOLO 标注；有框=骨折(fracture)，无框=未见骨折(no_fracture)"},
    },
    "ent": {
        "cn": "耳鼻喉科",
        "primary": {"provider": "github_zip", "id": "zcomert/otitis-media",
                    "ref": "master", "roots": ["images"],
                    "license": "public academic dataset (Universidad de Chile)",
                    "note": "880 张耳镜图，4 类：Chronic otitis media / Myringosclerosis / "
                            "Earwax plug / Normal"},
        "fallback": {"provider": "kaggle", "id": "ucimachinelearning/otoscopic-image-dataset",
                     "license": "CC0 Public Domain",
                     "note": "3,000 张耳镜图，5 类（需 Kaggle 凭据）"},
    },
}

LABEL_SLUG_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")


def slug(s: str, default: str = "unknown") -> str:
    s = LABEL_SLUG_RE.sub("_", str(s).strip()).strip("_")
    return s.lower() or default


def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def http_get(url: str, timeout: int = 60) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


# ---------------------------------------------------------------- 图像落地
class Writer:
    """统一落盘 + 写清单，含尺寸归一与内容级去重。

    文件名 = `<label>/<原图名>_<sha1前8>.jpg`：既保证同 label 下同名原图不互相覆盖，
    又保证相同内容在不同来源下可被识别（内容级去重仍按完整 sha1）。
    """

    def __init__(self, specialty: str, max_side: int, quality: int, dry: bool):
        self.spec = specialty
        self.max_side = max_side
        self.quality = quality
        self.dry = dry
        self.n = 0
        self.skipped = 0
        self.by_label: Counter = Counter()
        self.seen_hash: set[str] = set()
        self.records: list[dict] = []

    def add(self, img_bytes: bytes, label: str, name: str, source: dict, orig_id: str) -> bool:
        from PIL import Image

        try:
            im = Image.open(io.BytesIO(img_bytes))
            im.load()
        except Exception:
            return False
        im = im.convert("RGB")
        if max(im.size) > self.max_side:
            r = self.max_side / max(im.size)
            im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=self.quality, optimize=True)
        data = buf.getvalue()
        h = sha1_bytes(data)
        if h in self.seen_hash:      # 内容级去重
            self.skipped += 1
            return False
        self.seen_hash.add(h)

        p = IMG_ROOT / self.spec / slug(label) / f"{slug(name)[:60]}_{h[:8]}.jpg"
        if not self.dry:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        self.records.append({
            "specialty": self.spec, "specialty_cn": REGISTRY[self.spec]["cn"],
            "label": str(label), "path": str(p.relative_to(FT_ROOT)),
            "source_dataset": source["id"], "source_provider": source["provider"],
            "license": source.get("license", ""), "orig_id": str(orig_id),
            "width": im.width, "height": im.height, "sha1": h, "bytes": len(data),
        })
        self.n += 1
        self.by_label[str(label)] += 1
        return True


def build_quota(labels: list[str], per_specialty: int) -> dict[str, int]:
    """按标签分层分配目标张数（尽量均分，余数给靠前的类）。"""
    labels = sorted(set(labels))
    if not labels:
        return {}
    base, rem = divmod(per_specialty, len(labels))
    return {lab: base + (1 if i < rem else 0) for i, lab in enumerate(labels)}


# ---------------------------------------------------------------- HF 公共
def hf_tree(repo: str, ref: str = "main") -> list[dict]:
    """列出 HF 数据集仓库文件树（经 HF_ENDPOINT 镜像，浏览器 UA 免 403）。"""
    url = f"{HF_ENDPOINT}/api/datasets/{repo}/tree/{ref}?recursive=true"
    return json.loads(http_get(url, timeout=60).decode("utf-8"))


def hf_resolve_url(repo: str, path: str, ref: str = "main") -> str:
    return f"{HF_ENDPOINT}/datasets/{repo}/resolve/{ref}/{path}"


def decode_cell(cell):
    """把 parquet 里的图像单元格还原成字节。支持 struct{bytes,path} / binary / list[int]。"""
    if cell is None:
        return None
    if isinstance(cell, dict):
        for k in ("bytes", "data", "image"):
            if cell.get(k) is not None:
                return cell[k]
        return None
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    if isinstance(cell, (list, tuple)):     # list[int]
        return bytes(bytearray(cell))
    return None


def download_archive(url: str, dest: Path, min_bytes: int = 1024,
                     resume: bool = True) -> str | None:
    """断点友好下载。返回错误串或 None。

    三级复用，避免重复流量：
      1) dest 已存在且体积合理       → 直接跳过（分片级复用）
      2) dest 不存在但 .part 还在    → 发 Range 请求从断点续传（字节级续传）
      3) 服务器不支持 Range（回 200）→ 自动降级为整段重下

    网络类异常**保留** .part 供下次续传；只有残留体积明显异常（错误页等）才清理，
    避免污染下一次续传起点。
    """
    if dest.exists() and dest.stat().st_size > min_bytes:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    start = tmp.stat().st_size if (resume and tmp.exists()) else 0
    hdr = dict(UA)
    if start > 0:
        hdr["Range"] = f"bytes={start}-"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdr),
                                    timeout=1800) as r:
            code = getattr(r, "status", 200) or 200
            if start > 0 and code != 206:      # 服务器忽略 Range：丢弃残留整段重下
                start = 0
            with open(tmp, "ab" if start > 0 else "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        if tmp.stat().st_size < min_bytes:
            tmp.unlink(missing_ok=True)
            return f"下载体积异常：{url}"
        tmp.replace(dest)
        return None
    except Exception as e:
        if tmp.exists() and tmp.stat().st_size < min_bytes:
            tmp.unlink(missing_ok=True)        # 残片无续传价值，清掉
        return f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- provider: HF parquet
def pull_hf_parquet(spec: str, src: dict, per_specialty: int, seed: int, w: Writer) -> dict:
    """只下载所需 parquet 分片，本地用 pyarrow 读图 —— 单次拉取、可控流量。"""
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
    except ImportError:
        return {"provider": "hf_parquet", "id": src["id"], "ok": False,
                "reason": "缺少 pyarrow：pip install pyarrow"}
    repo = src["id"]
    try:
        tree = hf_tree(repo)
    except Exception as e:
        return {"provider": "hf_parquet", "id": repo, "ok": False,
                "reason": f"HF 列表失败：{type(e).__name__}: {e}"}
    parqs = [t for t in tree if t.get("path", "").endswith(".parquet")]
    if not parqs:
        return {"provider": "hf_parquet", "id": repo, "ok": False, "reason": "仓库内无 parquet 文件"}
    # 分片选择：优先复用已缓存分片 → train → validation → 其他。
    # `shards: "auto"` 表示「按需继续拉分片，直到各标签配额被满足或触达 max_shards」——
    # 这是必要的：部分 HF 数据集的分片是**按类别分组**的（实测 marmal88/skin_cancer 的
    # train-00000 只含 4 类，melanoma / melanocytic_Nevi / vascular_lesions 在别的分片），
    # 固定只拉 1 片会导致整类缺失。
    want = src.get("shards", 1)
    auto = want in ("auto", None, 0)
    cap = int(src.get("max_shards", 4)) if auto else int(want)

    def prio(t: dict) -> tuple:
        name = Path(t["path"]).name.lower()
        cached = 0 if (RAW_DIR / f"hf_{slug(repo)}" / Path(t["path"]).name).exists() else 1
        return (cached, 0 if "train" in name else 1 if "valid" in name else 2, t["path"])

    parqs = sorted(parqs, key=prio)[:cap]
    cache = RAW_DIR / f"hf_{slug(repo)}"
    cache.mkdir(parents=True, exist_ok=True)

    stats = {"provider": "hf_parquet", "id": repo, "ok": True, "pulled": 0,
             "shards_used": [], "skipped_shards": [], "total_bytes": 0, "auto_shards": auto}
    pool: list[tuple[str, str, Path, int]] = []      # (label, orig_name, parquet_path, row_idx)
    for t in parqs:
        dest = cache / Path(t["path"]).name
        err = download_archive(hf_resolve_url(repo, t["path"]), dest)
        if err:
            stats["skipped_shards"].append({"path": t["path"], "reason": err})
            continue
        stats["shards_used"].append({"path": t["path"], "mb": round(t.get("size", 0) / 1e6, 1)})
        stats["total_bytes"] += dest.stat().st_size
        try:
            tbl = pq.read_table(dest)
        except Exception as e:
            stats["skipped_shards"].append({"path": t["path"], "reason": f"parquet 读取失败：{e}"})
            continue
        cols = {c.lower(): c for c in tbl.column_names}
        lab_col = src.get("label_field") or next(
            (cols[c] for c in ("dx", "label", "labels", "class", "category", "diagnosis")
             if c in cols), None)
        img_col = next((cols[c] for c in ("image", "img", "picture", "photo", "images")
                        if c in cols), None)
        if img_col is None:
            stats["skipped_shards"].append({"path": t["path"], "reason": "未找到图像列"})
            continue
        labels = tbl.column(lab_col).to_pylist() if lab_col else ["unknown"] * tbl.num_rows
        # 标签语义化：源数据集用 0/1 等编码时，按 label_map 转成可读类别名，
        # 使清单 label 与 configs/specialty_taxonomy、build_sft_dataset.LABEL_TAXONOMY 对齐。
        lmap: dict[str, str] = {str(k): str(v) for k, v in (src.get("label_map") or {}).items()}
        for i, lab in enumerate(labels):
            lab_s = lmap.get(str(lab), str(lab))
            pool.append((lab_s, f"{slug(repo)}_{Path(t['path']).stem}_{i:06d}", dest, i))
        if lmap:
            stats["label_map_applied"] = lmap
        stats["image_column_type"] = str(tbl.schema.field(img_col).type)[:120]
        stats["label_column"] = lab_col
        stats["rows"] = stats.get("rows", 0) + tbl.num_rows
        # auto 模式：本片读完即检查配额是否已被满足，满足则不再拉下一片
        if auto:
            avail = Counter(p[0] for p in pool)
            q = build_quota(sorted(avail), per_specialty)
            if all(avail[lab] >= q[lab] for lab in q):
                stats["auto_stopped_after"] = t["path"]
                break

    if not pool:
        return {**stats, "ok": False, "reason": "未取到任何可用分片"}

    all_labels = sorted({p[0] for p in pool})
    quota = build_quota(all_labels, per_specialty)
    rnd = random.Random(seed)
    rnd.shuffle(pool)
    taken: Counter = Counter()
    # 按分片分组批量读图，避免逐行随机 IO
    by_shard: dict[Path, list[tuple[str, str, int]]] = defaultdict(list)
    for lab, name, sp, idx in pool:
        if taken[lab] < quota.get(lab, 0):
            taken[lab] += 1
            by_shard[sp].append((lab, name, idx))
    for sp, items in by_shard.items():
        if not items:
            continue
        tbl = pq.read_table(sp)
        cols = {c.lower(): c for c in tbl.column_names}
        img_col = next(c for c in ("image", "img", "picture", "photo", "images") if c in cols)
        raw_col = tbl.column(img_col)
        field_type = tbl.schema.field(img_col).type
        is_struct = hasattr(field_type, "field") and "bytes" in [f.name for f in field_type]
        for lab, name, idx in items:
            cell = raw_col[idx]
            payload = cell["bytes"].as_py() if is_struct else decode_cell(cell.as_py())
            if not payload:
                continue
            if w.add(payload, lab, name, src, orig_id=f"{repo}:{sp.name}:{idx}"):
                stats["pulled"] += 1
    stats["labels_available"] = {k: sum(1 for p in pool if p[0] == k) for k in all_labels}
    stats["labels_taken"] = dict(w.by_label.most_common())
    return stats


# ---------------------------------------------------------------- provider: HF files
def pull_hf_files(spec: str, src: dict, per_specialty: int, seed: int, w: Writer) -> dict:
    """逐文件下载 HF 仓库中的图片（适合小体量 + 目录结构即标签的数据集）。

    label_from="yolo" 时读取 data.yaml 的 names，并用同名 .txt 标注判定类别
    （无标注框 → no_fracture，有框 → 取类别名）。
    """
    repo = src["id"]
    try:
        tree = hf_tree(repo)
    except Exception as e:
        return {"provider": "hf_files", "id": repo, "ok": False,
                "reason": f"HF 列表失败：{type(e).__name__}: {e}"}
    names_map: dict[int, str] = {}
    if src.get("label_from") == "yolo":
        yml = next((t["path"] for t in tree if t["path"].endswith(("data.yaml", "data.yml"))), None)
        if yml:
            try:
                txt = http_get(hf_resolve_url(repo, yml), timeout=60).decode("utf-8", "ignore")
                block = txt.split("names:")[-1]
                for m in re.finditer(r"(\d+)\s*:\s*([^\n,\]}]+)", block):
                    names_map[int(m.group(1))] = m.group(2).strip().strip("'\"")
            except Exception:
                pass
    roots = tuple(src.get("roots") or ())
    imgs = [t["path"] for t in tree
            if t.get("path", "").lower().endswith((".jpg", ".jpeg", ".png"))
            and (not roots or t["path"].split("/")[0] in roots)]
    if not imgs:
        return {"provider": "hf_files", "id": repo, "ok": False, "reason": "仓库内无图片文件"}

    def label_of(path: str) -> str:
        if src.get("label_from") == "yolo":
            lab_txt = re.sub(r"/images/", "/labels/", path, count=1).rsplit(".", 1)[0] + ".txt"
            try:
                body = http_get(hf_resolve_url(repo, lab_txt), timeout=45).decode("utf-8", "ignore").strip()
            except Exception:
                body = ""
            if not body:
                return "no_fracture"
            ids = [int(l.split()[0]) for l in body.splitlines() if l.split()]
            return "+".join(sorted({names_map.get(i, f"class{i}") for i in ids})) or "no_fracture"
        parts = [p for p in path.split("/") if p]
        return parts[-2] if len(parts) >= 3 else (parts[0] if len(parts) >= 2 else "unknown")

    groups: dict[str, list[str]] = defaultdict(list)
    for p in sorted(imgs):      # 单遍遍历：yolo 需读同名标注文件才能定标签
        groups[label_of(p)].append(p)
    labels = sorted(groups)
    quota = build_quota(labels, per_specialty)
    rnd = random.Random(seed)
    pulled = 0
    for lab in labels:
        names = sorted(groups[lab])
        rnd.shuffle(names)
        for p in names[: quota.get(lab, 0)]:
            try:
                raw = http_get(hf_resolve_url(repo, p), timeout=120)
            except Exception:
                continue
            if w.add(raw, lab, Path(p).stem, src, orig_id=p):
                pulled += 1
    return {"provider": "hf_files", "id": repo, "ok": True, "pulled": pulled,
            "yolo_names": names_map,
            "labels": {k: len(v) for k, v in sorted(groups.items())}}


# ---------------------------------------------------------------- provider: figshare zip
def pull_figshare_zip(spec: str, src: dict, per_specialty: int, seed: int, w: Writer) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zpath = RAW_DIR / f"{src['id'].replace(':', '_')}.zip"
    err = download_archive(src["url"], zpath, min_bytes=4096)
    if err:
        return {"provider": "figshare_zip", "id": src["id"], "ok": False,
                "reason": f"下载失败：{err}"}
    try:
        zf = zipfile.ZipFile(zpath)
    except Exception as e:
        return {"provider": "figshare_zip", "id": src["id"], "ok": False, "reason": f"zip 打开失败：{e}"}
    members = [m for m in zf.namelist()
               if m.lower().endswith((".jpg", ".jpeg", ".png")) and not m.endswith("/")]
    groups: dict[str, list[str]] = defaultdict(list)
    for m in members:
        parts = [p for p in m.split("/") if p]
        groups[parts[-2] if len(parts) >= 2 else "unknown"].append(m)
    labels = sorted(groups)
    quota = build_quota(labels, per_specialty)
    rnd = random.Random(seed)
    pulled = 0
    for lab in labels:
        names = sorted(groups[lab])
        rnd.shuffle(names)
        for m in names[: quota.get(lab, 0)]:
            try:
                raw = zf.read(m)
            except Exception:
                continue
            if w.add(raw, lab, Path(m).stem, src, orig_id=m):
                pulled += 1
    return {"provider": "figshare_zip", "id": src["id"], "ok": True, "pulled": pulled,
            "zip": str(zpath), "labels": {k: len(v) for k, v in sorted(groups.items())}}


# ---------------------------------------------------------------- provider: github zip
def pull_github_zip(spec: str, src: dict, per_specialty: int, seed: int, w: Writer) -> dict:
    """下载 GitHub 仓库归档 zip（codeload 直链，无 API 限额）。按父目录名作为标签。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zpath = RAW_DIR / f"{slug(src['id'])}.zip"
    ref = src.get("ref", "master")
    if not (zpath.exists() and zpath.stat().st_size > 4096):
        err = "unknown"
        for u in (f"https://codeload.github.com/{src['id']}/zip/refs/heads/{ref}",
                  f"https://codeload.github.com/{src['id']}/zip/refs/heads/main",
                  f"https://github.com/{src['id']}/archive/refs/heads/{ref}.zip"):
            err = download_archive(u, zpath, min_bytes=4096)
            if err is None:
                break
        if err:
            return {"provider": "github_zip", "id": src["id"], "ok": False,
                    "reason": f"归档下载失败：{err}"}
    try:
        zf = zipfile.ZipFile(zpath)
    except Exception as e:
        return {"provider": "github_zip", "id": src["id"], "ok": False, "reason": f"zip 打开失败：{e}"}

    roots = tuple(src.get("roots") or ())

    def in_roots(path: str) -> bool:
        if not roots:
            return True
        parts = [p for p in path.split("/") if p]
        return any(r in (parts[1:] if len(parts) > 1 else parts) for r in roots)

    members = [m for m in zf.namelist()
               if m.lower().endswith((".jpg", ".jpeg", ".png"))
               and not m.endswith("/") and in_roots(m)]
    groups: dict[str, list[str]] = defaultdict(list)
    for m in members:
        parts = [p for p in m.split("/") if p]
        groups[parts[-2] if len(parts) >= 2 else "unknown"].append(m)
    labels = sorted(groups)
    quota = build_quota(labels, per_specialty)
    rnd = random.Random(seed)
    pulled = 0
    for lab in labels:
        names = sorted(groups[lab])
        rnd.shuffle(names)
        for m in names[: quota.get(lab, 0)]:
            try:
                raw = zf.read(m)
            except Exception:
                continue
            if w.add(raw, lab, Path(m).stem, src, orig_id=m):
                pulled += 1
    return {"provider": "github_zip", "id": src["id"], "ok": True, "pulled": pulled,
            "archive": str(zpath), "labels": {k: len(v) for k, v in sorted(groups.items())}}


# ---------------------------------------------------------------- provider: kaggle
def pull_kaggle(spec: str, src: dict, per_specialty: int, seed: int, w: Writer) -> dict:
    import shutil
    import subprocess

    if not (Path.home() / ".kaggle" / "kaggle.json").exists() and not os.environ.get("KAGGLE_KEY"):
        return {"provider": "kaggle", "id": src["id"], "ok": False,
                "reason": "缺少 Kaggle 凭据（~/.kaggle/kaggle.json）"}
    exe = shutil.which("kaggle")
    if not exe:
        return {"provider": "kaggle", "id": src["id"], "ok": False,
                "reason": "未安装 kaggle CLI：pip install kaggle"}
    dest = RAW_DIR / slug(src["id"])
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([exe, "datasets", "download", "-d", src["id"], "-p", str(dest), "--unzip"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"provider": "kaggle", "id": src["id"], "ok": False,
                "reason": f"kaggle 下载失败：{(r.stderr or r.stdout)[:300]}"}
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in dest.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            groups[p.parent.name].append(p)
    labels = sorted(groups)
    quota = build_quota(labels, per_specialty)
    rnd = random.Random(seed)
    pulled = 0
    for lab in labels:
        items = sorted(groups[lab])
        rnd.shuffle(items)
        for p in items[: quota.get(lab, 0)]:
            if w.add(p.read_bytes(), lab, p.stem, src, orig_id=str(p)):
                pulled += 1
    return {"provider": "kaggle", "id": src["id"], "ok": True, "pulled": pulled,
            "labels": {k: len(v) for k, v in sorted(groups.items())}}


PULLERS = {"hf_parquet": pull_hf_parquet, "hf_files": pull_hf_files,
           "figshare_zip": pull_figshare_zip, "github_zip": pull_github_zip,
           "kaggle": pull_kaggle}


def pull_specialty(spec: str, per_specialty: int, seed: int, w: Writer) -> dict:
    entry = REGISTRY[spec]
    log = {"specialty": spec, "cn": entry["cn"], "attempts": []}
    for role in ("primary", "fallback"):
        src = entry[role]
        if src["provider"] == "manual":
            log["attempts"].append({"role": role, "provider": "manual", "id": src["id"],
                                    "ok": False, "pulled": 0,
                                    "reason": f"需人工获取：{src['note']}"})
            continue
        before = w.n
        try:
            res = PULLERS[src["provider"]](spec, src, per_specialty, seed, w)
        except Exception as e:      # provider 内部异常不应中断整条流水线
            res = {"provider": src["provider"], "id": src["id"], "ok": False, "pulled": 0,
                   "reason": f"{type(e).__name__}: {e}"}
        res["role"] = role
        res["pulled"] = w.n - before
        log["attempts"].append(res)
        if res.get("ok") and res["pulled"] > 0:
            log["succeeded_with"] = f"{role}:{src['id']}"
            break
    return log


def load_manifest_paths() -> set[str]:
    """已记录在清单里的图片路径（重启后避免重复登记）。"""
    if not MANIFEST.exists():
        return set()
    out = set()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.add(json.loads(line)["path"])
        except Exception:
            continue
    return out


def cmd_list() -> int:
    print("== 四专科开源医学图像数据源登记（仓库 ID 已联网核实）==")
    for spec, e in REGISTRY.items():
        print(f"\n[{spec}] {e['cn']}")
        for role in ("primary", "fallback"):
            s = e[role]
            print(f"  {role:<8} provider={s['provider']:<13} id={s['id']}")
            print(f"           license={s.get('license', '-')}")
            print(f"           note={s.get('note', '-')}")
    print(f"\nHF 端点：{HF_ENDPOINT}（国内建议 hf-mirror.com）")
    print(f"图片落点：{IMG_ROOT}")
    return 0


def cmd_verify() -> int:
    if not MANIFEST.exists():
        print(f"清单不存在：{MANIFEST}")
        return 2
    rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = defaultdict(Counter)
    missing = 0
    seen: Counter = Counter()
    for r in rows:
        by[r["specialty"]][r["label"]] += 1
        seen[r["path"]] += 1
        if not (FT_ROOT / r["path"]).exists():
            missing += 1
    dup = sum(v - 1 for v in seen.values() if v > 1)
    # 反向校验：磁盘上存在但清单里没有的图（孤儿文件），会污染训练集统计
    listed = set(seen)
    orphans = []
    for spec in REGISTRY:
        for p in (IMG_ROOT / spec).rglob("*.jpg"):
            rel = str(p.relative_to(FT_ROOT))
            if rel not in listed:
                orphans.append(rel)
    print(f"== 清单统计（{MANIFEST.name}）：{len(rows)} 条 ==")
    for spec in REGISTRY:
        tot = sum(by[spec].values())
        print(f"\n[{spec}] {REGISTRY[spec]['cn']}：{tot} 张")
        for lab, c in by[spec].most_common():
            print(f"    {lab:<32} {c}")
    print(f"\n清单中缺失文件数：{missing}；清单内重复路径数：{dup}；"
          f"磁盘唯一文件数：{len(seen)}")
    print(f"磁盘孤儿文件数（不在清单内）：{len(orphans)}")
    if orphans[:5]:
        print("  样例：" + "；".join(orphans[:5]))
    return 0 if missing == 0 and dup == 0 else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="四专科开源医学图像自动下载 + 预处理")
    ap.add_argument("--specialty", nargs="+", default=["all"],
                    help="一个或多个专科（skin eye ortho ent）或 all")
    ap.add_argument("--per-specialty", type=int, default=800, help="每专科目标张数（500~1000）")
    ap.add_argument("--max-side", type=int, default=1024, help="长边上限像素")
    ap.add_argument("--quality", type=int, default=92, help="JPEG 质量")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="只统计不落盘")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        return cmd_list()
    if args.verify:
        return cmd_verify()

    if "all" in args.specialty:
        specs = list(REGISTRY)
    else:
        specs = list(dict.fromkeys(args.specialty))
        bad = [s for s in specs if s not in REGISTRY]
        if bad:
            print(f"未知专科：{bad}；可选 {list(REGISTRY)}")
            return 2
    META_DIR.mkdir(parents=True, exist_ok=True)
    report = {"per_specialty": args.per_specialty, "max_side": args.max_side,
              "quality": args.quality, "seed": args.seed, "hf_endpoint": HF_ENDPOINT,
              "specialties": []}
    all_records: list[dict] = []
    known_paths = load_manifest_paths()
    for spec in specs:
        print(f"\n===== [{spec}] {REGISTRY[spec]['cn']} 目标 {args.per_specialty} 张 =====", flush=True)
        w = Writer(spec, args.max_side, args.quality, args.dry_run)
        log = pull_specialty(spec, args.per_specialty, args.seed, w)
        log["by_label"] = dict(w.by_label.most_common())
        log["saved"] = w.n
        log["dedup_skipped"] = w.skipped
        report["specialties"].append(log)
        for a in log["attempts"]:
            print(f"  [{'OK ' if a.get('ok') else 'FAIL'}] {a['role']:<8} {a.get('provider','?'):<13} "
                  f"{a.get('id','?')}  pulled={a.get('pulled',0)} {a.get('reason','')}", flush=True)
        print(f"  → {REGISTRY[spec]['cn']} 落盘 {w.n} 张：{dict(w.by_label.most_common())}", flush=True)
        # 每完成一个专科就落一次清单与报告：进程被中断也不丢已完成的专科记录
        if not args.dry_run and w.records:
            fresh = [r for r in w.records if r["path"] not in known_paths]
            known_paths.update(r["path"] for r in fresh)
            with open(MANIFEST, "a", encoding="utf-8") as f:
                for r in fresh:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            all_records.extend(fresh)
            drop = len(w.records) - len(fresh)
            if drop:
                log["manifest_dedup_skipped"] = drop
            w.records.clear()
        (META_DIR / "download_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    (META_DIR / "download_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    total_saved = sum(l.get("saved", 0) for l in report["specialties"])
    if args.dry_run:
        print(f"\n[dry-run] 未写清单；按配额预计落盘 {total_saved} 张")
    else:
        print(f"\n合计写入清单 {len(all_records)} 张（各专科尝试保存合计 {total_saved} 张）；"
              f"清单 → {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
