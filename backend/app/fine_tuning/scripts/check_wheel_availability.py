# -*- coding: utf-8 -*-
"""离线 wheel 可用性前置检查（**零下载成本** · 版本感知）。

背景（为什么需要它）
--------------------
`pack_offline_bundle.py --wheels-only` 用
`pip download --only-binary=:all: --platform manylinux2014_x86_64 --python-version 310`
交叉下载离线 wheel。若 requirements 里有**没有可用 wheel**（或只有 sdist）的包，
pip 会**先下完前面所有包（实测十几 GB）之后**才报 "No matching distribution" 失败。

本脚本只用元数据判定每个顶层依赖在目标平台上是否有 **满足其版本约束** 的可用 wheel，
秒级给出结论，把「下完才失败」变成「跑前就知道」。

⚠️ 本脚本修过的一个真缺陷（2026-09-24）
--------------------------------------
第一版只检查「该包**存在** py3-none-any / cp310-manylinux 的 wheel」，**完全忽略版本约束**，
于是把 `deepspeed>=0.15` 误判为可用 —— 实际 deepspeed 的 wheel 只有
`win_amd64`（Windows）几个版本，**Linux 全部走 sdist**，
`--only-binary=:all:` 必然在下载完 16GB 基座 + 一堆 wheel 之后失败。
现改为：先按 specifier 过滤出版本，再看这些版本里有没有平台匹配的 wheel。
（教训：**"有 wheel" ≠ "有你要求版本的可装 wheel"**。）

判定分类
--------
  wheel  : 存在**满足版本约束**且平台匹配的 wheel → 可用（给出具体版本与文件名）
  sdist  : 有满足版本约束的版本，但**没有平台匹配的 wheel**（只有 sdist）→ 会阻断
  none   : 连满足版本约束的版本都没有 → 会阻断
  err    : 元数据取不到 → 需人工确认（也视为阻断）

用法
----
    python scripts/check_wheel_availability.py
    python scripts/check_wheel_availability.py --platform manylinux2014_aarch64 --python-version 311
    python scripts/check_wheel_availability.py --requirements offline_pack/requirements-train.txt

退出码：0 = 全部可满足；4 = 存在无法满足的包（会阻断 `--wheels-only`）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

# Windows 控制台/重定向默认用 GBK(cp936)，本脚本的 ✅/❌/⚠️ 与中文会触发
# UnicodeEncodeError 直接崩溃（门禁失效）。这里强制 stdout/stderr 走 UTF-8，
# 使其在 cmd / PowerShell / bash 下行为一致。
for _stream in ("stdout", "stderr"):
    try:
        getattr(sys, _stream).reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):
        pass

from packaging.requirements import InvalidRequirement, Requirement      # noqa: E402
from packaging.version import InvalidVersion, Version                   # noqa: E402

FT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REQ = FT_ROOT / "offline_pack" / "requirements-train.txt"
PYPI_JSON = "https://pypi.org/pypi/{pkg}/json"
UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
BAD_TAG = ("macosx", "win_", "win32", "aarch64", "musllinux", "i686", "arm64")


def parse_requirements(path: Path) -> list[str]:
    """抽出顶层依赖（忽略注释、空行、-r/-i 等选项行、内联注释），保留版本约束。"""
    reqs: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        reqs.append(line)
    return reqs


def acceptable_platform_tags(platform: str) -> list[str]:
    """把 pip 的 `--platform` 值展开为**它实际会接受的全部平台标签**。

    为什么不能直接做子串匹配：`--platform manylinux2014_x86_64` 时 pip 除了接受
    `manylinux2014_x86_64`，还接受**更旧**的 manylinux 标签（manylinux1 / manylinux2010 /
    manylinux_2_12 / manylinux_2_17，它们 glibc 要求 ≤ 2.17，向后兼容），
    同时**拒绝更新**的（如 manylinux_2_28，要求 glibc ≥ 2.28）。
    早期版本直接匹配 `manylinux2014` 字面量，把 `manylinux1_x86_64`、
    `manylinux_2_17_x86_64` 这类**实际可用的**轮子误判为不可用（假阴性），
    与它要防的「下完才失败」一样有害。故此处显式展开。
    """
    base = platform.strip().lower()
    if base.startswith("manylinux"):
        arch = base.split("_", 1)[1] if "_" in base else "x86_64"
        older = ["manylinux1", "manylinux2010", "manylinux2014",
                 "manylinux_2_5", "manylinux_2_12", "manylinux_2_17"]
        return [f"{t}_{arch}" for t in older] + [f"linux_{arch}", base]
    return [base]


def wheel_kind(fname: str, platform: str, pyver: str) -> str | None:
    """该 wheel 文件名在本目标平台下是否可用；返回 'pure' / 'native' / None。"""
    if not fname.endswith(".whl"):
        return None
    if fname.endswith("-py3-none-any.whl") or fname.endswith("-py2.py3-none-any.whl"):
        return "pure"
    ctag = f"cp{pyver}"
    tags = acceptable_platform_tags(platform)
    if (ctag in fname or "abi3" in fname) and any(t in fname for t in tags) \
            and not any(b in fname for b in BAD_TAG):
        return "native"
    return None


def pypi_releases(pkg: str, timeout: int = 40) -> dict[str, list[str]]:
    """版本 -> 文件名列表（PyPI 权威元数据）。"""
    req = urllib.request.Request(PYPI_JSON.format(pkg=pkg), headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    out: dict[str, list[str]] = {}
    for ver, files in (data.get("releases") or {}).items():
        names = [f.get("filename", "") for f in files if f.get("filename")]
        if names:
            out[ver] = names
    return out


def classify(req_str: str, platform: str, pyver: str) -> tuple[str, str]:
    """返回 (类别, 说明)。类别 ∈ {wheel, sdist, none, err}。"""
    try:
        req = Requirement(req_str)
    except InvalidRequirement as e:
        return "err", f"约束无法解析: {e}"

    releases = pypi_releases(req.name)
    if not releases:
        return "none", "PyPI 无任何版本记录"

    def satisfying(prereleases: bool) -> list[tuple[Version, str]]:
        got = []
        for ver_s in releases:
            try:
                ver = Version(ver_s)
            except InvalidVersion:
                continue
            if req.specifier.contains(ver, prereleases=prereleases):
                got.append((ver, ver_s))
        return got

    cands = satisfying(prereleases=False) or satisfying(prereleases=True)
    if not cands:
        newest = sorted(releases, key=lambda s: [int(x) if x.isdigit() else 0
                                                 for x in re.split(r"[.+]", s)])[-6:]
        return "none", (f"无满足 {req.specifier or '(任意版本)'} 的版本；"
                        f"PyPI 最新几个版本：{newest}")

    best = max(cands, key=lambda t: t[0])
    # 在满足约束的版本里找平台匹配的 wheel（优先最新）
    for ver, ver_s in sorted(cands, key=lambda t: t[0], reverse=True):
        kinds = [wheel_kind(n, platform, pyver) for n in releases[ver_s]]
        picks = [n for n, k in zip(releases[ver_s], kinds) if k]
        if picks:
            return "wheel", f"{req.name}=={ver_s}  ->  {picks[0]}"
    # 没有可用 wheel：说明这些版本只有 sdist / 平台不符
    sdist_n = sum(1 for n in releases[best[1]] if n.endswith((".tar.gz", ".zip")))
    whl_n = sum(1 for n in releases[best[1]] if n.endswith(".whl"))
    other_whl = [n for n in releases[best[1]] if n.endswith(".whl")]
    return "sdist", (f"最高可用版本 {best[1]}：wheel={whl_n}（平台全不符）sdist={sdist_n}"
                     f"；现有 wheel 文件名示例={other_whl[:3]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="离线 wheel 可用性前置检查（零下载 · 版本感知）")
    ap.add_argument("--requirements", default=str(DEFAULT_REQ))
    ap.add_argument("--platform", default="manylinux2014_x86_64")
    ap.add_argument("--python-version", default="310")
    args = ap.parse_args(argv)

    req = Path(args.requirements)
    if not req.exists():
        print(f"[FATAL] 找不到 requirements：{req}")
        return 2
    specs = parse_requirements(req)
    print(f"目标平台：{args.platform} / cp{args.python_version}"
          f" | 顶层依赖 {len(specs)} 个 | 来源 {req}\n")

    groups: dict[str, list[tuple[str, str]]] = {"wheel": [], "sdist": [], "none": [], "err": []}
    for s in specs:
        try:
            cat, info = classify(s, args.platform, args.python_version)
        except Exception as e:                                    # noqa: BLE001
            cat, info = "err", f"{type(e).__name__}: {e}"
        groups[cat].append((s, info))

    label = {"wheel": "✅ 有满足版本约束的平台 wheel（可离线装）",
             "sdist": "❌ 只有 sdist / 平台不符 → --only-binary=:all: 会失败",
             "none": "❌ 无满足版本约束的版本",
             "err": "⚠️ 元数据获取失败（需重试或人工确认）"}
    for key in ("wheel", "sdist", "none", "err"):
        rows = groups[key]
        print(f"{label[key]} —— {len(rows)} 个")
        for s, info in rows:
            print(f"     {s:<34} {info}")
        print()

    blockers = len(groups["sdist"]) + len(groups["none"]) + len(groups["err"])
    if blockers:
        print(f"[结论] 存在 {blockers} 个会阻断的依赖（sdist={len(groups['sdist'])}、"
              f"none={len(groups['none'])}、err={len(groups['err'])}）"
              f" → 直接跑 --wheels-only 会失败。")
        print("       处置：① 从 requirements 移出并注释原因（如 deepspeed：Linux 只有 sdist）；")
        print("             ② 或单独用 `pip download --no-binary=:all: --no-deps <pkg>` 取 sdist 附带进包。")
        return 4
    print("[结论] 全部依赖在目标平台均有满足版本约束的 wheel → 可安全执行 --wheels-only。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
