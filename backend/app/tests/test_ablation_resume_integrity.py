"""断点续跑的行完整性校验（P0 工程修复 #3）。

`run_ablation_2x6.read_done_ids()` 旧实现只比对表头，于是**撕裂的最后一行**会被
误判为「已完成」并永久跳过（分母静默少 1）。修复后：

  - 严格模式（`ABLATION_STRICT_RESUME` 默认 "1"）：末行无换行结尾 ⇒ 就地截断到
    最后一个换行边界，被截掉的残行**不计入已完成**（下次会重跑）；
  - 中间行字段数不符 ⇒ 返回 None（该臂文件视为无效、将重写）；
  - `ABLATION_STRICT_RESUME=0` ⇒ 退回旧行为（不修复、不校验，仅告警）。

Runner 位于 WorkBuddy 工作区、不在 `app` 包内，用 importlib 按路径加载；
路径可用环境变量 `SH_ABLATION_RUNNER` 覆盖，找不到则 skip。
"""

from __future__ import annotations

import csv
import importlib.util
import os
from pathlib import Path

import pytest

_DEFAULT_RUNNER = Path(
    r"C:\Users\lenovo\WorkBuddy\2026-09-21-23-14-27\paper2_audit\ablation\run_ablation_2x6.py"
)
_RUNNER_MOD = None


def _runner():
    """加载（并缓存）消融 Runner 模块；不可用时 skip。"""
    global _RUNNER_MOD
    if _RUNNER_MOD is not None:
        return _RUNNER_MOD
    path = Path(os.environ.get("SH_ABLATION_RUNNER") or _DEFAULT_RUNNER)
    if not path.exists():
        pytest.skip(f"消融 Runner 不存在，跳过：{path}")
    spec = importlib.util.spec_from_file_location("_ablation_runner_under_test", path)
    assert spec and spec.loader, f"无法为 {path} 创建导入规格"
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"无法导入消融 Runner（{type(exc).__name__}: {exc}）")
    _RUNNER_MOD = mod
    return mod


def _row(runner, sid: str) -> dict:
    row = {c: f"{c}={sid}" for c in runner.COLS}
    row["sample_id"] = sid
    return row


def _torn_tail(runner, sid: str) -> str:
    """构造一条「写到一半」的撕裂行（无结尾换行），且 sample_id 恰好落在其列位。"""
    sid_idx = runner.COLS.index("sample_id")
    return "," * sid_idx + sid


def _write_arm(runner, path: Path, *, rows=("A",), torn_tail: str = "") -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=runner.COLS)
        w.writeheader()
        for sid in rows:
            w.writerow(_row(runner, sid))
        f.flush()
        if torn_tail:
            f.write(torn_tail)  # 故意不补结尾换行 —— 模拟写到一半被撕裂


def test_torn_last_line_truncated_and_excluded(tmp_path, monkeypatch):
    runner = _runner()
    monkeypatch.setenv("ABLATION_STRICT_RESUME", "1")
    p = tmp_path / "P0_off_detail.csv"
    _write_arm(runner, p, rows=("A",), torn_tail=_torn_tail(runner, "T9"))

    raw = p.read_text(encoding="utf-8-sig")
    assert not raw.endswith("\n"), "夹具应构造出「末行无换行结尾」的撕裂状态"
    assert raw.endswith("T9")

    done = runner.read_done_ids(p)

    assert done == {"A"}, "撕裂的最后一行（T9）不得被计入已完成"
    fixed = p.read_text(encoding="utf-8-sig")
    assert fixed.endswith("\n"), "文件应被修复到以换行结尾"
    assert "T9" not in fixed, "撕裂的残行应被截断删除"
    assert len(fixed.rstrip("\n").splitlines()) == 2, "表头 + 1 条既有进度应被保留"


def test_middle_row_bad_field_count_returns_none(tmp_path, monkeypatch):
    runner = _runner()
    monkeypatch.setenv("ABLATION_STRICT_RESUME", "1")
    p = tmp_path / "P0_vector_detail.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=runner.COLS)
        w.writeheader()
        w.writerow(_row(runner, "A"))
        f.write("only,two\n")  # 中间坏行：字段数远小于 len(COLS)
        w.writerow(_row(runner, "C"))

    assert runner.read_done_ids(p) is None, "中间行字段数不符 ⇒ 判定文件无效"


def test_wrong_header_returns_none(tmp_path, monkeypatch):
    runner = _runner()
    monkeypatch.setenv("ABLATION_STRICT_RESUME", "1")
    p = tmp_path / "bad_header.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8-sig")
    assert runner.read_done_ids(p) is None


def test_header_only_returns_empty_set(tmp_path, monkeypatch):
    runner = _runner()
    monkeypatch.setenv("ABLATION_STRICT_RESUME", "1")
    p = tmp_path / "header_only.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        csv.DictWriter(f, fieldnames=runner.COLS).writeheader()
    assert runner.read_done_ids(p) == set(), "仅表头 ⇒ 空集合（可安全续写）"


def test_strict_disabled_falls_back_to_old_behaviour(tmp_path, monkeypatch):
    runner = _runner()
    monkeypatch.setenv("ABLATION_STRICT_RESUME", "0")
    p = tmp_path / "P0_hybrid_detail.csv"
    _write_arm(runner, p, rows=("A",), torn_tail=_torn_tail(runner, "T9"))

    done = runner.read_done_ids(p)

    assert done is not None and "T9" in done, "关闭严格模式后应退回旧行为（残行当已完成）"
    assert not p.read_text(encoding="utf-8-sig").endswith("\n"), "关闭严格模式时不应修复文件"
