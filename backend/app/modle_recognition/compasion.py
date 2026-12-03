# 金标 vs 模型预测的对比表格（左=你的标注，右=模型预测）

"""金标 vs 模型预测的对比表格（用于定位模型哪里分诊不对）。

把 `contact.evaluate_sign_data()` 产出的评估明细（evaluation_details）
渲染成一张 HTML 对比表格：左边是人工标注的金标科室，右边是模型实际
路由到的科室，一眼看清「哪几条错了、错到了哪个科」。

渲染结果由 `ability_map` 的 `/api/metrics` 接口返回（comparison_html 字段），
前端插到指标卡片、柱状图、ROC/PR 曲线之后展示。

不编造数据：表格每一行都来自评估明细——金标来自 sign.json 的人工标注，
预测来自真实模型的 `routing.specialties`。
"""

from __future__ import annotations

from typing import Any


def _escape(text: Any) -> str:
    """转义 HTML 特殊字符，防止表格内容破坏页面结构。"""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_comparison_rows(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把评估明细整理成表格行（结构化数据，供渲染或进一步处理）。

    每行字段：index / image / symptom / golden / predicted（合并字符串）/
    correct。
    """
    rows: list[dict[str, Any]] = []
    for d in details:
        predicted = d.get("predicted") or []
        rows.append(
            {
                "index": d.get("index"),
                "image": d.get("image", ""),
                "symptom": d.get("symptom", ""),
                "golden": d.get("golden", ""),
                "predicted": (
                    "、".join(str(p) for p in predicted)
                    if predicted
                    else "（未匹配到专科）"
                ),
                "correct": bool(d.get("correct")),
            }
        )
    return rows


def render_comparison_table(details: list[dict[str, Any]]) -> str:
    """把评估明细渲染成 HTML 对比表格（左=金标，右=模型预测）。

    Returns:
        一张 ``<table class="cmp">``；details 为空时返回空字符串。
    """
    rows = build_comparison_rows(details)
    if not rows:
        return ""

    cells = []
    for r in rows:
        mark = "✓" if r["correct"] else "✗"
        color = "#1d9e75" if r["correct"] else "#e24b4a"
        cells.append(
            "<tr>"
            f'<td>{r["index"]}</td>'
            f'<td>{_escape(r["image"])}</td>'
            f'<td>{_escape(r["symptom"])}</td>'
            f'<td><strong>{_escape(r["golden"])}</strong></td>'
            f'<td>{_escape(r["predicted"])}</td>'
            f'<td style="color:{color};font-weight:500">{mark}</td>'
            "</tr>"
        )
    body = "".join(cells)
    return (
        '<table class="cmp">'
        "<thead><tr>"
        "<th>#</th><th>图片</th><th>症状描述</th>"
        "<th>你的标注（金标）</th><th>模型预测</th><th>结果</th>"
        "</tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )
