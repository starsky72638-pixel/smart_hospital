"""上下文 → 提示词文本块的渲染（对应完善程序文档第 30、31 节）。

职责边界：把**结构化对象**渲染成喂给模型的文本块。全是纯函数，无副作用。

为什么单独成模块
----------------
第 30 节要求「Prompt 不能散落在 Agent 实现中」。上一版把这些拼接写在各个节点里，
结果是「同一个症状块」在不同节点被渲染成不同样子，模型看到的信息不一致。
集中到这里后，任何节点渲染症状都必须调用 `symptom_block()`。

注意这里**只做渲染，不做裁剪**：哪些字段为空就省略哪一行，
而不是填「未知」「不详」——那会让模型以为用户真的说了这些。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from app.schemas.symptom import MediaAsset, SymptomProfile

#: 症状为空时的提示语。刻意与「用户说了某某」区分开。
_EMPTY_SYMPTOM = "（尚未获取到有效症状信息）"

_EMPTY_MEDIA = "（本轮没有附件）"


def symptom_block(profile: SymptomProfile | Mapping[str, Any] | None) -> str:
    """渲染结构化症状。"""
    if profile is None:
        return _EMPTY_SYMPTOM
    if isinstance(profile, Mapping):
        profile = SymptomProfile.model_validate(profile)
    return profile.summary()


def media_block(assets: Iterable[MediaAsset | Mapping[str, Any]] | None) -> str:
    """渲染多模态解析结果（图片观察 + 报告文本）。

    这是喂给**专科 Agent 与融合节点**的形式——它们看到的是已经解析好的文字，
    不需要重新读图（第 11 节：多模态是系统能力，不是某个节点的临时能力）。
    """
    if not assets:
        return _EMPTY_MEDIA

    lines: list[str] = []
    for index, asset in enumerate(assets, start=1):
        item = MediaAsset.model_validate(asset) if isinstance(asset, Mapping) else asset
        label = "报告" if item.kind == "report" else "图片"
        name = f"（{item.name}）" if item.name else ""
        detail = item.observation or "（尚未解析）"
        lines.append(f"{label}{index}{name}：{detail}")
    return "\n".join(lines)


def media_list_block(
    items: Iterable[Mapping[str, Any]] | None,
) -> str:
    """渲染**待分析**的附件清单（喂给 Multimodal Analyzer）。

    与 `media_block()` 的区别：这里是「还没看过」的清单，所以要带上 file_id
    让模型把观察结果按文件对回来；`media_block()` 是「已经看过」的结果。

    `file_id` 会同时通过 `ModelRequest.metadata` 传给 mock，
    这就是 mock 能生成形状正确的观察结果的原因（见 `models/providers.py`）。
    """
    if not items:
        return _EMPTY_MEDIA

    lines: list[str] = []
    for item in items:
        file_id = item.get("file_id", "")
        kind = item.get("kind", "image")
        label = "检查报告" if kind == "report" else "症状图片"
        name = item.get("name") or "未命名"
        lines.append(f"- file_id={file_id} | 类型={label} | 文件名={name}")
    return "\n".join(lines)


def specialty_catalog_block(
    specs: Iterable[Any], analyzed: Iterable[str] = (), *, target_of: Any = None
) -> str:
    """渲染可选专科目录（喂给路由节点，第 16 节）。

    只给 key、中文名与能力范围——**不给提示词内容**，
    路由节点不需要知道各专科怎么分析（第 26 节的解耦要求）。

    Args:
        analyzed: 本会话**之前几轮**已经分析过的专科 key。它们仍然留在目录里、
            仍然可以被选中，只是被标注出来。标注而不是剔除，原因见
            `graph/nodes.py::dispatch` —— 简言之，「已经分析过」不等于
            「永远不能再分析」：症状是会变的，新信息落在旧专科上是常态。
        target_of: 条目 → 它最终归属的 Agent key。默认 `spec.key`。
            只有路由目录（`ROUTING_CATALOG`）需要传：那里的「眼科」「耳鼻喉科」
            是两条**呈现条目**，都归属同一个 `ent_eye`，标注「已分析过」时必须
            按归属 key 比对，否则五官科分析过一轮后两个条目都不会被标记。
    """
    done = set(analyzed)
    resolve = target_of or (lambda spec: spec.key)
    lines: list[str] = []
    for spec in specs:
        capabilities = "、".join(getattr(spec, "capabilities", ()) or ())
        mark = "　［本会话已分析过］" if resolve(spec) in done else ""
        lines.append(f"- `{spec.key}`（{spec.name}）：{capabilities}{mark}")
    return "\n".join(lines) if lines else "（当前没有可用的专科能力）"


def focus_questions_block(questions: Iterable[str] | None) -> str:
    """渲染主 Agent 指定给专科的重点关注问题（第 19 节）。"""
    items = [q for q in (questions or []) if q]
    if not items:
        return "（主 Agent 未指定额外关注点）"
    return "\n".join(f"- {q}" for q in items)


def asked_questions_block(questions: Iterable[str] | None) -> str:
    """渲染已问过的问题，供追问节点去重（第 13 节「已询问信息」）。"""
    items = [q for q in (questions or []) if q]
    if not items:
        return "（尚未问过任何问题）"
    return "\n".join(f"- {q}" for q in items)


def attachments_block(items: Iterable[Mapping[str, Any]] | None) -> str:
    """渲染本轮附带文件，供意图识别节点判断意图（第 14.1 节）。"""
    listed = list(items or [])
    if not listed:
        return "（本轮没有附带文件）"
    lines = []
    for item in listed:
        kind = item.get("kind", "image")
        label = "检查报告" if kind == "report" else "图片"
        lines.append(f"- {label}：{item.get('name') or '未命名'}")
    return "\n".join(lines)


def risk_block(assessment: Any) -> str:
    """渲染风险初筛结果，供融合与最终回答节点参考。"""
    if assessment is None:
        return "（尚未进行风险初筛）"

    level = int(getattr(assessment, "level", 0) or 0)
    from app.schemas.common import RiskLevel

    label = {
        0: "一般咨询",
        1: "建议关注",
        2: "建议近期就医",
        3: "需要尽快就医",
        4: "紧急风险",
    }.get(level, f"等级 {level}")

    lines = [f"等级：{level}（{label}）"]
    rationale = getattr(assessment, "rationale", "")
    if rationale:
        lines.append(f"判断依据：{rationale}")
    signals = list(getattr(assessment, "signals", ()) or ())
    if signals:
        lines.append(f"命中的危险信号：{'、'.join(signals)}")
    rule_hits = list(getattr(assessment, "rule_hits", ()) or ())
    if rule_hits:
        lines.append(f"规则层命中：{'、'.join(rule_hits)}")
    return "\n".join(lines)


def specialist_block(results: Mapping[str, Any] | None) -> str:
    """渲染各专科分析结果（喂给融合节点，第 37 节）。

    对 `status != ok` 的专科**如实标注不可用**，而不是跳过——
    第 64 节要求主 Agent 不得编造失败专科的结论，融合节点必须看到失败事实。
    """
    if not results:
        return "（本轮没有专科分析结果）"

    chunks: list[str] = []
    for key, raw in results.items():
        result = raw if not isinstance(raw, Mapping) else raw
        get = result.get if isinstance(result, Mapping) else lambda n, d="": getattr(result, n, d)

        name = get("specialty_name") or key
        status = get("status", "ok")

        if status != "ok":
            chunks.append(
                f"### {name}（{key}）\n"
                f"状态：分析不可用\n"
                f"原因：{get('error') or '未说明'}\n"
                f"**不要为这个专科编造任何结论。**"
            )
            continue

        lines = [f"### {name}（{key}）", f"状态：正常"]
        if get("symptoms_summary"):
            lines.append(f"相关症状总结：{get('symptoms_summary')}")

        def _bullets(label: str, field: str) -> None:
            values = [v for v in (get(field, []) or []) if v]
            if values:
                lines.append(f"{label}：")
                lines.extend(f"  - {v}" for v in values)

        _bullets("可能方向", "possible_directions")
        _bullets("支持症状", "supporting_symptoms")
        _bullets("不确定因素", "uncertainties")
        _bullets("建议补充信息", "suggested_info")
        _bullets("建议检查", "suggested_exams")

        urgency = get("urgency", 0)
        if urgency:
            lines.append(f"就医紧急程度：{urgency}（0-4 级）")

        chunks.append("\n".join(lines))

    return "\n\n".join(chunks)


def question_list_block(questions: Iterable[str] | None) -> str:
    """把追问问题渲染成给用户看的编号列表。"""
    items = [q for q in (questions or []) if q]
    if not items:
        return ""
    return "\n".join(f"{index}. {q}" for index, q in enumerate(items, start=1))


__all__ = [
    "asked_questions_block",
    "attachments_block",
    "focus_questions_block",
    "media_block",
    "media_list_block",
    "question_list_block",
    "risk_block",
    "specialist_block",
    "specialty_catalog_block",
    "symptom_block",
]
