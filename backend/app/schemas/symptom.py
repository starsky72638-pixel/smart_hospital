"""症状与医疗上下文（对应完善程序文档第 9.2、11、13、42 节）。

职责边界：定义**结构化的症状信息**与**多模态医疗上下文**的数据形状。
不含判断逻辑，也不含持久化逻辑。

这是全项目最关键的一组契约。第 43 节明确说明：不能只把聊天历史塞给模型，
而要「原始对话 → 信息抽取 → 结构化医疗 Context → Agent 使用」。
本模块就是那个中间的「结构化医疗 Context」。

第 9.2 节的例子：用户说「我的右眼这几天一直红，而且特别痒，早上起来还有一点
分泌物」，应被抽取为 部位=右眼 / 主要症状=[眼红,瘙痒,分泌物] / 持续时间=几天 /
时间特点=早晨明显。`SymptomProfile` 即这一结构的类型。
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

#: 包裹符号。模型常把字段值写成 `[眼睛]`、`(两年)`、`<数日>`、`'一个星期'`——
#: 「只抽用户真正说过的内容」意味着这些符号本就不该出现，就地剥掉。
_WRAPPERS = "[]{}()（）<>《》【】「」『』\"'“”‘’"

#: 「其实什么都没提供」的元描述。模型在字段确实为空时，会把提示词里的模板语
#: （框架占位符「（尚未获取到有效症状信息）」）或自己的说明性元话语
#: （实测自造串：「(未提及时间规律，如“每天”、“每次上火后”)」）抄进字段值。
#: 这类值必须归零，否则字段**非空**，会被 `routing.should_ask_followup`
#: 当成「已经问到了」，把该问的问题吞掉。
_ABSENCE_RE = re.compile(
    r"尚未获取|未提及|未提供|未获取|无法获取|未明确|没有提及|未获得|未说明|"
    r"不详|未知|未采集|无法确定|未检测|无相关|未观察到"
)

#: 只看有没有「实词」——用来丢弃 `...`、`],` 这类纯标点的畸形值。
_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]")

#: 成对包裹符号。**只剥成对的**——`轻微（可忍受）` 里的 `）` 与开头的 `轻`
#: 并不构成一对，所以不会被误剥；而 `[眼睛]`、`'一个星期'`、`<数日>` 会。
_PAIRS = {
    "[": "]", "{": "}", "(": ")", "（": "）", "<": ">", "《": "》",
    "【": "】", "「": "」", "『": "』",
    '"': '"', "'": "'", "“": "”", "‘": "’",
}

#: 值内部的分隔符。`body_part` 与 `duration` 允许出现多段
#: （提示词原文：「出现多个部位时用顿号连成一个字符串（如「面部、颈部」）」）。
_SEP_RE = re.compile(r"[、，,；;/|]+")

#: 删除所有包裹符号（含**不成对的内部**符号，如 `[大脚趾]关节处`）。
#: 只对 `body_part` / `duration` 这两个「纯短语」字段使用——
#: 提示词给它们定的契约就是不加包裹的短语，所以整段清除是安全的。
_UNWRAP_TABLE = str.maketrans("", "", _WRAPPERS)


def _strip_wrappers(text: str) -> str:
    """反复剥掉**成对**的首尾包裹符号（`[（眼睛）]` → `眼睛`）。"""
    text = text.strip()
    for _ in range(6):
        if len(text) >= 2 and _PAIRS.get(text[0]) == text[-1]:
            text = text[1:-1].strip()
        else:
            break
    return text


def _is_blank(text: str) -> bool:
    """空串、纯标点、或整段只是「没提供」的元描述。"""
    return not text or not _WORD_RE.search(text) or bool(_ABSENCE_RE.search(text))


def _clean_scalar(value: Any, *, multi: bool) -> str:
    """归一化模型抽取出的字符串字段值（确定性，无业务判断）。

    `multi=True`（`body_part` / `duration`）时先整段去掉包裹符号，
    再按分隔符切开、丢弃空段、用顿号拼回——
    这样 `[脸]，[耳朵后面], [脖子]` 会变成 `脸、耳朵后面、脖子`，
    而不是残留 `脸]，[耳朵后面], [脖子` 这种半剥状态。
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""

    # ★ 整段先判「是否只是没提供」。必须在切分**之前**判：
    # `（未提及时间规律，如“每天”、“每次上火后”）` 一旦被顿号切碎，
    # 每一段都不再匹配，元描述就会漏检并被当成有效值。
    if _is_blank(_strip_wrappers(text)):
        return ""

    if multi:
        parts = [_strip_wrappers(p) for p in _SEP_RE.split(text.translate(_UNWRAP_TABLE))]
        text = "、".join(p for p in parts if not _is_blank(p))

    text = _strip_wrappers(text)
    return "" if _is_blank(text) else text


#: 追问时用得上的字段 → 中文说明。
#:
#: 放在症状定义旁边而不是路由层：它是 `SymptomProfile` 字段的口语化说法，
#: 字段改了这里就该跟着改。消费方有两处——`graph/routing.py` 决定要不要追问，
#: `models/providers.py` 的 mock 用它拼问题文本。
FIELD_LABELS: dict[str, str] = {
    "body_part": "症状的具体部位",
    "symptoms": "主要症状是什么样",
    "duration": "症状持续了多久",
}


class SymptomProfile(BaseModel):
    """结构化症状（第 13 节「症状状态」段落）。

    所有字段都允许为空——多轮问诊中信息是逐步补齐的，
    缺信息是常态而不是错误。
    """

    body_part: str = Field(default="", description="症状部位，如「右眼」「左膝」")
    symptoms: list[str] = Field(default_factory=list, description="主要症状列表")
    duration: str = Field(default="", description="持续时间，如「三天」「约两周」")
    severity: str = Field(default="", description="严重程度描述")
    trend: str = Field(default="", description="变化趋势，如「逐渐加重」「无明显变化」")
    triggers: list[str] = Field(default_factory=list, description="诱发因素")
    relievers: list[str] = Field(default_factory=list, description="缓解因素")
    accompanying: list[str] = Field(
        default_factory=list, description="伴随症状，如发热、分泌物"
    )
    time_pattern: str = Field(default="", description="时间特点，如「早晨明显」")
    raw_text: str = Field(default="", description="抽取所依据的原始描述")

    @field_validator("body_part", "duration", mode="before")
    @classmethod
    def _normalize_multipart(cls, value: Any) -> str:
        """多段字段：剥壳后按分隔符切开再拼回。"""
        return _clean_scalar(value, multi=True)

    @field_validator("severity", "trend", "time_pattern", mode="before")
    @classmethod
    def _normalize_scalar(cls, value: Any) -> str:
        """单值字段：剥掉包裹符号、把「没提供」的元描述归零。

        与 `_coerce_list` 同理：与其让 `[眼睛]`、`（尚未获取到有效症状信息）`
        这类值一路传到追问闸门、专科 Prompt 和最终回答里，
        不如在契约边界上一次性归一化。原生值仍可从模型原始回复追溯。
        """
        return _clean_scalar(value, multi=False)

    @field_validator("symptoms", "triggers", "relievers", "accompanying", mode="before")
    @classmethod
    def _coerce_list(cls, value: Any) -> list[str]:
        """容忍模型返回字符串或 null，并逐项做与标量相同的归一化。

        LLM 结构化输出偶尔会把数组写成「眼红、瘙痒」这样的字符串。
        与其让整轮问诊失败，不如就地归一化——医疗场景下丢失一次抽取
        的代价远大于格式上的宽松。
        """
        if value is None:
            return []
        if isinstance(value, str):
            parts = [
                chunk.strip()
                for chunk in value.replace("、", ",").replace("，", ",").split(",")
            ]
            return [c for c in (_clean_scalar(p, multi=False) for p in parts) if c]
        if isinstance(value, (list, tuple)):
            return [c for c in (_clean_scalar(item, multi=False) for item in value) if c]
        cleaned = _clean_scalar(value, multi=False)
        return [cleaned] if cleaned else []

    def merge(self, newer: "SymptomProfile") -> "SymptomProfile":
        """用新一轮抽取结果增量合并（第 42 节「症状变化」）。

        规则：标量字段非空即覆盖；列表字段取并集去重。
        这样用户补充「已经四天了」不会把之前抽到的「右眼」抹掉。
        """
        merged = self.model_dump()
        incoming = newer.model_dump()

        for scalar in ("body_part", "duration", "severity", "trend", "time_pattern"):
            if incoming.get(scalar):
                merged[scalar] = incoming[scalar]

        for seq in ("symptoms", "triggers", "relievers", "accompanying"):
            merged[seq] = list(dict.fromkeys([*merged.get(seq, []), *incoming.get(seq, [])]))

        # raw_text 始终累积，保留用户原始表达以便追溯
        if incoming.get("raw_text"):
            merged["raw_text"] = incoming["raw_text"]

        return SymptomProfile(**merged)

    def is_empty(self) -> bool:
        """是否没有抽到任何有效症状信息。"""
        return not (self.symptoms or self.body_part)

    def summary(self) -> str:
        """生成给模型看的一行摘要（喂给专科 Agent 的标准化输入）。"""
        parts: list[str] = []
        if self.body_part:
            parts.append(f"部位：{self.body_part}")
        if self.symptoms:
            parts.append(f"主要症状：{'、'.join(self.symptoms)}")
        if self.duration:
            parts.append(f"持续时间：{self.duration}")
        if self.severity:
            parts.append(f"严重程度：{self.severity}")
        if self.trend:
            parts.append(f"变化趋势：{self.trend}")
        if self.time_pattern:
            parts.append(f"时间特点：{self.time_pattern}")
        if self.triggers:
            parts.append(f"诱发因素：{'、'.join(self.triggers)}")
        if self.relievers:
            parts.append(f"缓解因素：{'、'.join(self.relievers)}")
        if self.accompanying:
            parts.append(f"伴随症状：{'、'.join(self.accompanying)}")
        return "\n".join(parts) if parts else "（尚未获取到有效症状信息）"


class MediaAsset(BaseModel):
    """多模态上下文中的一个媒体引用（第 44 节）。

    注意这里存的是**文件引用**（file_id）而不是二进制数据——
    第 44 节要求 Agent State 只保存文件引用和必要的解析信息。
    """

    file_id: str = Field(description="files 表主键")
    kind: str = Field(default="image", description="image 或 report")
    name: str = Field(default="", description="原始文件名")
    # 图片：模型对图片的客观观察描述（由 Multimodal Analyzer 生成）
    # 报告：抽取出的文本（PDF 走 pypdf）
    observation: str = Field(default="", description="该媒体的解析结果或观察描述")


class MedicalContext(BaseModel):
    """多模态医疗上下文（第 11 节）。

    第 11 节要求「文本、图片、报告最终统一进入 Multimodal Medical Context」，
    并且未来增加 CT / MRI / X 光 / 超声 / 病理图片时不需要重新设计架构——
    因此媒体统一放在 `media` 列表里，而不是为每种模态单开字段。
    """

    # ---- 用户基本信息（第 11 节「基本信息」）----
    user_nickname: str = Field(default="")
    age_group: str = Field(default="", description="年龄段，如「儿童」「成年」「老年」")

    # ---- 当前与历史症状（第 11 节「当前症状」「历史症状」）----
    current_symptom: SymptomProfile = Field(default_factory=SymptomProfile)

    # ---- 多模态数据（第 11 节「图片」「文档」「检查信息」）----
    media: list[MediaAsset] = Field(default_factory=list)

    # ---- 已完成的分析（第 42 节 Medical Context Memory）----
    completed_specialties: list[str] = Field(
        default_factory=list, description="已调用过的专科 key，避免重复分析"
    )
    asked_questions: list[str] = Field(
        default_factory=list, description="已问过的问题，避免重复追问（第 13 节「已询问信息」）"
    )
    asked_fields: list[str] = Field(
        default_factory=list,
        description="已追问过的**信息字段**（如 duration / triggers），避免换个说法重复问",
    )

    # ---- 风险（第 13 节「医疗安全状态」）----
    risk_level: int = Field(default=0, description="当前已知的最高风险等级")
    emergency_signals: list[str] = Field(
        default_factory=list, description="命中过的急症信号 id"
    )

    def to_prompt_block(self) -> str:
        """渲染成喂给模型的文本块。

        刻意**不包含原始聊天记录**——第 43 节说明了原因：
        Token 增长、信息混乱、旧症状影响当前判断。
        """
        lines = ["【结构化症状】", self.current_symptom.summary()]
        if self.media:
            lines.append("")
            lines.append("【多模态资料】")
            for index, asset in enumerate(self.media, start=1):
                label = "报告" if asset.kind == "report" else "图片"
                detail = asset.observation or "（尚未解析）"
                lines.append(f"{label}{index}（{asset.name}）：{detail}")
        if self.completed_specialties:
            lines.append("")
            lines.append(f"【已完成专科分析】{'、'.join(self.completed_specialties)}")
        return "\n".join(lines)

    def merge_symptom(self, profile: SymptomProfile) -> None:
        """增量合并新抽取的症状。"""
        self.current_symptom = self.current_symptom.merge(profile)


__all__ = ["FIELD_LABELS", "MediaAsset", "MedicalContext", "SymptomProfile"]
