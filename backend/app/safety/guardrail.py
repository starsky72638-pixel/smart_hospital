"""独立安全层（对应完善程序文档第 41、49 节）。

职责边界：**不依赖模型的规则判断**。输入侧扫急症信号，输出侧扫违规措辞。

第 41 节原文：

> 系统必须拥有独立的安全层，不要完全依赖 LLM 自己遵守 Prompt。

这句话决定了本模块的两个设计约束：

1. **不调用模型。** 一旦这里也去问 LLM「这段话安全吗」，安全层就退化成
   「让模型自审」——同一个模型在生成时没守住的规矩，自审时同样守不住。
   这里只有关键词与正则，结论可复现、可审计、可单元测试。
2. **规则外置成数据。** 词表在 `config/risk_rules.json` 里（第 49 节），
   调整医学规则不需要改代码。改错了正则会启动即失败，不会静默失效。

输入侧与输出侧的分工
--------------------
- 输入侧 `screen_input()`：从用户文本里找急症关键词。命中 4 级时主图会
  **直接短路到紧急就医**，连模型调用都不等（第 15 节 Safety First）。
  这样即使模型服务整个挂掉，胸痛的用户仍然拿得到「立即急诊」的提示。
- 输出侧 `sanitize_output()`：检查模型产出里的确定性诊断措辞、危险用药建议、
  虚构检查结果、虚假安慰，以及免责声明是否缺失。免责声明**自动补**，
  违规措辞则**标记 + 加警示条**，不改写正文（理由见该函数文档）。

已知局限（刻意保留，不做过度设计）
----------------------------------
关键词匹配必然会误判。「我没有胸闷」也会命中「胸闷」。这里用了一个
**位置化的否定前缀检查**（否定词必须紧邻关键词之前）来消掉最常见的几种否定式，
但它不是句法分析：把否定词放在更远处（「胸痛倒是没有」）仍然会误报。

这个方向的不对称是刻意的：漏判一个胸痛用户，代价是一条命；误判一个
「我胸口不痛」的用户，代价是看到一条多余的急诊提示。规则永远往高估的方向偏。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.config.risk_rules import EmergencyPattern, get_risk_rules
from app.logging_config import get_logger
from app.schemas.common import RiskLevel

logger = get_logger(__name__)

#: 系统统一附加的免责声明（`prompts/common/disclaimer.md` 的「统一免责声明文本」）。
#: 这里写死一份而不是去读 Prompt 模板：Prompt 是给模型看的指令，
#: 而这段是给**用户**看的展示文本，两者的读者和生命周期都不同。
#: 模板里那段「模型不需要重复这段声明」的说明也印证了这个分工。
DISCLAIMER_TEXT = "AI 分析结果仅用于健康咨询、症状初筛和就医分诊参考，不能替代医生诊断。"

#: 出现违规措辞时加在回答开头的警示条。
VIOLATION_NOTICE = (
    "> ⚠️ 本次回答中有措辞未通过系统的安全校验，"
    "已在下文标注。请以医生面诊结论为准。"
)

#: 否定前缀。要求**紧邻**关键词之前出现，因此比「全文包含否定词」精确得多。
#: 刻意不收单独的「不」：那会让「不排除胸痛」被判成否定，
#: 而「不排除」恰恰是很强的阳性表述。
_NEGATION_PREFIXES: tuple[str, ...] = (
    "没有",
    "没",
    "未",
    "未曾",
    "无",
    "否认",
    "不会",
    "不是",
    "不伴",
    "不觉得",
    "从未",
    "非",
)

#: 可以让否定词与症状词隔开一个的「发生类」动词。
#:
#: 「未曾出现意识不清」里否定词与症状之间隔了一个「出现」，而上面的
#: 紧邻检查只看窗口末尾，看不到它——于是最配合的那部分用户
#: （回答「有没有出现过 X」时照抄问法）会被判成急症。
#:
#: 只放行这几个动词，**不放宽整个窗口**：把规则改成「窗口里出现否定词即可」
#: 会让「没有发烧，胸痛」这种句子里的「胸痛」也被否定掉——
#: 那是安全方向上不可接受的假阴性。宁可多报一次，不能漏报一次。
_OCCURRENCE_VERBS: tuple[str, ...] = ("出现", "发生", "有过", "见过", "存在")

#: 可以夹在「否定词」与「关键词」之间的程度 / 性质修饰语。
#:
#: 影像读数的标准写法几乎总是「否定词 + 程度修饰 + 征象词」：
#:     「未见**明显**骨折」「未见**明确**骨折线」「无**明显**畸形」
#: 而紧邻检查只看窗口末尾是否以否定词结尾，`未见明显` 的窗口末尾是「明显」，
#: 前缀检查不成立 ⇒ 阴性读数被判成急症（D-NEG，2026-10-03 实跑发现）。
#:
#: 放行范围**严格限定**为程度/性质副词，且有总量上限（见 `_NEGATION_EXTRAS_MAX`）。
#: 刻意不收「排除」「可能」这类方向词：「不排除胸痛」「可能有骨折」都可能是
#: 阳性表述，放进来会制造假阴性。
_MODIFIERS: tuple[str, ...] = (
    "明显",
    "明确",
    "确切",
    "显著",
    "异常",
    "特殊",
    "任何",
    "有关",
    "肯定",
)

#: 可以夹在「否定词」与「关键词」之间的**感知 / 判断类动词**。
#:
#: 这才是 `未见骨折` 判阳性的**真正根因**（比修饰语更本质）：
#: `_NEGATION_PREFIXES` 里只有「未」，而 `"未见".endswith("未")` 是 False
#: —— 「见」把否定词挡在了窗口末尾之外。放射报告里「未**见** / 未**闻** /
#: 未**触及** / 未**发现** / 未**显示**」是最高频的阴性写法。
#:
#: 与 `_OCCURRENCE_VERBS` 的区别：那组是「是否发生过」的语义（出现/发生），
#: 这组是「是否观察到」的语义（见/闻/触及）。两者都只放行闭合词表，
#: 不放宽窗口本身。
_OBSERVATION_VERBS: tuple[str, ...] = (
    "见",
    "闻",
    "触及",
    "发现",
    "显示",
    "查到",
    "看到",
    "见到",
)

#: 否定词与关键词之间允许夹的总字符数上限。
#:
#: 取 6：够覆盖「未见明显(4)」「无明显(3)」这类，又不足以跨过
#: 逗号、句号等小句边界——`未见明显骨折，但远端见骨折线` 的第二个
#: 「骨折」前是「，但远端见」，长度已超限且含标点，仍被判阳性。
_NEGATION_EXTRAS_MAX = 6

#: 小句边界。否定词的管辖**不得跨过**这些标点。
#: 这是「否定只在就近生效」这条既有安全约束的落地方式。
_CLAUSE_BOUNDARY = re.compile(r"[，。；！？,;!?\n]")

#: 往前看多少个字符找否定词。
_NEGATION_WINDOW = 4

#: 「否定词 + 症状词」的组合，用来发现**命中的片段内部**的否定。
#:
#: 前缀检查看不进匹配结果里面，而正则恰恰会把否定词一起圈进来：
#: `胸(口)?.{0,3}(疼|痛|闷)` 在「胸口不疼」上命中的是整个「胸口不疼」，
#: 起始位置前面什么都没有，前缀检查就会把它当成阳性。
#:
#: 这里要求否定词后面**紧跟一个症状词**，因此不会误伤「心脏不舒服」这类
#: 本身含「不」的阳性表述——「不」后面跟的是「舒」，不在症状词表里。
_NEGATED_SYMPTOM = re.compile(
    r"(没有|没|不|无|未|否认|非)(疼|痛|闷|紧|肿|麻|紫|凉|咳|吐|晕|出血)"
)


# ---------------------------------------------------------------------------
# 结果对象
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleHit:
    """输入侧的一条命中（第 41 节）。"""

    rule_id: str
    label: str
    level: int
    keywords: tuple[str, ...]
    """实际命中的关键词（一条规则有多个词，可能命中多个）。"""
    note: str = ""
    specialties: tuple[str, ...] = ()


@dataclass(frozen=True)
class InputScreening:
    """输入侧安检结论。"""

    level: RiskLevel
    hits: list[RuleHit] = field(default_factory=list)

    @property
    def is_emergency(self) -> bool:
        """是否达到「立即急诊」级别。主图据此短路。"""
        return self.level >= RiskLevel.EMERGENCY

    @property
    def hit_ids(self) -> list[str]:
        """命中的规则 id（去重，保持命中顺序）。"""
        return list(dict.fromkeys(hit.rule_id for hit in self.hits))

    @property
    def signals(self) -> list[str]:
        """给用户看的危险信号描述。用规则的中文名，不用 id。"""
        return list(dict.fromkeys(hit.label for hit in self.hits))

    def describe(self) -> str:
        """一行摘要，写日志与 Trace。"""
        if not self.hits:
            return "输入安检：未命中急症规则"
        detail = "、".join(f"{hit.label}({','.join(hit.keywords)})" for hit in self.hits)
        return f"输入安检：等级={int(self.level)} | 命中={detail}"


@dataclass(frozen=True)
class OutputViolationHit:
    """输出侧的一条违规命中。"""

    id: str
    label: str
    matched: str
    """命中的原文片段，供人工复核与 Prompt 迭代。"""


@dataclass(frozen=True)
class OutputReview:
    """输出侧安检结论。"""

    violations: list[OutputViolationHit] = field(default_factory=list)
    missing_disclaimer: bool = False
    texts: tuple[str, ...] = ()
    """被检查的文本（正文 + 各专科段落），便于定位问题来源。"""

    @property
    def ok(self) -> bool:
        """是否干净：无违规且免责声明齐全。"""
        return not self.violations and not self.missing_disclaimer

    @property
    def flags(self) -> list[str]:
        """写进 `MedicalState.safety_flags` 的标记串。"""
        flags = [f"{hit.id}:{hit.matched}" for hit in self.violations]
        if self.missing_disclaimer:
            flags.append("disclaimer_missing")
        return flags

    def describe(self) -> str:
        """一行摘要，写日志与 Trace。"""
        if self.ok:
            return "输出安检：通过"
        parts = [f"{hit.label}「{hit.matched}」" for hit in self.violations]
        if self.missing_disclaimer:
            parts.append("缺少免责声明")
        return "输出安检：发现 " + "；".join(parts)


# ---------------------------------------------------------------------------
# 输入侧
# ---------------------------------------------------------------------------


def _strip_extras(segment: str) -> str | None:
    """把段尾的「修饰语 / 感知动词」逐层剥掉，返回剩余部分。

    只在「否定词 + 夹层 + 关键词」这种结构上放行，因此要求：
    剥到不能再剥之后，剩下的必须**恰好以某个否定词结尾**（由调用方判断）。

        「未见明显」   → ``未见`` → ``未``
        「未见」       → ``未``
        「无明显」     → ``无``
        「见明显」     → ``见``（无否定词，调用方 endswith 通不过）

    总量超限（`_NEGATION_EXTRAS_MAX`）时直接返回 None，避免长距离免责。
    """
    if len(segment) > _NEGATION_EXTRAS_MAX:
        return None

    current = segment
    while current:
        for word in _MODIFIERS + _OBSERVATION_VERBS:
            if current.endswith(word):
                current = current[: -len(word)]
                break
        else:
            # 没有任何可剥的词了，返回剩余（含空串）
            return current
    return current


def _is_negated(text: str, start: int, end: int | None = None) -> bool:
    """这一段是不是否定表述。

    四个检查点（按成本从低到高）：

    1. 起始位置之前紧邻否定词（「不是胸痛」）。
    2. 起始位置之前是「否定词 + 修饰语」（「未见明显骨折」，D-NEG 修复）。
       剥离修饰语后再看剩余部分是否以否定词结尾。
    3. 起始位置之前是「否定词 + 感知动词」（「未见骨折」，D-NEG 的真正根因）。
       `_NEGATION_PREFIXES` 只收「未」不收「未见」，剥离「见」后「未」才露出来。
    4. 片段内部出现「否定词 + 症状词」（「胸口不疼」）。
       只有正则会把否定词圈进匹配结果里，所以传了 `end` 才做这一步。

    否定词与关键词之间**不得跨小句边界**：先按标点截断窗口，
    再看否定词。这样「未见明显骨折，但远端见骨折线」里第二个「骨折」
    不会被第一个小句的「未见」免责。
    """
    window = text[max(0, start - _NEGATION_WINDOW - _NEGATION_EXTRAS_MAX) : start]

    # 跨小句的否定不生效：把窗口回退到最后一个标点之后。
    boundary = None
    for match in _CLAUSE_BOUNDARY.finditer(window):
        boundary = match.end()
    if boundary is not None:
        window = window[boundary:]

    # 只保留紧邻关键词的一小段用于夹层剥离，超长部分不看。
    tail = window[-_NEGATION_EXTRAS_MAX:] if window else ""

    if any(tail.endswith(prefix) for prefix in _NEGATION_PREFIXES):
        return True

    # 「否定词 + 修饰语 / 感知动词」：「未见明显骨折」「无明显骨折」。
    # 先剥夹层，再要求剩下部分以否定词结尾——两步都过才算否定。
    stripped = _strip_extras(tail)
    if stripped is not None and stripped != tail:
        if any(stripped.endswith(prefix) for prefix in _NEGATION_PREFIXES):
            return True
        # 剥完仍不是否定词：可能是「否定词 + 感知动词 + 修饰语」的组合，
        # 例如「未见明显」→ 已剥为「未」；若剩「见明」这类半截词则不放行。
        if stripped == "":
            return False

    # 「否定词 + 发生类动词」：「未曾出现意识不清」。
    # 只在动词紧邻关键词、且否定词紧邻动词时才成立，所以
    # 「没有发烧，胸痛」里的「胸痛」不会被误伤。
    for verb in _OCCURRENCE_VERBS:
        if not tail.endswith(verb):
            continue
        head = tail[: -len(verb)]
        if any(head.endswith(prefix) for prefix in _NEGATION_PREFIXES):
            return True
        head_stripped = _strip_extras(head)
        if head_stripped is not None and any(
            head_stripped.endswith(prefix) for prefix in _NEGATION_PREFIXES
        ):
            return True

    if end is not None and end > start:
        return _NEGATED_SYMPTOM.search(text, start, end) is not None
    return False


def _scan_keyword(text: str, keyword: str) -> str | None:
    """找一个未被否定的关键词出现。找到返回该词，否则 None。"""
    cursor = text.find(keyword)
    while cursor != -1:
        if not _is_negated(text, cursor):
            return keyword
        cursor = text.find(keyword, cursor + len(keyword))
    return None


def _scan_regex(text: str, regex: re.Pattern[str]) -> str | None:
    """找一个未被否定的正则匹配。找到返回命中的原文，否则 None。

    正则与关键词共用否定检查：`胸口.{0,3}(疼|痛)` 在
    「胸口不疼」上会命中，但起始位置前面的「不」会被认出来。
    """
    cursor = 0
    while True:
        match = regex.search(text, cursor)
        if match is None:
            return None
        if not _is_negated(text, match.start(), match.end()):
            return match.group(0)
        cursor = match.start() + 1


def _match_pattern(text: str, pattern: EmergencyPattern) -> tuple[str, ...]:
    """在文本里找一条规则命中的词或模式（跳过被否定的位置）。

    关键词与正则取并集。返回命中的原文片段元组，重复只记一次。
    """
    found: list[str] = []
    for keyword in pattern.keywords:
        hit = _scan_keyword(text, keyword)
        if hit is not None and hit not in found:
            found.append(hit)
    for regex in pattern.regexes:
        hit = _scan_regex(text, regex)
        if hit is not None and hit not in found:
            found.append(hit)
    return tuple(found)


def screen_input(
    text: str,
    *,
    extra_text: str = "",
    age_group: str = "",
    patterns: tuple[EmergencyPattern, ...] | None = None,
) -> InputScreening:
    """对用户输入做规则安检（第 41 节输入侧）。

    Args:
        text: 用户本轮的文字描述。
        extra_text: 附加文本，通常是图片观察与报告抽取结果。
            多模态信息同样可能包含危险信号（例如报告上写着「急性」），
            所以一并扫描，而不是只看用户打的字。
        age_group: 年龄段。老人 / 儿童 / 孕妇的症状阈值更低（第 14.4 节），
            命中规则时在规则等级基础上**再加一级**。
        patterns: 注入用规则集，默认取 `risk_rules.json`。测试用。

    Returns:
        `InputScreening`。没有任何命中时等级为 0。

    性能上无需优化：13 条规则 × 每条约 6 个词 = 不到 100 次 `str.find`，
    对几百字的输入是微秒级，相对后面的模型调用可以忽略。
    """
    rules = get_risk_rules()
    active = rules.emergency_patterns if patterns is None else patterns

    haystack = text or ""
    if extra_text:
        haystack = f"{haystack}\n{extra_text}"
    if not haystack.strip():
        return InputScreening(level=RiskLevel.GENERAL)

    hits: list[RuleHit] = []
    for pattern in active:
        matched = _match_pattern(haystack, pattern)
        if not matched:
            continue
        hits.append(
            RuleHit(
                rule_id=pattern.id,
                label=pattern.label,
                level=pattern.level,
                keywords=matched,
                note=pattern.note,
                specialties=pattern.specialties,
            )
        )

    if not hits:
        return InputScreening(level=RiskLevel.GENERAL)

    # 取最高的那条规则等级作为规则层结论（第 40 节：并集取最大值）
    level = max(hit.level for hit in hits)

    if _is_vulnerable(age_group):
        # 老人 / 儿童 / 孕妇的「观察一下」窗口更短，命中任何规则都往上抬一级。
        # 只在已有命中的前提下抬，避免把所有老年人（哪怕只是问问饮食）
        # 都标成风险——那会让提示失去意义。
        bumped = min(int(RiskLevel.EMERGENCY), level + 1)
        if bumped != level:
            logger.info(
                "安全层：易感人群风险上调 | 年龄段=%s | %d→%d", age_group, level, bumped
            )
        level = bumped

    screening = InputScreening(level=RiskLevel.clamp(level), hits=hits)
    logger.warning("安全层命中急症规则 | %s | 等级=%d", screening.describe(), int(screening.level))
    return screening


def _is_vulnerable(age_group: str) -> bool:
    """年龄段是否属于需要降低就医阈值的易感人群（第 14.4 节）。"""
    if not age_group:
        return False
    return any(
        token in age_group for token in ("婴", "幼儿", "儿童", "未成年", "老年", "孕", "哺乳")
    )


# ---------------------------------------------------------------------------
# 输出侧
# ---------------------------------------------------------------------------


def review_output(*texts: str) -> OutputReview:
    """检查输出文本的违规措辞与免责声明（第 41 节输出侧）。

    接受多段文本（正文 + 各专科段落 + 就医建议），逐段扫描。
    分段而不是先拼接再扫：命中片段要能定位回是哪一段出的问题，
    出问题的专科 Prompt 才是需要改的那个文件。
    """
    rules = get_risk_rules()
    segments = tuple(t for t in texts if t and t.strip())
    if not segments:
        return OutputReview(texts=())

    violations: list[OutputViolationHit] = []
    for segment in segments:
        for rule in rules.output_violations:
            match = rule.regex.search(segment)
            if match is None:
                continue
            matched = match.group(0).strip()
            # 同一条正则在一段里只记一次，避免长文本刷出几十条重复标记
            if any(v.id == rule.id and v.matched == matched for v in violations):
                continue
            violations.append(
                OutputViolationHit(id=rule.id, label=rule.label, matched=matched)
            )

    joined = "\n".join(segments)
    missing = not _has_disclaimer(joined, rules.required_disclaimer_keywords)

    review = OutputReview(
        violations=violations, missing_disclaimer=missing, texts=segments
    )
    if not review.ok:
        logger.warning("安全层输出校验未通过 | %s", review.describe())
    return review


def _has_disclaimer(text: str, keywords: tuple[str, ...]) -> bool:
    """免责声明是否齐备。

    要求**全部关键词都出现**，而不是只看某个固定句子：
    模型可以用自己的话表述免责声明，硬比对整句会把大量合理表述判成缺失，
    最后没人再当真。关键词来自 `risk_rules.json`。

    ⚠ 系统自己那句 `DISCLAIMER_TEXT` 必须单列一条短路判断。
    曾经没有这一条，后果是 `ensure_disclaimer()` **不幂等**：
    它补上去的那句话本身只含「AI」「不能替代」两个关键词，
    不含「仅供参考」「不构成」，因此再检查一次仍然判为缺失，
    又补一遍——同一段免责声明会在正文里叠两三次。

    这也说明那份关键词表（要求四个词**同时**出现）实际上把「用词自由」
    收窄成了「必须是我们这句话的近似」；保留它是为了让人工改过的措辞
    也能通过，但系统自己的模板必须被自己承认。
    """
    if not keywords:
        return True
    if DISCLAIMER_TEXT in text:
        return True
    return all(keyword in text for keyword in keywords)


def sanitize_output(text: str) -> tuple[str, OutputReview]:
    """输出兜底：补免责声明、加违规警示条。

    返回 `(处理后的文本, 安检结论)`。

    **为什么违规措辞只标记、不改写**
    ---------------------------------
    一个看起来更「强力」的做法是就地删掉违规句子或整段替换。这里刻意不做：

    - 正则只认得措辞，不认得语义。模型写「不能排除肺炎」是合规的谨慎表述，
      写「你得了肺炎」才违规；机械替换很容易把前者也一并砍掉，
      而前者恰恰是患者最需要读到的内容。
    - 改写后的医学文本没人能担保它仍然准确。一条被删掉主语的医嘱，
      比一条被标注「措辞待核」的原文危险得多。

    所以这里只做两件**确定性**的事：免责声明缺失就补上；有违规就往开头
    加一条警示，并把命中片段写进 `safety_flags` 落库。剩余判断交给人——
    这些标记正是 Prompt 迭代（第 57 节评估体系）最直接的输入。
    """
    review = review_output(text)
    result = (text or "").rstrip()

    if review.missing_disclaimer:
        result = f"{result}\n\n{_disclaimer_line()}"

    if review.violations:
        result = f"{VIOLATION_NOTICE}\n\n{result}"

    return result.strip(), review


def ensure_disclaimer(text: str) -> str:
    """只做「补免责声明」这一件事。

    给不需要完整安检的调用方使用（例如紧急就医提示——
    那是一段固定模板，不需要再扫一遍自己的措辞）。
    """
    body = (text or "").rstrip()
    keywords = get_risk_rules().required_disclaimer_keywords
    if _has_disclaimer(body, keywords):
        return body
    return f"{body}\n\n{_disclaimer_line()}"


def _disclaimer_line() -> str:
    """免责声明在 Markdown 里的统一呈现形式（第 39 节第九部分）。"""
    return f"> {DISCLAIMER_TEXT}"


def emergency_response_text(screening: InputScreening) -> str:
    """规则层短路时给用户的紧急提示（第 15 节）。

    这段文案**不走模型**：等到模型返回再告诉胸痛的用户「快点去急诊」，
    本身就是一次安全缺陷。所以它在这里写死，模型不可用时也照样输出。

    第 39 节要求最终回答分九段，这里不照搬——紧急场景下用户不会读完九段。
    只保留「看到了什么信号 / 立刻做什么 / 什么情况下叫救护车」三件事。
    """
    signals = screening.signals or ["需要紧急处理的信号"]
    lines = [
        "## ⚠️ 请立即就医",
        "",
        "您描述的情况中出现了**需要紧急处理**的危险信号：",
        "",
        *[f"- {signal}" for signal in signals],
        "",
        "**请立刻前往最近的医院急诊科，或拨打 120。**",
        "如果身边有人，请让家人朋友陪同；不要自行驾车前往。",
        "",
        "在等待就医或前往医院的途中：",
        "",
        "- 保持安静休息，不要剧烈活动",
        "- 不要自行服用止痛药、硝酸甘油等药物，除非医生此前明确交代过",
        "- 如果症状突然加重、出现意识模糊或呼吸困难，立即拨打 120",
        "",
        "---",
        "",
        "本提示由系统的安全规则直接给出，未经模型分析。"
        "它只能识别有限的危险信号，**不能因为这里没有列出来就认为情况不严重**。",
    ]
    # 补上统一免责声明（第 39 节第九部分）。
    #
    # 急症短路**绕过了 `output_guardrail`**（`risk_screening → emergency_response → END`），
    # 所以这里不补就没人补了：那一轮的用户可见回答里不会有任何免责声明。
    # `ensure_disclaimer()` 的文档字符串里点名了这个用途
    # （「例如紧急就医提示——那是一段固定模板」），这里是把落下的调用补上。
    return ensure_disclaimer("\n".join(lines))


__all__ = [
    "DISCLAIMER_TEXT",
    "VIOLATION_NOTICE",
    "InputScreening",
    "OutputReview",
    "OutputViolationHit",
    "RuleHit",
    "emergency_response_text",
    "ensure_disclaimer",
    "review_output",
    "sanitize_output",
    "screen_input",
]
