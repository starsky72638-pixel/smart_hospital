"""九段式最终回答的渲染（对应完善程序文档第 39 节）。

职责边界：把结构化结果**渲染成 Markdown**，不做任何判断、不调模型。

第 39 节规定了最终回答的九个部分。这个模块的关键设计是
**哪些段来自模型、哪些段不来自模型**：

| 段 | 来源 | 理由 |
|---|---|---|
| 一 症状总结 | 模型（finalize） | 需要把用户口语转成医学表达 |
| 二 初步分析方向 | 模型（finalize） | 需要综合判断 |
| 三 相关专科分析 | **融合结果原样搬运** | 见下 |
| 四 需要关注的问题 | 模型（finalize） | |
| 五 建议补充的信息 | 模型（finalize） | |
| 六 建议检查 | 模型（finalize） | |
| 七 就医建议 | 模型（finalize） | |
| 八 风险提示 | 模型（finalize） | |
| 九 免责声明 | **安全层附加** | 见下 |

第三节为什么不经过模型
----------------------
各专科的结论已经是一次模型输出了。再让主 Agent「总结一遍」，就是第二次生成——
多一次失真机会，而这一段恰恰是患者最需要逐字准确的部分。
更糟的是，第二次生成完全可能把某个专科说的「建议排除」写成「可以排除」。
所以这里逐字搬运，只做排版。

第九节为什么由安全层附加
------------------------
第 41 节要求免责声明是系统级的统一口径，不能由每次生成决定措辞。
`safety/guardrail.py` 在输出安检时检查并补齐，本模块只在渲染时留好位置。

渲染顺序与「专科意见缺失」的呈现
--------------------------------
调用失败的专科**必须单独列出**（第 64 节：不得编造，也不得隐瞒）。
把它藏在第三节里会让用户以为系统没调过这个科；单列一节，
用户才知道「有一块意见这次没拿到」。
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from app.schemas.agent_io import FinalAnswer, FusionResult
from app.schemas.common import RiskLevel

#: 第三节里每个专科最多列几条方向与检查，避免一节长到没人读。
MAX_ITEMS_PER_SECTION = 5

#: 中文小节编号。模型会把「一、」这类编号连同标题一起抄进正文。
_SECTION_NUMERALS = "一二三四五六七八九十"

#: 正文/标题开头的「编号 + 分隔符」前缀，如「一、」「二，」「三.」。
_NUMBER_PREFIX = re.compile(rf"^\s*[{_SECTION_NUMERALS}]+\s*[、,，.．]\s*")

#: 列表项由 `- ` 渲染，模型自己写的列表符号必须去掉。
_LIST_MARKER = re.compile(r"^\s*[-*•·]\s*")

#: 一条列表项里用「；二、」串起来的多个编号要点。
_NUMBERED_SPLIT = re.compile(rf"[；;]\s*(?=[{_SECTION_NUMERALS}]+\s*[、,，.．])")

# ---------------------------------------------------------------------------
# E2：列表畸形残片清洗（2026-10-02）
# ---------------------------------------------------------------------------
#: 列表项两端的结构化标点残片（单字符集，供 strip 用）。
_LIST_JUNK_EDGES = "[]{}【】「」\"'`，,、;；:：<>《》"

#: 两端的**成组**语法碎片：方括号/花括号 + 可选分隔符（`],`、`},`、`]`）。
#: 单字符 strip 处理不了 `],` —— `]` 与 `,` 是两个不同字符，会互相卡住。
_LIST_JUNK_RUN = re.compile(r"[\[\]{}]\s*[,，;；:：]?")


# ---------------------------------------------------------------------------
# E4：用户话题标签残留（2026-10-03）
# ---------------------------------------------------------------------------
#: 成对出现的话题标签，如 `#大腿内侧皮肤发红瘙痒#`。
#:
#: 动机（实测 12016 同族病例）：用户在输入里带了 `#…#` 话题标签，
#: finalize 把**用户原话整段**搬进正文，于是「一、症状总结」与「七、就医建议」
#: 里都印着 `#大腿内侧皮肤发红瘙痒#持续一两个月了`。标签是客户端的检索语法，
#: 不是句子的一部分，留在正文里既像乱码又不像人话。
#:
#: ⚠ **上限放宽到 60 字并允许内侧首尾有空白**（2026-10-03，端到端复测新发现）：
#:   首版是 `[^\s#](?:[^\n#]{0,28}[^\s#])?`，两条限制都太紧，真实链路里漏了两例 ——
#:     · `#请问你目前的这个症状是什么时候开始发生的呢，最近有没有什么诱因或者
#:        接触物的情况导致这方面的变化。#`（内侧 46 字 > 28，整对没被剥掉）
#:     · `# 局 部 搔 抓 的 症状表现情况发生多长时间？ #`（`#` 后紧跟**空格**，
#:        首字符断言 `[^\s#]` 直接失配）
#:   两例都留在第三节 / 第七节正文里，用户看到一串裸露的 `#`。
#:
#: 安全边界：仍然只匹配**成对**的 `#…#`，且内侧必须含至少一个非空白非 `#` 字符。
#: `### 一、症状总结` 这类 Markdown 标题（`#` 相连）与正文里的孤立 `#` 都不命中
#: （见 docstring 里的 doctest）。
_TOPIC_TAG = re.compile(r"#\s*([^\s#](?:[^\n#]{0,80}[^\s#])?)\s*#")

#: 判「内侧像不像话题标签」用的中文正则。
_CJK = re.compile(r"[\u4e00-\u9fff]")

#: 内侧**全部**是汉字时用的正则（`#痒#` 这类超短标签也剥）。
_ALL_CJK = re.compile(r"[\u4e00-\u9fff]+")

#: 内侧**去掉空白后**至少要有这么多字，才算话题标签。
#: 4 是实测定的：`血压 #1 和 #2 都偏高` 的内侧是 `1和2`（3 字）⇒ 不剥；
#: 而 `#大腿内侧#`（4 字）这类真正的话题标签照样剥。
_TOPIC_TAG_MIN_CHARS = 4


def _strip_topic_tags(text: str) -> str:
    """剥掉话题标签的 `#`，**保留标签内的文字**（去噪不去义）。

    ⚠ **两步走，不能只靠正则**（2026-10-03，端到端复测新发现）：
      首版正则是 `#([^\\s#](?:[^\\n#]{0,28}[^\\s#])?)#` —— 上限 28 字 + `#` 后
      必须紧跟非空白，两条都太紧，真实链路漏了两例：
        · `#请问你目前的这个症状是什么时候开始发生的呢，最近有没有什么诱因或者
           接触物的情况导致这方面的变化。#`（内侧 46 字 > 28）
        · `# 局 部 搔 抓 的 症状表现情况发生多长时间？ #`（`#` 后紧跟空格）
      而**单纯放宽正则**又会把 `血压 #1 和 #2 都偏高` 里的 `#1 和 #2`
      当标签吃掉（实测打穿了这条既有安全用例）。
      ⇒ 正则只负责**宽松圈定候选**，是否真剥由一个显式判据决定（**两支任一成立即剥**）：
        ① 内侧去掉空白后**全是汉字**（任意长度）—— `#痒#` 也算标签；
        ② 内侧去掉空白后 ≥ `_TOPIC_TAG_MIN_CHARS` 字**且含中文** —— `#大腿内侧#` 这类。
      `血压 #1 和 #2 都偏高` 的内侧 `1和2` 两支都不满足（含数字 ⇒ 非纯汉字，3 字 < 4）
      ⇒ 原样返回。这样「够长 + 有中文」或「纯汉字」的才剥，数字引用一律不动。

    Examples:
        >>> _strip_topic_tags("#大腿内侧皮肤发红瘙痒#持续一两个月了")
        '大腿内侧皮肤发红瘙痒持续一两个月了'
        >>> _strip_topic_tags("#痒#")   # 纯汉字短标签：剥
        '痒'
        >>> _strip_topic_tags("### 一、症状总结")   # Markdown 标题不受影响
        '### 一、症状总结'
        >>> _strip_topic_tags("血压 #1 和 #2 都偏高")   # 内侧含数字且短 ⇒ 原样返回
        '血压 #1 和 #2 都偏高'
        >>> _strip_topic_tags("# 局 部 搔 抓 的 症状表现情况发生多长时间？ #")   # 内侧可带空格
        '局 部 搔 抓 的 症状表现情况发生多长时间？'
    """

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        core = inner.replace(" ", "").replace("\u3000", "").replace("\n", "")
        if not core:
            return match.group(0)
        if _ALL_CJK.fullmatch(core):          # ① 纯汉字（任意长度）
            return inner
        if len(core) >= _TOPIC_TAG_MIN_CHARS and _CJK.search(core):   # ② 够长 + 含中文
            return inner
        return match.group(0)

    return _TOPIC_TAG.sub(_replace, str(text or ""))


def _strip_list_junk(text: str) -> str:
    """剥掉列表项两端的**结构化标点残片**（E2）。

    动机（真实病灶）：7B 偶尔把 JSON 数组的**语法标点**吐进字符串值，
    渲染出来是 `- 皮肤瘙痒],`、`- 红肿 ]`、`- 、疼痛 ,` 这类乱码。

    安全边界（三条，缺一不可）：
    1. **只动两端**，绝不触碰中间的字符 —— `"红肿、疼痛"` 里的顿号必须留下；
    2. 只剥「JSON 语法里不可能是内容」的符号（`_LIST_JUNK_EDGES` / `_LIST_JUNK_RUN`）；
    3. 剥到稳定为止；**剥空就返回空串**，由 `_clean_list_values` 丢弃整条。

    Args:
        text: 原始列表项文本。

    Returns:
        剥净两端残片后的文本（可能为空串）。

    Examples:
        >>> _strip_list_junk("皮肤瘙痒],")
        '皮肤瘙痒'
        >>> _strip_list_junk("[]")
        ''
        >>> _strip_list_junk("红肿、疼痛")   # 中间顿号必须保留
        '红肿、疼痛'
    """
    value = str(text or "").strip()
    if not value:
        return ""
    # 反复剥到稳定：`],` 要先把 `,` 剥掉，`]` 才露出来（一轮 strip 会被卡住）
    for _ in range(8):  # 上限防病态串；正常 1~3 轮即净
        before = value
        value = value.strip(_LIST_JUNK_EDGES).strip()
        value = _LIST_JUNK_RUN.sub("", value, count=1).strip()          # 左端成组
        reversed_value = value[::-1]                                    # 右端成组
        if _LIST_JUNK_RUN.match(reversed_value):
            value = _LIST_JUNK_RUN.sub("", reversed_value, count=1)[::-1].strip()
        if value == before:
            break
    return value


# ---------------------------------------------------------------------------
# E5：正文收口（2026-10-03）
# ---------------------------------------------------------------------------
#: 句末标点后紧跟分隔符：模型会把两句话写成 `…请立即就医！；目前信息…`。
#:
#: 动机（实测 12016 同族病例，`_probe_section_dedupe_v2.out.txt` 第八节）：
#: finalize 把 `risk_notice` 写成
#: `如果出现严重化脓、破溃渗出，请立即就医！；目前信息还不足以判断具体病因…`
#: —— `！` 本身已是句末标点，后面再跟 `；` 是病句。
#:
#: ⚠⚠ **更正（2026-10-03 当晚，端到端复测后推翻）**：首版此处写「这不是清洗层
#:   拼出来的、是模型直接写的」，**结论是错的**。那个"已复算确认"只喂了**单句**
#:   输入，而真实值是**多小句**（见下），走了拼接分支：
#:
#:   真实值（第八节，`_probe_e5_single.out.txt`）：
#:     `如果出现严重化脓、破溃渗出，请立即就医！；\n\n目前信息还不足以判断具体病因，建议到医院就诊评估。`
#:   按 `\n+` 切成两句 → 第一句以 `；` 结尾、"看似"没有句末标点（`_risk_notice_sentences`
#:   当时只认 `。`）⇒ 拼接时补 `；` ⇒ **`！；` 由清洗层自己拼出**。
#:   ⇒ 治因在 `_risk_notice_sentences`（让 `！？` 与 `。` 同权，见那里的 `_END_PUNCT`），
#:     收口在本函数（出口再过一次 `_tidy_punctuation`）。**两道都要**：
#:     一个是"别拼出病句"，一个是"拼出来也必须被归一"。
#:   ★ 方法论教训：**复算要用真实值，不能用自己构造的简化值** —— 单句输入恰好
#:     绕过了出问题的那条分支，于是"复算通过"给了错误的安全感。
_PUNCT_AFTER_END = re.compile(r"([。！？!?])[；;，,、]+")

#: 句末标点集合（`。！？` 及半角）。`_risk_notice_sentences` 用它判定
#: 小句是否自带句末标点 —— 漏掉 `！？` 会让拼接逻辑误判并补出 `！；`。
_END_PUNCT = "。！？!?"

#: **同一个**句末标点连写，如 `！！`、`。。`。
#: 只合并完全相同的标点：`？！` 是中文里的强调连用（「怎么会？！」），
#: 合并它会改掉语气，故不处理。
_REPEATED_END_PUNCT = re.compile(r"([。！？!?])\1+")

#: 行首缩进 + 列表符号：文本字段里的「假嵌套」。
#:
#: 动机（同上，第二节）：模型给的是三个**并列**方向，第三个却多带了三个空格
#: （`   - 过敏导致的湿疹或丘疱疮等。`）。Markdown 会把它渲染成上一项的
#: **子项**，读起来像「这个病从属于上一个病」——语义被排版悄悄改掉了。
#: 安全边界：只去掉行首的排版缩进，**不动任何字符内容**；段首非列表行
#: （`血压 90-140`）与行内 `-` 都不命中。
_LEADING_INDENT_BULLET = re.compile(r"^[ \t]+(?=[-*+•·][ \t])", re.MULTILINE)


def _tidy_punctuation(text: str) -> str:
    """句末标点后不带分隔符、同一标点不连写（E5）。

    Examples:
        >>> _tidy_punctuation("请立即就医！；目前信息不足。")
        '请立即就医！目前信息不足。'
        >>> _tidy_punctuation("请立即就医！！")
        '请立即就医！'
        >>> _tidy_punctuation("红肿、疼痛")   # 句中顿号不动
        '红肿、疼痛'
        >>> _tidy_punctuation("怎么会？！")   # 不同标点连用是语气，不动
        '怎么会？！'
    """
    value = _PUNCT_AFTER_END.sub(r"\1", str(text or ""))
    return _REPEATED_END_PUNCT.sub(r"\1", value)


def _flatten_list_indent(text: str) -> str:
    """去掉文本字段里列表项的排版缩进（E5）。

    Examples:
        >>> _flatten_list_indent("- 甲\\n   - 乙")
        '- 甲\\n- 乙'
        >>> _flatten_list_indent("血压 90-140")   # 行内 `-` 不动
        '血压 90-140'
    """
    return _LEADING_INDENT_BULLET.sub("", str(text or ""))


def _tidy_text(text: str) -> str:
    """正文收口的统一入口（E5/E6）：去契约外标题结构 + 标点归一 + 去假缩进。

    文本字段与列表项都走这一条路径，避免「列表干净、文本字段还挂着 `！；`」
    这种分叉（与 E2/E3 的处置口径一致：一个字段只有一条清洗路径）。

    E6（2026-10-03）：把契约外 Markdown 结构（`#` 标题、整行为节标题回声）
    的剥离也收进这条出口 —— 第三节的专科块（`_specialty_block` → `_tidy_text`）
    与各列表项（`_clean_list_values` → `_tidy_text`）都要覆盖到，否则又会
    出现「有的路径干净、有的路径还印着 `####`」这种分叉。
    """
    return _flatten_list_indent(_tidy_punctuation(_strip_structural_headings(text)))


def _tidy_items(values: Any) -> list[str]:
    """`_trim`（去空值/占位语）之后再走一遍 E5 收口，并丢掉收口后变空的项。

    第三节「相关专科分析」是**原样搬运**专科话术，之前完全绕过了清洗链——
    与第五节漏掉 `fused` 兜底是同一类"某条路径没接上"的不一致。
    """
    return [text for text in (_tidy_text(value) for value in _trim(values)) if text]


#: 字段名 → 该字段对应的中文节标题。渲染与清洗共用同一份字面量，
#: 避免「清洗时用的标题」和「渲染时印的标题」悄悄分叉。
_SECTION_TITLES: dict[str, str] = {
    "symptom_summary": "一、症状总结",
    "analysis_direction": "二、初步分析方向",
    "concerns": "四、可能需要进一步关注的问题",
    "missing_info": "五、建议补充的信息",
    "suggested_exams": "六、建议检查",
    "care_advice": "七、就医建议",
    "risk_notice": "八、风险提示",
}

#: 每个字段**可能被模型写成正文**的标题异写。
#:
#: 实测（2026-09-30 端到端）：`missing_info` 的值被模型写成「需要补充的信息」
#: （本节标题是「建议补充的信息」），`suggested_exams` 写成「检查方向：…」。
#: 只按逐字相同的标题去剥是不够的 —— 模型会换同义词。
_SECTION_TITLE_ALIASES: dict[str, tuple[str, ...]] = {
    "一、症状总结": ("症状总结", "症状摘要"),
    "二、初步分析方向": ("初步分析方向", "分析方向", "初步方向"),
    "四、可能需要进一步关注的问题": (
        "可能需要进一步关注的问题",
        "需要进一步关注的问题",
        "需要关注的问题",
        "关注的问题",
    ),
    "五、建议补充的信息": ("建议补充的信息", "需要补充的信息", "补充信息"),
    "六、建议检查": ("建议检查", "建议检查方向", "检查方向", "建议做的检查"),
    "七、就医建议": ("就医建议", "就诊建议"),
    "八、风险提示": ("风险提示", "风险警示"),
}

#: 已知会被 7B 当内容输出的占位/示例文字（含**片段**匹配）。
#:
#: 「各专科去重后的合集」来自 `prompts/main_agent/fusion.md` 的输出示例，
#: 实测（2026-09-30 端到端）会连同「检查方向：」一起漏进最终回答的第六节。
#: 融合侧 `agents.main_agent.agent._filter_suggested_exams` 会拦一次，
#: 但最终回答的 `suggested_exams` 是**模型第二次生成**的，得在这里再拦一次。
#:
#: 描述任务本身的短语（2026-10-02 端到端实测，样本 9091）：
#: 「四、可能需要进一步关注的问题」栏里出现了 `一到两句概括用户主诉`——
#: 这不是医学内容，是**提示词写给模型的填表说明**。只要它落在 `concerns` 里，
#: 就一定是模型把"该写什么"当成了"写什么"。不收进来的话用户会读到一句
#: 与他的病毫无关系的任务描述。同类说明文字全部按片段拦。
_PLACEHOLDER_LEAKS: tuple[str, ...] = (
    "各专科去重后的合集",
    "（未识别）",
    "(未识别)",
    "待补充",
    "占位",
    "概括用户主诉",
    "概括主诉",
    "一到两句",
    "一到三条",
    "一条一项",
    "若干条",
    "填写说明",
    "示例文字",
    "举例说明",
    # ---- P1-E1 追加（实测 2026-10-02 第三轮）----
    # E1 把 fusion.md 的示例值改成"描述该装什么"之后，模型又开始照抄**描述本身**：
    #   · 5333 → `directions: ['可能涉及的疾病方向']`
    #   · 4288 → `exams: ['建议检查方']`（描述被截断的残片）
    # 前者是我写的 `"该专科给出的可能方向"` 的近义变体，后者是
    # `"该专科建议的检查"` 的截断。按**语义片段**拦，不逐字匹配全文。
    "可能涉及的疾病方向",
    "可能涉及的方向",
    "可能的方向",
    "该专科给出的可能方向",
    "该专科建议的检查",
    "建议的检查",
    "建议检查",
    "该装什么",
    "描述该装什么",
    # ---- 手风琴展示层回归（2026-10-03）----
    # 前端思考链摘要复用本函数做兜底时发现：JSON 示例的**尾句**仍留在两队
    # 现役提示词里 —— `main_agent/fusion.md:110/111`（conflicts /
    # unavailable_specialties 的示例值）与 `main_agent/risk_review.md:41`
    # （signals 的示例值 `["复核后确认的危险信号，没有则空数组"]`）。
    # `risk_analysis.md:11` 记录的 6929 就是整句照抄的实例（那次抄的是
    # `["命中的危险信号，没有则空数组"]`，同样含本片段）。
    # 按**片段**拦，与上面几条同一策略；正常医学内容不会出现这个短语。
    "没有则空数组",
)

#: 填表说明里的「（例如…）」括号（D-5，2026-10-03）。
#: 只匹配**整对中文/半角圆括号**且括号内以「例如/如/比如」开头。
_EXAMPLE_PAREN = re.compile(r"[（(]\s*(?:例如|比如|如)[^）)]*[）)]")

#: 中文小节序号。九段式最多九节，留出余量避免越界。
#: 定义在**此处**（而非渲染函数旁）是因为 `_title_names_for` 需要它。
_CN_ORDINALS: tuple[str, ...] = (
    "一", "二", "三", "四", "五", "六", "七", "八", "九",
    "十", "十一", "十二", "十三", "十四", "十五",
)


def _title_names_for(title: str) -> tuple[str, ...]:
    """给定一个节标题，列出它**所有可能的写法**（含去编号形态与异写）。

    为什么要单独抽一个函数：渲染层现在传进来的是**无编号纯名**
    （`"症状总结"`），而清洗层传的是**带编号全名**（`"一、症状总结"`）。
    原先各处用 `title[2:]` 硬砍两个字来推导无编号形态，传纯名时会砍成
    `"总结"` 这种错误短名，进而误剥正文。

    这里改成**按已知编号前缀精确剥离**，两种输入都能得到正确结果：
    - `"一、症状总结"` → `("一、症状总结", "症状总结", <异写…>)`
    - `"症状总结"`     → `("症状总结", <异写…>)`
    """
    stripped = title
    for ordinal in _CN_ORDINALS:
        prefix = f"{ordinal}、"
        if title.startswith(prefix):
            stripped = title[len(prefix):]
            break
    aliases = (
        _SECTION_TITLE_ALIASES.get(title)
        or _SECTION_TITLE_ALIASES.get(stripped)
        or ()
    )
    if stripped == title:
        return (title, *aliases)
    return (title, stripped, *aliases)


#: 全部节标题名与异写，用于判断「这一整项就是标题本身」。
_ALL_TITLE_NAMES: frozenset[str] = frozenset(
    name
    for title in _SECTION_TITLES.values()
    for name in _title_names_for(title)
)#: 「短标签 + 冒号」开头的通用形态：`七，就诊科室：<正文>`（2026-09-30 端到端实测）。
#:
#: 标题异写不可能穷举（模型这次把第七节写成「就诊科室」），所以补一条**受限**的通用规则：
#: 只有当这个短标签① 含本节语义词、② 只有 10 字以内、③ **不以否定词开头**时才剥。
#: ③ 是必须的：`不建议：自行使用抗生素` 若把标签剥掉就变成「自行使用抗生素」，
#: 语义正好反了——这类句子一律不动。
_LABEL_PREFIX = re.compile(
    rf"^\s*(?:[{_SECTION_NUMERALS}]+\s*[、,，.．:：]?\s*)?"
    r"([^：:\n。！？；;]{1,10})\s*[:：]\s*"
)

#: 短标签里出现任一「节语义词」才认为它是标题回声。
_SECTION_WORD_HINTS: tuple[str, ...] = (
    "总结", "摘要", "分析", "方向", "问题", "信息", "检查",
    "建议", "科室", "风险", "提示", "关注",
)

#: 标签以这些词开头 ⇒ 不剥（否定/限制语在标签里，剥掉会改变语义或语气）。
_LABEL_SAFE_PREFIXES: tuple[str, ...] = (
    "不", "勿", "禁", "别", "免", "无", "暂不", "非",
)


def _strip_title_prefix(text: str, title: str) -> str:
    """剥掉模型照抄进正文的**本节标题**前缀。

    `prompts/main_agent/final_answer.md` 的输出示例里，示例值就是节标题本身
    （`"symptom_summary": "一、症状总结"`）。7B 会把示例当成值的写法模板，
    产出「一、症状总结：<正文>」；而本模块渲染时已经写死了 `### 一、症状总结`，
    不去掉就会把标题重复输出两遍（实测 2026-09-30 真实问诊）。

    三种实测形态都要覆盖（同一条回复里同时出现过）：
    - `一、症状总结：<正文>` 编号 + 分隔符
    - `二初步分析方向:<正文>` 编号**后面没有分隔符**（2026-09-30 端到端实测）
    - `症状总结：<正文>` 只有标题、没有编号

    E3（2026-10-02）追加两种**方括号包裹**形态：
    - `[八、风险提示]` / `【八、风险提示】` —— 标题被方括号整个包住
    - `[八、风险提示]：<正文>` —— 包住之后还带分隔符

    只剥离与本节标题（或其异写）**逐字相同**的前缀，正文中间出现的编号一律不动。
    编号与标题之间的分隔符可以缺省；缺省时要求标题**紧跟**编号（用零宽断言），
    这样「一过性眩晕」这类以单字编号开头的正常内容不会被误剥。
    """
    if not text:
        return text
    value = str(text)
    names = _title_names_for(title)
    numerals = rf"[{_SECTION_NUMERALS}]+"
    for name in names:
        if not name:
            continue
        escaped = re.escape(name)
        # 编号（可缺省分隔符）+ 标题；标题两侧允许成对的方括号（E3）
        core = (
            rf"^\s*(?:{numerals}\s*[、,，.．:：]\s*|{numerals}\s*(?={escaped}))?"
            rf"[\[【「]?\s*{escaped}\s*[\]】」]?\s*[:：、,，.．]?\s*"
        )
        pattern = re.compile(core)
        if pattern.match(value):
            return pattern.sub("", value, count=1).strip()

    # 通用兜底：`七，就诊科室：<正文>` 这类「短标签 + 冒号」形态（见 `_LABEL_PREFIX`）。
    label_match = _LABEL_PREFIX.match(value)
    if label_match:
        label = label_match.group(1).strip()
        looks_like_title = any(hint in label for hint in _SECTION_WORD_HINTS)
        safe = not label.startswith(_LABEL_SAFE_PREFIXES)
        if looks_like_title and safe:
            return value[label_match.end():].strip()
    return value.strip()


#: 正文**中间**残留的方括号标题（E3）。与 `_strip_title_prefix` 不同，
#: 这里处理的是「标题出现在正文里」而不是「正文以标题开头」。
#:
#: 实测形态（2026-10-02）：
#:   · `皮疹持续三天。[八、风险提示] 如出现呼吸困难请立即就医。`
#:   · `……建议尽快就诊。【六、建议检查】血常规`
#:
#: 只匹配**方括号包裹 + 内容恰为节标题（或其异写）**，因此不会误伤正文里
#: 正常出现的方括号（如 `[1]`、`【图1】`、`[见下表]`）。行首位置的标题前缀
#: 由 `_strip_title_prefix` 负责，此处会一并覆盖（两处幂等，不冲突）。
def _build_bracket_title_pattern() -> re.Pattern[str]:
    """用 `_SECTION_TITLES` + 异写构造「方括号标题」正则（单一来源，不写死字面量）。

    ⚠ 关键：这条正则**把方括号与其中的标题整体吃掉**（`[八、风险提示] ` →
    空串），而不是只删括号。只删括号会留下裸标题、反而把标题并进正文 ——
    实测冒烟就产出过 `风险提示请尽快就医。` 这种语义更差的文本。

    也不需要在它之后再补一条「裸标题」正则：实测那样会**过度匹配**
    （正文正常文本被标题分支误抓），故只此一条。
    """
    parts: list[str] = []
    for full in _SECTION_TITLES.values():
        for name in (full, full[2:], *_SECTION_TITLE_ALIASES.get(full, ())):
            if name:
                parts.append(re.escape(name))
    # 长串优先，避免「风险提示」先匹配掉「八、风险提示」的前半截
    parts.sort(key=len, reverse=True)
    body = "|".join(parts)
    # 允许括号内带编号前缀；括号外可跟一个分隔符
    numerals = rf"[{_SECTION_NUMERALS}]+\s*[、,，.．:：]?\s*"
    return re.compile(
        rf"[\[【「]\s*(?:{numerals})?(?:{body})\s*[\]】」]\s*[:：、,，.．]?"
    )


_BRACKET_TITLE = _build_bracket_title_pattern()


def _strip_bracket_titles(text: str) -> str:
    """剥掉正文中残留的**方括号标题**（E3）。

    模型偶尔把「小节标题」连同方括号一起写进正文，渲染后用户会看到
    `皮疹持续三天。[八、风险提示] 如出现呼吸困难请立即就医。` 这种行内噪点。

    与 `_strip_title_prefix` 的分工：
    - 前者只管**行首**的裸标题前缀；
    - 本函数管**任意位置**、且**被方括号包裹**的标题。

    ⚠ 必须**连括号带标题一起剥**（只剥括号会造出新的裸标题，见
    `_build_bare_title_pattern` 的说明）。

    安全边界：只匹配「方括号 + 内容恰为已知节标题/异写」，
    故 `[1]`、`【图1】`、`[见下表]`、`[2026-10-02]` 这类正常方括号一律不动。
    """
    if not text:
        return text
    value = str(text)
    if not _BRACKET_TITLE.search(value):
        return value  # 没有方括号标题 ⇒ 原样返回（零误伤、零多余空格处理）
    # 整体吃掉「方括号 + 其中的标题」（含可选编号与括号后分隔符）
    cleaned = _BRACKET_TITLE.sub(" ", value)
    # 清理残留的多余空格与句首标点（"。[八、风险提示] 如" → "。如"）
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([，。；、！？：])", r"\1", cleaned)
    cleaned = re.sub(r"([。；！？])[ \t]+", r"\1", cleaned)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# E6：契约外的 Markdown 结构（2026-10-03，D-4 / D-6）
# ---------------------------------------------------------------------------
#: 行首的 Markdown 标题标记（`#` ~ `######`）。
#:
#: 动机（实测 12016 同族病例，`_probe_d2_db.py` 直查落库值）：
#:   · `sections.symptom_summary` = `# 大腿内侧发红瘙痒，持续一两个月了`
#:     —— 渲染进「一、症状总结」后，这个 `#` 会被前端 Markdown 渲染成**一级
#:     标题**，字号比 `### 一、症状总结` 还大，页面版式当场崩掉。
#:   · `sections.care_advice` =
#:     `### 医院科室及看医生的紧急程度：\n- 可先到医院就诊评估…\n\n#### 风险提示:\n如果出现严重化脓、破溃，请立即就医。`
#:     —— 模型把**自造的小标题**写进了字段值。渲染出来是第七节里又冒出两个
#:     契约外的 `###`/`####` 标题，其中一个还叫「风险提示」，与第八节
#:     `### 八、风险提示` **同名不同内容**（"请立即就医" vs "无需立即就医"），
#:     用户读到的是同一份答复里两份互相矛盾的风险提示。
#:
#: 处置口径（两道，缺一不可）：
#: 1. 去掉行首的标题标记（**保留文字**）——「### 医院科室及看医生的紧急程度：」
#:    变成「医院科室及看医生的紧急程度：」，读得出是什么，但不再是标题；
#: 2. **整行只是某个节标题（或其异写）时就整行丢掉**——`风险提示:` 整行删掉，
#:    这样它就不会被读成"第二个第八节"。
#:
#: ⚠ 为什么不加「裸标题正则」（项目记忆已载的历史教训）：早先试过在正文**中间**
#:   匹配裸标题，**过度匹配**（正常文本被当标题吃掉）而撤销。本函数只处理
#:   **整行**、且**整行恰好等于标题**的情形，不做任何行内匹配，因此不会误伤
#:   `如果出现呼吸困难请立即就医。` 这类正常句子。
_MD_HEADING_MARKER = re.compile(r"^[ \t]*#{1,6}[ \t]*", re.MULTILINE)


def _build_bare_title_line_pattern() -> re.Pattern[str]:
    """构造「整行只是某个节标题」的正则（单一来源，不写死字面量）。"""
    parts: list[str] = []
    for full in _SECTION_TITLES.values():
        for name in (full, full[2:], *_SECTION_TITLE_ALIASES.get(full, ())):
            if name:
                parts.append(re.escape(name))
    # 长串优先，避免「风险提示」先吃掉「八、风险提示」的前半截
    parts.sort(key=len, reverse=True)
    body = "|".join(parts)
    numerals = rf"[{_SECTION_NUMERALS}]+\s*[、,，.．:：]?\s*"
    return re.compile(
        rf"^[ \t]*(?:{numerals})?(?:{body})[ \t]*[:：、,，.．]?[ \t]*$",
        re.MULTILINE,
    )


_BARE_TITLE_LINE = _build_bare_title_line_pattern()


def _strip_structural_headings(text: str) -> str:
    """去掉字段值里契约外的 Markdown 标题结构（E6，见上方常量说明）。

    幂等：跑第二遍不再变化（`_tidy_text` 与 `_clean_text` 都会调它）。

    Examples:
        >>> _strip_structural_headings("# 大腿内侧发红瘙痒")          # D-6
        '大腿内侧发红瘙痒'
        >>> _strip_structural_headings("#### 风险提示:")               # D-4
        ''
        >>> _strip_structural_headings("### 医院科室及看医生的紧急程度：")
        '医院科室及看医生的紧急程度：'
        >>> _strip_structural_headings("如果出现呼吸困难请立即就医。")    # 正常句子不动
        '如果出现呼吸困难请立即就医。'
    """
    value = str(text or "")
    if "#" not in value:
        return value
    value = _MD_HEADING_MARKER.sub("", value)      # ① 去标记、留文字
    value = _BARE_TITLE_LINE.sub("", value)        # ② 整行是标题回声 ⇒ 整行丢掉
    # ③ 逐行去尾空白 + 归并空行（丢掉标题后原位会留下空行）
    lines = [line.rstrip() for line in value.split("\n")]
    out: list[str] = []
    for line in lines:
        if not line:
            if not out or out[-1] == "":
                continue                            # 行首空行与连续空行压掉
            out.append("")
            continue
        out.append(line)
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out).strip()


#: 症状复述的形态特征：时间量词 + 部位/主观感受词。
#: 用于把「风险提示」里被模型夹带进来的**主诉原文**切出去。
_SYMPTOM_RECITE_HINTS = (
    "星期", "个月", "年多", "多年", "一年多", "两天", "三天", "几天",
    "一直", "反复", "开始", "出现一块", "很痒", "瘙痒", "脫皮", "脱皮",
)
#: 真正的风险提示一定含这些词之一；不含就说明这一整段不是风险提示。
_RISK_NOTICE_HINTS = (
    "就医", "就诊", "急诊", "医院", "门诊", "立即", "尽快", "及时",
    "加重", "恶化", "危险", "紧急", "警惕", "注意", "观察", "发热",
    "呼吸", "意识", "麻木", "剧痛", "出血", "昏迷", "建议",
)


#: 切句时丢掉的标点（只丢这些，句末句号另外记着补回来）。
_RISK_NOTICE_DROP_PUNCT = " -—·、,，;；:："


def _risk_notice_sentences(value: str) -> list[tuple[str, str]]:
    """把整段切成 `(小句正文, 它原本的句末标点)`。

    只按**句末句号**和换行切，不用逗号——逗号在「建议尽快就医，避免加重」
    里是句内停顿，切开反而碎。

    正文**剥掉末尾句号**、句号单独记在第二项里，最后原样拼回。
    这样做的收益是调用方能区分「这句有句末标点」与「这句没有」——
    拼接时要靠它决定是否补分隔符，否则会拼出 `急诊。；如症状加重`。
    """
    out: list[tuple[str, str]] = []
    for raw in re.split(r"\n+", value):
        for chunk in re.split(r"(?<=[。！？!?])", raw.strip()):
            stripped = chunk.strip()
            if not stripped:
                continue
            # 句末标点单独摘出来；正文再去首尾的其它标点与列表符。
            #
            # ★★ `！`/`？` 与 `。` **同权**（2026-10-03 修，实测 12016 同族病例）：
            #    此前只认 `。`，于是 `…请立即就医！；` 这种以 `；` 收尾、中间有 `！`
            #    的段被判成「没有句末标点」（`punct=""`），拼接时又被补一个 `；`
            #    ⇒ **清洗层自己拼出 `！；`**（详见 `_clean_risk_notice` 的拼接注释）。
            #    `stripped` 已在上面的空串分支拦掉，`[-1:]` 取不出越界索引。
            punct = ""
            if stripped[-1:] in _END_PUNCT:
                punct = stripped[-1]
                stripped = stripped[:-1]
            body = stripped.strip(_RISK_NOTICE_DROP_PUNCT)
            if not body:
                continue
            out.append((body, punct))
    return out


def _clean_risk_notice(text: str) -> str:
    """清洗第八节「风险提示」被夹带的**主诉复述**（P1-E1 第四轮实测 11313）。

    真实脏值：
        皮肤发痒、脱皮；\\n\\n两只眼睛四周出现一块红的，很瘙痒上眼皮还会脫。
        有3个星期左右了，请尽快去当地医院的眼科门诊就诊

    模型把「症状复述 + 就医建议」一起塞进了风险提示字段。用户看第八节时
    先读到一遍自己的主诉（第一节已经印过了），风险提示被淹在后面。

    处置口径（保守，宁可不动也不误删）：
    - 若整段**不含任何**风险提示关键词 ⇒ 判定它不是风险提示，返回空串
      （交给 `render_sections` 用 `risk_advice(level)` 兜底）。
    - 否则按**句末句号/换行**切成小句，丢掉明显是症状复述的小句，
      保留含风险关键词的小句。全都丢光时返回空串走兜底。

    ★ 幂等 + 保留句末句号（2026-10-02）：本函数会被 `render_sections`
    调用一次，而 `sections` 又可能再次流经渲染层，所以**重复调用必须
    得到同一结果**，且**不能吃掉 `。`**——既有契约
    （`test_sections_text_fields_are_cleaned`）要求
    `风险提示：目前没有发现明确的危险信号。` 清洗后句号仍在。
    """
    value = (text or "").strip()
    if not value:
        return ""
    if not any(h in value for h in _RISK_NOTICE_HINTS):
        return ""

    kept: list[str] = []
    for piece, punct in _risk_notice_sentences(value):
        # 去掉小句内部残留的"复述尾巴"：
        #   `有3个星期左右了，请尽快去当地医院的眼科门诊就诊`
        # → 前半是症状时长（复述），后半才是真正的建议，只留后半。
        if "，" in piece:
            head, tail = piece.split("，", 1)
            if any(h in head for h in _SYMPTOM_RECITE_HINTS) and any(
                h in tail for h in _RISK_NOTICE_HINTS
            ):
                piece = tail.strip()

        has_risk = any(h in piece for h in _RISK_NOTICE_HINTS)
        looks_recite = any(h in piece for h in _SYMPTOM_RECITE_HINTS)
        if has_risk:
            kept.append((piece, punct))
        elif looks_recite:
            # 纯症状复述，丢掉
            continue
        else:
            # 既不像风险提示、也不像症状复述的中性短句：保守保留
            kept.append((piece, punct))
    if not kept:
        return ""

    # 同一句话重复出现时只留一次（`dict.fromkeys` 保序去重）。
    #
    # ★ 拼接规则（2026-10-02 修「冒号结尾无下文 / 句子粘连」）：
    #   切句时**冒号被当分隔符丢掉了**，于是
    #       `请尽快就医：\n\n如出现呼吸困难请立即急诊。`
    #   会被拼成 `请尽快就医如出现呼吸困难请立即急诊。` —— 两个句子直接粘在一起，
    #   读起来像一句病句。这里给「上一小句没有句末标点」的交界处补一个中文分号
    #   作边界：既读得通，又不会被误认为句末。
    #   ⚠ 判据是**上一句**缺标点，不是当前句 —— 否则会拼出 `急诊。；如症状加重`。
    #   ⚠ 只补分隔符，**不凭空造句号**（避免把引导语变成独立断言）。
    parts: list[str] = []
    prev_open = False  # 上一小句是否缺少句末标点
    for body, punct in dict.fromkeys(kept):
        if prev_open:
            parts.append("；")
        parts.append(body + (punct or ""))
        prev_open = not punct
    out = "".join(parts).strip(_RISK_NOTICE_DROP_PUNCT)
    # 补出来的分隔符若正好落在末尾（末句本就没标点）要去掉。
    out = out.rstrip("；;，,")
    # ★ 出口收口（2026-10-03）：上面那道 `prev_open` 判定依赖 `punct`，而任何
    #   跨句拼接都可能留下「句末标点 + 分隔符」的组合。这里做一次确定性归一，
    #   保证**无论本函数从哪条调用路径进来**，出去的值都是干净的
    #   （与 E5「一个字段只有一条出口」同口径；治因见 `_risk_notice_sentences`）。
    #   ⚠ 不会误伤 `请尽快就医；如出现呼吸困难…` 这种以分号连接的**正常**断句：
    #     该分号前不是句末标点，`_PUNCT_AFTER_END` 不命中。
    out = _tidy_punctuation(out)
    return out if any(h in out for h in _RISK_NOTICE_HINTS) else ""


def _is_placeholder_text(text: str) -> bool:
    """这条内容是不是「标题本身 / 占位示例文字」，而不是真内容。

    判据三条：
    1. 去掉首尾标点后，整串等于某个节标题或它的异写；
    2. 整串里包含已知占位片段（见 `_PLACEHOLDER_LEAKS`）；
    3. **D-5（2026-10-03）**：去掉「（例如…）」括号后，剩下的整串等于某个
       节标题/异写 ⇒ 这是**提示词写给模型的填表说明**，不是内容。

    判据 3 的动机（实测 12016 同族病例，落库值）：
        第四节 `concerns` = `["需要补充的信息（例如症状的时长）"]`
        （另一轮是 `需要补充的信息（例如症状持续时间、既往用药）`）
    模型把 final_answer.md 里「该写什么」的说明连括号带例子一起抄成了值。
    用户读到的是"系统在告诉他填表格式"，与他的病毫无关系。

    ⚠ 为什么要"去掉括号后**整串**等于标题"这个限定：只按「含『例如』」判会误删
    真实内容（`建议查血常规（例如白细胞计数）` 是合法医嘱）。加上"剩下恰好是
    节标题"这一条，正常内容一律不动。
    """
    value = str(text or "").strip()
    if not value:
        return True
    if value.strip("：:，,。.、 ") in _ALL_TITLE_NAMES:
        return True
    if any(leak in value for leak in _PLACEHOLDER_LEAKS):
        return True
    without_example = _EXAMPLE_PAREN.sub("", value).strip("：:，,。.、 ")
    if without_example != value and without_example in _ALL_TITLE_NAMES:
        return True
    # 变体（端到端实测 2026-10-03，`_probe_d_e2e_v2.out.txt` 第五节）：
    # 模型连标题都没抄，**只抄了括号里的例子** ——
    #   `missing_info = ["（例如持续时间、既往用药）"]`
    # 去掉「（例如…）」之后整个值为空 ⇒ 它同样是填表说明，不是内容。
    if without_example != value and not without_example:
        return True
    return False


#: 公开别名（2026-10-03）：**展示层**模块要复用同一口径的占位语判定。
#:
#: 起因：前端思考链摘要（`graph/stage_digest.py`）一度自己拼串，结果
#: `prompts/specialist/ent_eye.md:81` 的示例原文被模型照抄成值后
#: （`possible_directions=["可能涉及的方向"]`），一边被本函数从最终答复里
#: 拦住、一边又从摘要里漏了出去。口径只能有一份，故对外暴露。
#: 调用方：`app.graph.stage_digest`。
is_placeholder_text = _is_placeholder_text


def _clean_list_items(items: Any) -> list[str]:
    """清理列表项：剥掉结构残片与列表符号、拆开被串成一条的编号要点。

    实测形态：`["一、咽喉炎可能性大；二、"其他症状"需上传图片进一步分析"]`
    ——模型把两个要点连同编号塞进了一个列表项。渲染出来是
    `- 一、…；二、…`，既重复编号又读不出是两条。

    E2（2026-10-02）追加：先剥两端的**结构化标点残片**（`],`、`[`、`、` 等），
    再走原有的列表符号/编号剥离。顺序很重要 —— 残片不先剥掉，
    `],` 里的 `]` 会让后续正则的 `^`-锚定匹配全部失效。

    ⚠ **但方括号标题（E3）必须赶在残片剥离之前处理**：`[八、风险提示]`
    的左方括号一旦被当残片剥掉，E3 的正则就再也匹配不上该标题。
    故这里先做一次 E3，再进残片剥离。
    """
    values: list[str] = []
    raw = items if isinstance(items, (list, tuple)) else [items]
    for item in raw:
        text = _strip_topic_tags(str(item or ""))       # E4：先剥话题标签
        text = _strip_bracket_titles(text)              # E3 先（保住完整方括号）
        text = _strip_list_junk(text)                   # E2：剥两端残片
        if not text:
            continue
        text = _LIST_MARKER.sub("", text).strip()
        parts = [p.strip() for p in _NUMBERED_SPLIT.split(text)]
        for part in parts:
            part = _strip_list_junk(part)      # E2：拆分后各段再剥一次
            part = _LIST_MARKER.sub("", part).strip()
            part = _NUMBER_PREFIX.sub("", part, count=1).strip()
            if part:
                values.append(part)
    return values


def _clean_list_values(items: Any, title: str) -> list[str]:
    """列表字段的完整清洗：拆编号要点 → 剥本节标题前缀 → 丢掉空项与占位项。

    `render_markdown` 与 `render_sections` 共用这一条路径，
    否则「markdown 干净、落库的结构字段还脏」这种分叉迟早出现。

    E3：额外剥掉条目**内部**残留的方括号标题（`[八、风险提示]`）。
    ⚠ E3 必须先于 E2 的残片剥离，否则左方括号被当残片剥掉、标题正则失配
      （与 `_clean_text` 同一坑，详见那里说明）。
    """
    values: list[str] = []
    for item in _clean_list_items(items):
        cleaned = _strip_bracket_titles(item)          # E3（先）
        cleaned = _strip_title_prefix(cleaned, title)
        cleaned = _strip_list_junk(cleaned)            # E2（后，收尾）
        cleaned = _tidy_text(cleaned)                  # E5：收口（标点/缩进）
        if cleaned and not _is_placeholder_text(cleaned):
            values.append(cleaned)
    return values


def _clean_text(value: Any, title: str) -> str:
    """文本字段的完整清洗：剥本节标题前缀；剩下的是标题本身或占位语就返回空串。

    与 `_clean_list_values` 同一口径，避免「列表字段干净、文本字段还印着标题」。

    E2：文本字段同样会夹带结构化残片（实测 `analysis_direction` = `"湿疹可能大],"`）
        —— 故这里也要过 `_strip_list_junk`，否则「列表干净、文本还挂着 `],`」。
    E3：额外剥掉正文中残留的方括号标题（形如 `……。[八、风险提示] 如出现…`）。

    ⚠ **顺序敏感（实测踩坑）**：E3 必须**先于** E2。若 E2 先跑，`_strip_list_junk`
    会把 `[八、风险提示]` 的**左方括号**当残片剥掉，剩下 `八、风险提示]` 这种半残
    形态，E3 的方括号正则就再也匹配不上，标题反而并进正文
    （产出 `皮疹持续三天。八、风险提示如出现呼吸困难请立即就医。`）。
    E4：先剥用户输入里带来的 `#话题#` 标签（详见 `_strip_topic_tags`）。
    """
    raw = _strip_topic_tags(str(value or "").strip())       # E4：先剥话题标签
    raw = _strip_structural_headings(raw)                   # E6（D-4/D-6）：去契约外标题
    raw = _strip_bracket_titles(raw)                        # E3（见上）
    raw = _strip_list_junk(raw)                             # E2
    cleaned = _strip_title_prefix(raw, title)
    cleaned = _strip_list_junk(cleaned)                     # E2：前缀剥完再收一次尾
    cleaned = _tidy_text(cleaned)                           # E5：收口（标点/缩进）
    return "" if _is_placeholder_text(cleaned) else cleaned


def _dedupe_key(text: str) -> str:
    """跨节比较用的归一化键：去首尾空白与尾部句读，其余原样。"""
    return str(text or "").strip().rstrip("。．.；;，,、 ")


#: 一条内容里用顿号/逗号/分号串起来的多个条目（模型常把多个检查项拼成一条，
#: 再整条塞进别的字段）。
_ITEM_SPLIT = re.compile(r"[、,，;；/|]")

#: 检查项后面常见的噪声后缀：`mathic实验结果`、`皮肤镜检查结果`。
#: 去掉后缀后与已知检查项逐字相等 ⇒ 仍判定为检查项。
_ITEM_TAIL_NOISE: tuple[str, ...] = (
    "结果", "报告", "数据", "数值", "检查单", "单据", "值",
)


def _exam_key(text: Any) -> str:
    """检查项/待比较文本的归一化键：去首尾空白句读、去空格、统一「试验/实验」。

    「试验 / 实验」是同一含义的两种常见写法，而 7B 会在**同一份输出里前后不一致**
    （实测落库：`exams = ["mathic试验"]`、`missing_info = ["mathic实验结果"]`）。
    不统一的话，去掉「结果」后缀也对不上，检查项就留在第五节里。
    只做这一组同义归一（确定性、无歧义）；不做模糊匹配、不做相似度。
    """
    return (
        _dedupe_key(text)
        .replace(" ", "")
        .replace("\u3000", "")
        .replace("实验", "试验")
    )


def _looks_like_exam(part: str, exam_keys: set[str]) -> bool:
    """这一小段是不是某个**已知检查项**（含带噪声后缀的变体）。"""
    key = _exam_key(part)
    if not key:
        return False
    if key in exam_keys:
        return True
    for noise in _ITEM_TAIL_NOISE:
        if key.endswith(noise) and key[: -len(noise)] in exam_keys:
            return True
    return False


def _drop_misplaced_exams(
    missing_info: Sequence[str], exam_pool: Sequence[str]
) -> list[str]:
    """把误灌进「五、建议补充的信息」的**检查项**摘出去（D-2，2026-10-03）。

    动机（直查落库值，`_probe_d2_db.py`）：同一个 12016 同族病例，

        fused.missing_info    = ["耳镜检查法、外诊检"]        ← 五官科的**检查项**
        fused.suggested_exams = []                            ← 真正的检查字段是空的
        sections.specialty_analysis[0].exams = ["耳镜检查法", "外诊检"]

    融合模型把「建议检查」的内容写进了「建议补充的信息」字段，同时把
    「建议检查」留空 ⇒ 第五节印着检查项、**第六节整节消失**（编号四→五→七）。
    另一轮更明显：`missing_info = ["皮肤镜检查","mathic试验","mathic实验结果"]`。

    处置：只做**整条判定**，宁可少删不误删 ——
      · 把一条内容按顿号/逗号/分号拆开；
      · 若**每一小段**都能在已知检查项里找到（含去掉「结果/报告」等后缀后相等），
        则整条丢弃；
      · 拆开后有任何一段不是检查项 ⇒ **整条保留**。
    这样 `耳镜检查法、外诊检`（全部命中）会被丢掉，而
    `建议补充既往用药情况` 这类真内容不会被误删。

    ⚠ 不做含糊的包含匹配：`症状持续时间及既往用药` 里虽然含「检查」二字，
      但它不是任何已知检查项 ⇒ 原样保留。

    Examples:
        >>> _drop_misplaced_exams(["耳镜检查法、外诊检"], ["耳镜检查法", "外诊检"])
        []
        >>> _drop_misplaced_exams(["皮肤镜检查", "既往用药情况"], ["皮肤镜检查"])
        ['既往用药情况']
    """
    exam_keys = {_exam_key(item) for item in exam_pool if _exam_key(item)}
    if not exam_keys:
        return list(missing_info)
    kept: list[str] = []
    for item in missing_info:
        parts = [p.strip() for p in _ITEM_SPLIT.split(str(item)) if p.strip()]
        if parts and all(_looks_like_exam(part, exam_keys) for part in parts):
            continue
        kept.append(item)
    return kept


def _collect_exam_terms(
    fused: FusionResult | None, sections: Sequence[Mapping[str, Any]]
) -> list[str]:
    """本轮所有**已知检查项**：融合字段 + 各专科块里的检查项（去重保序）。

    这是 `_drop_misplaced_exams` 的判据来源，也是第六节兜底的第三级来源。
    """
    pool: list[str] = []
    if fused is not None:
        pool.extend(str(item) for item in (fused.suggested_exams or []))
    for section in sections or []:
        pool.extend(str(item) for item in (section.get("exams") or []))
    return [item for item in dict.fromkeys(pool) if item.strip()]


def _dedupe_cross_section(
    concerns: Sequence[str],
    suggested_exams: Sequence[str],
) -> list[str]:
    """第四/六节跨节去重：同一句话不在两节各印一遍（2026-10-03）。

    动机（实测 12016 同族病例，`_probe_degraded_flag.out.txt`）：finalize 这个
    7B 节点把 `concerns` 与 `suggested_exams` 填成**逐字相同**的两串，渲染出来是

        四、可能需要进一步关注的问题
        - 需要排除其他疾病（如糖尿病）导致的异常情况。
        六、建议检查
        - 需要排除其他疾病（如糖尿病）导致的异常情况。

    九段式里出现整节复读，用户会认为系统在凑字数 —— 这正是本轮要根除的
    「字段串味」。提示词层已同步加边界说明（`prompts/main_agent/final_answer.md`），
    但提示词对 7B 的约束力不稳定，故这里再加一道**确定性**兜底。

    做法：只做**整条完全相同**的判定（归一化去尾部句读后比较），把
    `suggested_exams` 中已在 `concerns` 里出现过的条目删掉。不做包含匹配、
    不做相似度 —— 宁可少删，也不要把一条真正的检查项误删。

    ⚠ 不动 `concerns`：第四节是本例的关注点汇总，是模型有意给出的。第六节若因此
      变空，`_list_section` 会整节省略 —— 这比复读好，且第三节「相关专科分析」
      里本来就有专科给出的检查项，信息并没有丢。

    Examples:
        >>> _dedupe_cross_section(["需排除糖尿病"], ["需排除糖尿病", "皮肤镜检查"])
        ['皮肤镜检查']
        >>> _dedupe_cross_section(["需排除糖尿病。"], ["需排除糖尿病"])   # 尾部句号不影响判定
        []
    """
    seen = {_dedupe_key(item) for item in concerns or []}
    seen.discard("")
    if not seen:
        return list(suggested_exams or [])
    return [item for item in suggested_exams or [] if _dedupe_key(item) not in seen]


#: 第二节退化的长度阈值（去空白后的字符数）。正常的方向说明是句子，
#: 实测退化值 `- 湿疹`（2 字）、`- 大腿外阴部皮炎`（7 字）都在此之下。
_SHORT_DIRECTION_CHARS = 14


def _with_direction_lead(
    direction: str, sections: Sequence[Mapping[str, Any]]
) -> str:
    """第二节内容退化成一个词/短语时，补上「综合各专科意见」的引导语（D-7）。

    实测落库值（`_probe_d2_db.py`）：
        `sections.analysis_direction = "- 湿疹"`（同族病例另一轮是
        `- 大腿外阴部皮炎- 需要排除梅毒感染的可能性。`）
    用户看到的是「二、初步分析方向」下孤零零一个词，还带着模型写的列表符号。

    ⚠ 代码**不编临床方向**（第 54 节明令禁止「未经专科支撑的疾病方向」），
      只借一句**如实**的引导语（告知汇总了哪几个专科），与 `result_fusion`
      的 E1 口径同源（延迟导入 `nodes._direction_for_sections`，避免循环依赖）。

    触发判据（保守，两条同时成立才补，宁可不动）：
      · 去掉行首列表符号后非空；
      · **不含**任何句末标点（`。！？`）—— 正常的方向说明是句子；
      · 去空白后不超过 `_SHORT_DIRECTION_CHARS` 字。
    """
    text = _LIST_MARKER.sub("", str(direction or "").strip()).strip()
    if not text:
        return ""
    degenerate = len(re.sub(r"\s", "", text)) <= _SHORT_DIRECTION_CHARS and not any(
        p in text for p in _END_PUNCT
    )
    if not degenerate:
        return text
    lead = ""
    try:  # 延迟导入：`nodes` 依赖本模块，模块级导入会成环
        from app.graph.nodes import _direction_for_sections  # noqa: PLC0415

        lead = _direction_for_sections(list(sections))
    except Exception:  # pragma: no cover - 拿不到引导语就原样返回，绝不编
        lead = ""
    return f"{lead}{text}" if lead else text


def render_sections(
    answer: FinalAnswer,
    fused: FusionResult | None,
    *,
    risk_level: int = 0,
    specialty_names: Mapping[str, str] | None = None,
    user_text: str = "",
    prior_summary: str = "",
) -> dict[str, Any]:
    """组装 `ResultSections` 的字典形状（第 39 节）。

    返回 dict 而不是 `ResultSections` 对象：调用方要把它塞进 LangGraph
    State，而 State 里只放 JSON 形状的数据（见 `graph/state.py` 的说明）。
    """
    names = dict(specialty_names or {})
    sections = _specialty_sections(fused, names)

    # 第七节「就医建议」兜底。用户最关心的「要不要去医院」就在这一段，
    # 而 finalize 用的 7B 实测**两轮都整段留空**（2026-09-30），
    # 融合层算出的 care_advice 也没被它搬过来——于是用户拿不到任何就医指引。
    # `nodes.finalize` 里的兜底只在模型**调用失败**时生效，这里补上
    # 「模型成功但字段为空」这一种。口径复用 risk_advice()，与
    # config/risk_rules.json 一致，不引入新的判断。
    care_advice = _clean_text(
        answer.care_advice, _SECTION_TITLES["care_advice"]
    ) or risk_advice(risk_level)

    # ---- P1-E1：第二节「初步分析方向」兜底 ----
    #
    # 实测（2026-10-02，E1 第二轮 20 例）：fusion 层已补出 `analysis_direction`，
    # 但 **finalize 是另一个模型节点**，它自己重新生成该字段，仍然会写空
    # （9091 / 12016 / 11313 三例 `final_answer` 输出 259~377 字、字段为空）。
    # 于是「二、初步分析方向」整节继续消失。
    # ⇒ 与上面 `care_advice` 完全同一类问题、同一处置：模型成功但字段为空时
    #   由代码补齐，口径取 `fused.analysis_direction`（它是确定性的：
    #   result_fusion 已保证专科 ok 时非空）。**不是**新判断，只是把已经算出来
    #   的东西搬到位。
    analysis_direction = _clean_text(
        answer.analysis_direction, _SECTION_TITLES["analysis_direction"]
    )
    if not analysis_direction and fused is not None:
        analysis_direction = _clean_text(
            fused.analysis_direction, _SECTION_TITLES["analysis_direction"]
        )
    # ---- D-7（2026-10-03）：第二节退化成一个词时补上如实引导语 ----
    analysis_direction = _with_direction_lead(analysis_direction, sections)

    # ---- P1-E1：第八节「风险提示」兜底 ----
    #
    # 与第二节**完全同因**，但更严重：实测 E1 第三轮 20 例，第八节从 B4 的
    # 「2 例有内容」掉到「0 例」——5333 原本有效的
    # 「如果出现下肢麻木，建议及时到医院就诊。」整节消失。
    # 原因同上：finalize 自己重新生成 `risk_notice` 并写空。
    # ⇒ 同样取 `fused.risk_notice` 兜底（`result_fusion` 已保证非空）。
    #
    # ⚠ 注意这里**必须**在 `answer.risk_notice` 为空时才回退：9091 在 B4 时期
    #   的 `risk_notice` 是 `'- 请尽快就医，避免延误病情：'`（冒号断句的残片，
    #   正是 E1 要根除的那类碎句）。**不能**因为"B4 有内容"就保留它。
    risk_notice = _clean_text(
        answer.risk_notice, _SECTION_TITLES["risk_notice"]
    )
    risk_notice = _clean_risk_notice(risk_notice)
    if not risk_notice and fused is not None:
        # ⚠ **兜底值也必须过 `_clean_risk_notice`**（10-02 实测 11313 踩坑）：
        #
        #   `answer.risk_notice` = 空（模型没写），于是走到这里取 `fused` 的。
        #   而 11313 的 `fused.risk_notice` **正是那句主诉复述**：
        #     `- 皮肤发痒、脱皮；\n\n两只眼睛四周出现一块红的，很瘙痒上眼皮还会脫。
        #      有3个星期左右了，请尽快去当地医院的眼科门诊就诊`
        #
        #   首版这里只调 `_clean_text`（只剥标题前缀、挡占位语），
        #   **不复述清洗** ⇒ 脏值原样落库、印进第八节。
        #   上游 `answer.risk_notice` 那条路径清洗得再干净也没用——
        #   脏值是从**兜底分支**绕进来的。
        #
        #   ⇒ 口径：**任何进入 `risk_notice` 的值，无论来自模型还是融合层，
        #     都必须过同一个清洗函数。** 一个字段只有一条清洗路径。
        risk_notice = _clean_risk_notice(
            _clean_text(fused.risk_notice, _SECTION_TITLES["risk_notice"])
        )

    # ---- D-3 续（2026-10-03）：第八节的**最后一道**兜底 ----
    #
    # 端到端实测（`_probe_d_e2e.out.txt`，输入「大腿内侧很痒 + 发红」）：
    #   `fused.risk_notice` = `- 大腿外阴部的这个症状表现，需要考虑是局部皮肤组织
    #     出现红色斑疹伴有瘙痒的症状发生多长时间？\n- 请问你目前的具体情况是什么
    #     时候开始发生的呢,最近有没有什么诱因…`
    #   —— 这是**主诉复述 + 追问**，不是风险提示。`_clean_risk_notice` 正确地把它
    #   整段清空（一个风险关键词都没命中）⇒ 而本函数**没有下一道兜底** ⇒
    #   **第八节整节消失**：一次「建议关注」的问诊，用户拿不到任何风险提示，
    #   正文末尾还断在「七、」上。第九节免责声明仍在，读起来更像系统漏答。
    #
    # 口径复用 `risk_advice()` —— 与 `_fallback_fusion` 给 `risk_notice` 的兜底
    # **是同一句话**（`notice = risk_advice(int(risk.level))`），不引入新的判断，
    # 也与第七节 `… or risk_advice(risk_level)` 的处置完全同构。
    if not risk_notice:
        risk_notice = risk_advice(risk_level)

    # 用户问过用药就由代码补上交代（见 `MEDICATION_NOTICE` 的说明）。
    # 放在这里而不是只靠提示词：模型这一层实测不听话，而「用户问了却没人回答」
    # 是本项目最不能接受的失败形态之一。
    care_advice = _with_medication_notice(
        care_advice, user_text=user_text, prior_summary=prior_summary
    )

    # 各字段统一清洗掉被照抄的节标题与占位示例文字（见 `_strip_title_prefix`
    # 与 `_is_placeholder_text`）。放在这里而不是只在 render_markdown 里做，
    # 是因为 `sections` 会**落库**（analysis_results.sections）并可能被前端
    # 按结构字段渲染——只清 markdown 的话，结构字段里仍留着脏值。
    concerns = _clean_list_values(answer.concerns, _SECTION_TITLES["concerns"])
    missing_info = _clean_list_values(
        answer.missing_info, _SECTION_TITLES["missing_info"]
    )
    # ---- P1-E1：第五节「建议补充的信息」兜底（2026-10-03 补）----
    #
    # 与第二节 / 第七节 / 第八节**完全同因、同法**，之前唯独漏了这一节：
    # finalize 是**另一个模型节点**，它自己重新生成 `missing_info`，实测
    # （12016 同族病例）写空 ⇒ 第五节整节消失。这不是单纯少一段：写死的编号
    # 会印出「四、」紧接「六、」，用户读到的是**断号**，像系统漏答了一段。
    # 上游 `_fallback_fusion` 已把各专科的 `suggested_info` 汇入
    # `fused.missing_info`（确定性），直接搬过来即可 —— 不是新判断。
    #
    # ⚠ 只在为空时回退，且回退值同样过 `_clean_list_values`
    #   （剥标题前缀 / 挡占位语）—— 一个字段只有一条清洗路径，
    #   与 `risk_notice` 兜底那条注释同一个教训。
    if not missing_info and fused is not None:
        missing_info = _clean_list_values(
            fused.missing_info, _SECTION_TITLES["missing_info"]
        )
    # ---- D-2（2026-10-03）：把误灌进第五节的**检查项**摘出去 ----
    #
    # 判据取「本轮所有已知检查项」= 融合字段 + 各专科块里的检查项（`exam_pool`）。
    # 直查落库值实测：融合模型把五官科的检查项写进了
    # `missing_info = ["耳镜检查法、外诊检"]`，同时把 `suggested_exams` 留空
    # ⇒ 第五节印着检查项、第六节整节消失（编号四→五→七）。
    # 详见 `_drop_misplaced_exams`（只做整条判定，宁可少删不误删）。
    exam_pool = _collect_exam_terms(fused, sections)
    if missing_info:
        missing_info = _clean_list_values(
            _drop_misplaced_exams(missing_info, exam_pool),
            _SECTION_TITLES["missing_info"],
        )

    # ---- D-2：第六节「建议检查」三级兜底（2026-10-03 补）----
    #
    # 与第二节 / 第五节 / 第七节 / 第八节**完全同因、同法**，之前唯独漏了这一节：
    # finalize 是另一个模型节点，它自己重新生成 `suggested_exams` 且常写空；
    # 融合模型又可能把检查项写进了别的字段 ⇒ 第六节整节消失，用户读到的是
    # 「四、」紧接「七、」的**断号**，像是系统漏答了一段。
    # 兜底顺序：模型 → 融合字段 → **各专科块里的检查项合集**（原样搬运，只清洗）。
    #
    # ⚠ 第三节按专科列检查项、第六节是本轮汇总 —— 两层同时出现是**既定设计**
    #   （融合提示词的口径就是「各专科去重后的合集」），不算重复。
    suggested_exams_items = _clean_list_values(
        answer.suggested_exams, _SECTION_TITLES["suggested_exams"]
    )
    if not suggested_exams_items and fused is not None:
        suggested_exams_items = _clean_list_values(
            fused.suggested_exams, _SECTION_TITLES["suggested_exams"]
        )
    if not suggested_exams_items and sections:
        suggested_exams_items = _clean_list_values(
            exam_pool, _SECTION_TITLES["suggested_exams"]
        )
    # 六节从四节里去掉重复条目（见 `_dedupe_cross_section`）。必须在两者都清洗完
    # **之后**做：清洗会改写文案（剥标题前缀、剥结构残片），拿脏值比较会漏判。
    suggested_exams = _dedupe_cross_section(concerns, suggested_exams_items)

    result: dict[str, Any] = {
        "symptom_summary": _clean_text(
            answer.symptom_summary, _SECTION_TITLES["symptom_summary"]
        ),
        "analysis_direction": analysis_direction,
        "specialty_analysis": sections,
        "concerns": concerns,
        "missing_info": missing_info,
        "suggested_exams": suggested_exams,
        "care_advice": care_advice,
        "risk_notice": risk_notice,
        # 第九节留空：由 `safety.guardrail.sanitize_output()` 统一填。
        "disclaimer": "",
        "risk_level": int(RiskLevel.clamp(risk_level)),
    }
    # 各节的**带编号标题**（如 `{"症状总结": "一、症状总结"}`）。
    #
    # 结果页（`frontend/js/result.js`）读的是结构化 `sections`，没有标题信息，
    # 原先只好自己写死一套编号——空段一省略就和问诊页对不上。
    # 这里把编号随 `sections` 一并下发，两层从同一份数据派生，必然一致。
    #
    # 注意：必须在上面各字段都算完之后再算，编号依赖"哪几节非空"。
    result["section_headings"] = section_headings(result)
    return result


def render_markdown(
    sections: Mapping[str, Any],
    *,
    risk_label: str = "",
    unavailable: Sequence[str] = (),
) -> str:
    """把九段式结构渲染成 Markdown 正文。

    Args:
        sections: `render_sections()` 的产物。
        risk_label: 风险等级中文名，渲染成顶部徽章文案。
        unavailable: 未能提供意见的专科中文名（第 64 节必须如实告知）。

    空段落直接省略，而不是输出「（无）」。九段里通常有几段是空的，
    全列出来会把回答撑成一页纸，反而看不清重点。

    ⚠ 小节编号在本函数**按实际输出的段序统一分配**
    -------------------------------------------
    编号原先写死在 `_SECTION_TITLES` 里。空段一被省略（这是既定设计），
    编号就断链——比如「三、」之后直接跳「五、」，用户会以为系统漏了内容。

    2026-10-03 曾尝试只改这一处并撤销，理由是「编号是跨层契约，
    只改一处会让问诊页与结果页印出不同编号」。**那个理由是误判**：
    本模块是**唯一**印编号的地方——问诊页（`consult.js`）直接渲染本函数的
    markdown，结果页（`result.js`）读结构化 `sections` 后自己写死了同一套编号。
    真正的契约是"两层必须同源"，而不是"编号必须固定"。

    所以现在：编号由本函数**唯一生成**，随实际段序连续递增；
    结果页改为消费本函数的带号标题（见 `frontend/js/result.js`）。
    两层同源 ⇒ 必然一致，且都不再跳号。
    """
    lines: list[str] = []

    if risk_label:
        lines.append(f"**当前风险等级：{risk_label}**")
        lines.append("")

    _section(lines, "症状总结", sections.get("symptom_summary"))
    _section(lines, "初步分析方向", sections.get("analysis_direction"))
    _specialty_block(lines, sections.get("specialty_analysis") or [])
    _list_section(lines, "可能需要进一步关注的问题", sections.get("concerns"))
    _list_section(lines, "建议补充的信息", sections.get("missing_info"))
    _list_section(lines, "建议检查", sections.get("suggested_exams"))
    _section(lines, "就医建议", sections.get("care_advice"))
    _section(lines, "风险提示", sections.get("risk_notice"))

    if unavailable:
        lines.append("")
        lines.append("### 本次未能提供的专科意见")
        lines.append("")
        lines.append(
            "以下专科分析本次没有成功完成，这部分参考意见是缺失的，"
            "**系统没有为它们编造结论**。请以医生面诊为准："
        )
        lines.append("")
        lines.extend(f"- {name}" for name in unavailable)

    return _number_sections("\n".join(lines).strip())


#: 需要参与自动编号的三级标题行。
#:
#: 「本次未能提供的专科意见」**不在九段式内**，是独立的补充区块，
#: 不参与编号——否则它会顶掉一个序号，让九段编号含义漂移。
_UNNUMBERED_HEADINGS: frozenset[str] = frozenset({"本次未能提供的专科意见"})

#: 九段式各节的**规范输出顺序**（节名，不含编号）。
#:
#: 编号就是按这个顺序、跳过空段后依次分配的。`render_markdown` 与
#: `render_sections`（给结果页用）都从这里派生编号，保证两层同源。
_SECTION_ORDER: tuple[str, ...] = (
    "症状总结",
    "初步分析方向",
    "相关专科分析",
    "可能需要进一步关注的问题",
    "建议补充的信息",
    "建议检查",
    "就医建议",
    "风险提示",
)


def _section_ordinal(index: int) -> str:
    """第 `index` 个（0 起）输出段的中文序号；越界时返回空串。"""
    if 0 <= index < len(_CN_ORDINALS):
        return _CN_ORDINALS[index]
    return ""


#: 节名 → `sections` 字段名。用于判断某节是否有内容（决定它是否参与编号）。
_SECTION_FIELD: dict[str, str] = {
    "症状总结": "symptom_summary",
    "初步分析方向": "analysis_direction",
    "相关专科分析": "specialty_analysis",
    "可能需要进一步关注的问题": "concerns",
    "建议补充的信息": "missing_info",
    "建议检查": "suggested_exams",
    "就医建议": "care_advice",
    "风险提示": "risk_notice",
}


def _has_content(value: Any) -> bool:
    """该节是否有内容（决定它是否出现在正文里、是否占用一个编号）。"""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return True


def section_headings(sections: Mapping[str, Any]) -> dict[str, str]:
    """算出各节的**带编号标题**（如 `{"症状总结": "一、症状总结", ...}`）。

    这是编号的**唯一计算入口**——`render_markdown` 与结果页都从这里取，
    保证「问诊页 markdown」与「结果页九段式」对同一份结果印出相同编号。

    编号规则：按 `_SECTION_ORDER` 遍历，**有内容的节才占号**，依次递增。

    ⚠ 免责声明（第九节）**不在 `_SECTION_ORDER` 里**：它的正文由
    `safety.guardrail.sanitize_output()` 在 `render_markdown` **之后**填，
    本函数看不到内容。但它只要非空就必然排在所有节之后，所以单独补一个号。
    """
    headings: dict[str, str] = {}
    index = 0
    for name in _SECTION_ORDER:
        if not _has_content(sections.get(_SECTION_FIELD[name])):
            continue
        ordinal = _section_ordinal(index)
        headings[name] = f"{ordinal}、{name}" if ordinal else name
        index += 1

    if _has_content(sections.get("disclaimer")):
        ordinal = _section_ordinal(index)
        headings["disclaimer"] = f"{ordinal}、免责声明" if ordinal else "免责声明"
    return headings


def _number_sections(markdown: str) -> str:
    """给 `### ` 三级标题按**出现顺序**补上连续的「一、二、三…」。

    只处理 `_SECTION_TITLES` 里登记过的节，以及第三节的固定标题；
    `#### `（专科名）与豁免列表里的标题不动。

    用逐行扫描而非全局正则：正文里可能出现「一、症状总结」这类
    被模型当内容写出来的字样，全局替换会误伤正文。
    """
    if not markdown:
        return markdown

    known: set[str] = set()
    for title in _SECTION_TITLES.values():
        known.update(_title_names_for(title))
    known.add("相关专科分析")

    out: list[str] = []
    index = 0
    for line in markdown.split("\n"):
        if line.startswith("### "):
            name = line[4:].strip()
            if name in _UNNUMBERED_HEADINGS or name not in known:
                out.append(line)
                continue
            ordinal = _section_ordinal(index)
            if not ordinal:
                out.append(line)
                continue
            out.append(f"### {ordinal}、{name}")
            index += 1
        else:
            out.append(line)
    return "\n".join(out)


def risk_badge(level: int) -> str:
    """风险等级的中文名（第 40 节）。"""
    return {
        RiskLevel.GENERAL: "一般咨询",
        RiskLevel.WATCH: "建议关注",
        RiskLevel.RECENT_VISIT: "建议近期就医",
        RiskLevel.URGENT: "需要尽快就医",
        RiskLevel.EMERGENCY: "紧急风险",
    }[RiskLevel.clamp(level)]


def risk_advice(level: int) -> str:
    """风险等级对应的就医建议（与 `config/risk_rules.json` 口径一致）。"""
    return {
        RiskLevel.GENERAL: "无需立即就医，可继续观察。",
        RiskLevel.WATCH: "建议观察变化，必要时进行普通医疗咨询。",
        RiskLevel.RECENT_VISIT: "建议预约相关专科门诊。",
        RiskLevel.URGENT: "建议尽快前往医院就诊。",
        RiskLevel.EMERGENCY: "建议立即寻求急诊或紧急医疗帮助。",
    }[RiskLevel.clamp(level)]


#: 用户明确询问用药时，代码侧必须交代的那句话（第 41 节安全底线允许的方向性意见）。
#:
#: 为什么由代码写、而不只交给模型（2026-10-01 实测）
#: --------------------------------------------------
#: 用户问「你建议我吃什么药」，落库正文**一个字都没提用药**。查下来是提示词只写了
#: 「不能推荐具体药品、剂量」，没写「用户问到用药时该说什么」，7B 于是彻底回避——
#: 安全，但没有回答用户的问题。
#: 补上提示词规则后**仍然不提**：三臂 A/B 里把用户原话放进 `{{prior_summary}}`、
#: 并在上下文里点名要求写进 `care_advice`，输出依旧 0 命中「药」。原因是
#: `final_answer.md` 的输出 JSON 示例值就是节标题本身，7B 的注意力被那些可照抄的
#: 字段占满（这正是 `test_answer_section_format.py` 记录的老问题）。
#: 所以这一句改由代码兜底：提示词负责措辞更好，**底线不依赖模型**。
MEDICATION_NOTICE = (
    "关于您问的用药：本系统不能推荐具体药品、剂量或购买方式。"
    "是否需要用药、用哪一类药，请到相应科室就诊，由医生结合检查来判断。"
)

#: 命中任意一个即视为用户在问用药。只收「药」字的复合词，
#: 避免「对××过敏」这类只是提到药名成分的陈述被误判成询问。
_MEDICATION_HINTS: tuple[str, ...] = (
    "吃什么药",
    "买什么药",
    "哪些药",
    "什么药",
    "用药",
    "吃药",
    "服药",
    "药品",
    "药物",
    "开药",
    "购药",
    "消炎药",
    "止痛药",
    "退烧药",
)


def is_medication_question(*texts: str) -> bool:
    """这些文本里有没有在问用药。纯函数，不依赖模型也不依赖状态。"""
    blob = "\n".join(t for t in texts if t)
    return any(hint in blob for hint in _MEDICATION_HINTS)


def _with_medication_notice(
    care_advice: str, *, user_text: str, prior_summary: str
) -> str:
    """用户问过用药时，把「不能推荐药品」的交代并进第七节。

    模型自己已经写到位的（含「不能推荐」或「遵医嘱用药」），保持它的措辞不加第二句。
    """
    if not is_medication_question(user_text, prior_summary):
        return care_advice
    if "不能推荐" in care_advice or "遵医嘱用药" in care_advice:
        return care_advice
    if not care_advice:
        return MEDICATION_NOTICE
    return f"{care_advice}\n\n{MEDICATION_NOTICE}"


# ---------------------------------------------------------------------------
# 排版辅助
# ---------------------------------------------------------------------------


def _section(lines: list[str], title: str, body: Any) -> None:
    """渲染一段正文。空内容整段省略。"""
    text = _strip_title_prefix(str(body or "").strip(), title)
    if not text:
        return
    lines.append("")
    lines.append(f"### {title}")
    lines.append("")
    lines.append(text)


def _list_section(lines: list[str], title: str, items: Any) -> None:
    """渲染一段列表。空列表整段省略。"""
    values = _clean_list_values(items, title)
    if not values:
        return
    lines.append("")
    lines.append(f"### {title}")
    lines.append("")
    lines.extend(f"- {value}" for value in values)


def _specialty_block(lines: list[str], sections: Sequence[Mapping[str, Any]]) -> None:
    """渲染第三节「相关专科分析」（原样搬运，只做排版）。"""
    if not sections:
        return

    lines.append("")
    lines.append("### 相关专科分析")

    for section in sections:
        name = str(
            section.get("specialty_name") or section.get("specialty") or "专科"
        ).strip()
        lines.append("")
        lines.append(f"#### {name}")

        summary = _tidy_text(str(section.get("summary") or "").strip())
        if summary:
            lines.append("")
            lines.append(summary)

        directions = _tidy_items(section.get("directions"))
        if directions:
            lines.append("")
            lines.append("**可能方向**")
            lines.extend(f"- {item}" for item in directions)

        exams = _tidy_items(section.get("exams"))
        if exams:
            lines.append("")
            lines.append("**建议检查**")
            lines.extend(f"- {item}" for item in exams)


def _specialty_sections(
    fused: FusionResult | None, names: Mapping[str, str]
) -> list[dict[str, Any]]:
    """从融合结果取第三节内容，并补齐专科中文名。

    融合节点返回的段落可能缺 `specialty_name`（模型偶尔会漏），
    这里用注册表补上，保证前端拿到的每一段都有可展示的标题。

    P1-E1：同一科室**只保留一段**。模型偶尔会把同一个专科拆成两段
    （一段讲方向、一段讲检查），渲染出来就是两个「#### 皮肤科」。
    按首次出现顺序去重，保留信息量更大的那一段（字段非空数多的）。
    """
    if fused is None:
        return []

    result: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for section in fused.specialty_sections:
        key = str(section.get("specialty", ""))
        entry = {
            "specialty": key,
            "specialty_name": section.get("specialty_name") or names.get(key, key),
            "summary": str(section.get("summary") or ""),
            "directions": _trim(section.get("directions")),
            "exams": _trim(section.get("exams")),
        }
        if key and key in seen:
            # 已有一段同科室：保留字段数更多的那一段（并列时保留先出现的）
            index = seen[key]
            if _section_weight(entry) > _section_weight(result[index]):
                result[index] = entry
            continue
        if key:
            seen[key] = len(result)
        result.append(entry)
    return result


def _section_weight(section: Mapping[str, Any]) -> int:
    """一段专科信息的「信息量」：非空字段个数。用于同科室去重时择优。"""
    weight = 0
    if str(section.get("summary") or "").strip():
        weight += 1
    weight += len(_trim(section.get("directions")))
    weight += len(_trim(section.get("exams")))
    return weight


def _trim(values: Any) -> list[str]:
    """取前 N 项，去掉空值与占位语。

    P1-E1：原先只去空值，于是模型照抄提示词描述时
    （`directions: ['可能涉及的疾病方向']`、`exams: ['建议检查方']`）
    会**原样印进第三节**。第三节是"原样搬运专科话术"，一旦搬进描述性文字
    用户就会看到「可能方向：- 可能涉及的疾病方向」这种空话。
    这里复用 `_is_placeholder_text`，与 `_clean_list_values` 同一口径。
    """
    items = [
        str(v).strip()
        for v in (values or [])
        if str(v).strip() and not _is_placeholder_text(str(v).strip())
    ]
    return items[:MAX_ITEMS_PER_SECTION]


__all__ = [
    "MAX_ITEMS_PER_SECTION",
    "MEDICATION_NOTICE",
    "is_medication_question",
    "is_placeholder_text",
    "render_markdown",
    "render_sections",
    "risk_advice",
    "risk_badge",
]
