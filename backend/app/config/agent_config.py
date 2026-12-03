"""Agent 声明式配置（对应完善程序文档第 49、50 节）。

职责边界：只描述「系统里有哪些专科能力」，不实例化任何 Agent。
`app/agents/registry.py` 读取本文件构造 Agent Registry。

为什么把专科元数据抽到这里
--------------------------
第 50 节要求 Main Agent 能根据 Registry 获得「当前系统有哪些专业能力」，
第 73 节原则十要求新增科室时「注册 Skill → 暴露 MCP Tool → Main Agent 自动发现」，
而不是修改整个系统。若这些元数据散落在各 Specialist 类里，
Registry 就无法在**不导入专科实现**的前提下回答「有哪些能力」。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpecialtySpec:
    """一个专科能力的声明（第 50 节 Registry 维护的字段）。"""

    key: str
    """稳定标识，同时用作 MCP Tool 名后缀、Prompt 目录名、路由返回值。"""

    name: str
    """中文名，用于前端状态展示与最终回答。"""

    domain: str
    """专业领域描述，供主 Agent 做路由判断时参考。"""

    capabilities: tuple[str, ...]
    """该专科覆盖的症状范围（第 21-24 节各专科「职责」）。"""

    focus_questions: tuple[str, ...]
    """该专科需要重点追问的信息（第 22/24 节「重点关注」）。"""

    supports_image: bool
    """是否支持图片输入（第 50 节 Registry 字段）。"""

    mcp_tool: str
    """暴露给 MCP 的工具名。"""

    prompt_id: str
    """专科 Prompt 的 id（第 33 节 Prompt 版本管理）。"""

    keywords: tuple[str, ...]
    """路由兜底用的症状关键词。LLM 路由失败时按此做规则匹配。"""

    subtypes: tuple[str, ...] = ()
    """该专科内部的细粒度分类（第 16 节的扩展位）。

    只有合并而来的「五官科」使用：值为 `("eye", "ent")`。
    存在的意义是——系统为了消除「同一主诉被拆到两个 Agent」的内耗而把眼科与
    耳鼻喉科并成了一个 Agent，但**细粒度的来源信息不能丢**：后续统计
    「五官科里眼科类主诉占多少」「耳鼻喉类占多少」、回溯模型当时的判断依据，
    都要靠它。未合并的专科保持空元组。
    """

    agent_key: str = ""
    """本条目最终归属的 Agent key；**空串表示就是自己**（未合并的专科）。

    只有「路由呈现层」（`ROUTING_CATALOG`）里的条目会用到它：为了让路由模型
    看到的目录与它训练时的四值标签空间一致，已合并的眼科/耳鼻喉科作为两条
    独立条目留在目录里，再用本字段指回同一个 `ent_eye`。
    """

    @property
    def target(self) -> str:
        """本条目最终派发到哪个 Agent（未合并时即自身 key）。"""
        return self.agent_key or self.key


# 第一阶段四个专科（第 17 节）。新增科室只需在下面的元组里追加一项 +
# 增加对应 Prompt 目录 + 实现一个 BaseSpecialistAgent 子类。
SPECIALTIES: tuple[SpecialtySpec, ...] = (
    SpecialtySpec(
        key="dermatology",
        name="皮肤科",
        domain="皮肤及附属器疾病",
        capabilities=(
            "红疹", "丘疹", "斑块", "瘙痒", "脱皮", "水疱",
            "色素变化", "局部肿胀", "皮肤破损", "皮肤感染",
        ),
        focus_questions=("皮疹出现时间", "是否有诱因接触", "是否伴瘙痒或疼痛", "是否扩散"),
        supports_image=True,
        mcp_tool="analyze_dermatology",
        prompt_id="specialist.dermatology",
        keywords=(
            "皮疹", "红疹", "疹子", "皮肤", "痒", "瘙痒", "脱皮", "水疱", "斑",
            "疙瘩", "痘", "湿疹", "荨麻疹", "癣", "疣", "痣", "色斑",
        ),
    ),
    SpecialtySpec(
        key="orthopedics",
        name="骨科",
        domain="骨骼、关节、肌肉与运动系统疾病",
        capabilities=(
            "关节疼痛", "肌肉疼痛", "骨骼疼痛", "外伤", "扭伤",
            "肿胀", "活动受限", "腰背痛", "肩颈疼痛", "四肢疼痛",
        ),
        focus_questions=(
            "是否有明确外伤", "疼痛具体位置", "持续时间",
            "活动是否受限", "是否有明显畸形", "是否伴麻木或肢体无力",
        ),
        supports_image=True,
        mcp_tool="analyze_orthopedics",
        prompt_id="specialist.orthopedics",
        keywords=(
            "关节", "骨头", "骨", "膝盖", "脚踝", "手腕", "肩膀", "颈椎", "腰椎",
            "腰疼", "腰痛", "扭伤", "摔伤", "骨折", "肌肉", "拉伤", "活动受限", "腿疼", "胳膊疼",
        ),
    ),
    SpecialtySpec(
        key="ent_eye",
        name="五官科",
        domain="眼、耳、鼻、咽喉疾病（由原眼科 + 耳鼻喉科合并，2026-09-28）",
        capabilities=(
            # ---- 眼部（原 ophthalmology，能力零删减）----
            "眼红", "眼痒", "眼痛", "流泪", "眼部分泌物",
            "视物模糊", "眼睑肿胀", "异物感", "视力变化",
            # ---- 耳鼻咽喉（原 ent，能力零删减）----
            "耳痛", "耳鸣", "听力变化", "耳部分泌物",
            "鼻塞", "流鼻涕", "鼻出血", "嗅觉变化",
            "咽痛", "声音嘶哑", "吞咽不适", "咽喉异物感",
        ),
        focus_questions=(
            # 原眼科与耳鼻喉科 focus 的并集，两侧都不删
            "视力是否下降", "是否伴眼痛", "是否有外伤或异物", "是否单眼",
            "症状持续多久", "是否伴发热", "是否影响吞咽或呼吸", "是否单侧",
        ),
        # 原眼科 supports_image=True、耳鼻喉科为 False。合并后取 True：
        # 不因为合并而削弱眼部图片能力（图片主要适用于眼部表征）。
        supports_image=True,
        mcp_tool="analyze_ent_eye",
        prompt_id="specialist.ent_eye",
        keywords=(
            # ---- 眼部（原 ophthalmology，逐条保留）----
            "眼睛", "眼红", "眼痒", "眼痛", "流泪", "眼屎", "分泌物", "视力",
            "看不清", "视物模糊", "眼睑", "眼皮", "结膜", "角膜", "麦粒肿", "针眼", "异物感",
            # ---- 耳鼻咽喉（原 ent，逐条保留）----
            "耳朵", "耳痛", "耳鸣", "听力", "中耳", "鼻塞", "鼻涕", "鼻炎", "鼻窦",
            "鼻出血", "流鼻血", "嗓子", "咽痛", "喉咙", "扁桃体", "声音嘶哑", "吞咽", "打鼾",
        ),
        # 细粒度来源保留：合并后仍可统计「眼科类 vs 耳鼻喉类」
        subtypes=("eye", "ent"),
    ),
)

SPECIALTY_BY_KEY: dict[str, SpecialtySpec] = {spec.key: spec for spec in SPECIALTIES}
SPECIALTY_BY_TOOL: dict[str, SpecialtySpec] = {spec.mcp_tool: spec for spec in SPECIALTIES}


#: 喂给**路由模型**的专科目录（呈现层），与 `SPECIALTIES`（Agent 注册层）解耦。
#:
#: 为什么必须单独有这一层（2026-09-28 五官科合并的实测发现，证据见
#: `E:\smart_hospital\tools\acceptance\ab_catalog_shape.json`）：
#:
#:   把 Agent 合并成 3 个之后，如果**顺便**把目录也渲染成 3 条（眼科与耳鼻喉
#:   合成一条 `ent_eye`（五官科）），路由模型的行为会明显退化。同一台机器、
#:   同一份 Q4 权重、temperature=0、每例重复 2 次：
#:
#:     「眼睛红痒三天，视力下降」 4 条目录 → ['眼科']         ；3 条目录 → ['耳鼻喉科','眼科']
#:     「耳朵疼耳鸣两天」         4 条目录 → ['骨科','眼科']  ；3 条目录 → ['骨科','皮肤科']
#:
#:   后者是**用户可见的退化**：模型不再撞上「眼科」，于是这一轮五官科 Agent
#:   完全收不到该患者（合并前它至少能被「眼科」带到）。原因很直白——routing
#:   是在四值标签空间上训练的，目录一旦与训练分布不一致，选择就退化成猜。
#:
#:   ⇒ 结论：**合并只应发生在派发层，不该改路由模型看到的目录。**
#:   本常量提供的就是「训练时的那份目录」；两个已合并条目通过 `agent_key`
#:   指回同一个 `ent_eye`。它**只**用于 `MainAgent.route()` 渲染目录块；
#:   MCP `list_specialties`、前端、Trace 仍按 `SPECIALTIES` 展示真实的三专科。
#:
#: ⚠ 这里的 `ent` / `ophthalmology` 两条是**呈现条目，不是 Agent**：
#:   它们没有可调用的 Prompt 与 MCP 工具（故对应字段留空），不要拿它们的 key
#:   去 `registry.get_agent()`。`SPECIALTY_BY_KEY` / `SPECIALTY_BY_TOOL` 也
#:   只由 `SPECIALTIES` 构建，不受影响。
ROUTING_CATALOG: tuple[SpecialtySpec, ...] = (
    SPECIALTY_BY_KEY["dermatology"],
    SPECIALTY_BY_KEY["orthopedics"],
    SpecialtySpec(
        key="ent",
        name="耳鼻喉科",
        domain="耳、鼻、咽喉疾病",
        capabilities=(
            "耳痛", "耳鸣", "听力变化", "耳部分泌物",
            "鼻塞", "流鼻涕", "鼻出血", "嗅觉变化",
            "咽痛", "声音嘶哑", "吞咽不适", "咽喉异物感",
        ),
        focus_questions=("症状持续多久", "是否伴发热", "是否影响吞咽或呼吸", "是否单侧"),
        supports_image=False,
        mcp_tool="",
        prompt_id="",
        keywords=(),
        agent_key="ent_eye",
    ),
    SpecialtySpec(
        key="ophthalmology",
        name="眼科",
        domain="眼部疾病与视功能异常",
        capabilities=(
            "眼红", "眼痒", "眼痛", "流泪", "眼部分泌物",
            "视物模糊", "眼睑肿胀", "异物感", "视力变化",
        ),
        focus_questions=("视力是否下降", "是否伴眼痛", "是否有外伤或异物", "是否单眼"),
        supports_image=True,
        mcp_tool="",
        prompt_id="",
        keywords=(),
        agent_key="ent_eye",
    ),
)


def routing_catalog_for(agent_keys: Iterable[str]) -> tuple[SpecialtySpec, ...]:
    """取 `agent_keys` 对应的路由目录条目，保持 `ROUTING_CATALOG` 的声明顺序。

    `route(available=...)` 用它把「本轮允许派发的 Agent」翻译成「模型看到的目录」。
    """
    wanted = set(agent_keys)
    return tuple(entry for entry in ROUTING_CATALOG if entry.target in wanted)


def spec_target(spec: Any) -> str:
    """条目最终归属的 Agent key（供目录块标注「本会话已分析过」）。"""
    return getattr(spec, "target", None) or spec.key

#: 路由节点 grammar 允许模型输出的科室枚举值（**中文名**）。
#:
#: ⚠ 这是**模型面标签空间**，与 `SPECIALTIES`（系统 Agent 名单）是两件事。
#: 自 2026-09-28 的「五官科合并」起，二者不再相等——这不是疏漏，是刻意的：
#:
#:   微调 7B 的 routing 任务（10802 条）训练时，枚举值取自本常量的**中文四值**
#:   （见 `fine_tuning/scripts/build_sft_dataset.py:7 / :101 / :123`），
#:   LCMDC 分诊集的上游标签体系本身也是「眼科 / 耳鼻喉科 / 骨科 / 皮肤科」。
#:   若因为合并 Agent 就把这里改成三值，模型路由会立刻掉进分布外，
#:   那等于要求重新训练——而本次改动的前提恰恰是「零重训」。
#:
#:   因此：**模型照旧输出四个细粒度科室名，合并发生在下游映射层**
#:   （见 `ROUTING_LABEL_TO_KEY`）。系统 Agent 名单里才有「五官科」，
#:   但「眼科问题」「耳鼻喉问题」都能被正确识别并送到同一个五官科 Agent，
#:   细粒度分类（subtype: eye / ent）也保留了下来供统计。
#:
#: 为什么用中文而不是英文 key：小模型在纯文本分诊时最稳定的输出就是中文科室名
#: （「眼科」「皮肤科」）。英文 key 里「耳鼻喉科」用的是缩写 `ent`，而模型的
#: 训练数据里它对应的是标准英文 `otolaryngology`，两者对不上，模型会犹豫甚至
#: 输出目录外的 key（曾致大量「幻觉 key 被丢弃」的空预测）。
#:
#: 该常量同时是 `schemas/agent_io.py::RoutingDecision._enum_overrides` 里
#: `specialties` 枚举值的事实来源——两处必须一致，评测脚本里有断言兜底。
SPECIALTY_ROUTING_LABELS: tuple[str, ...] = ("眼科", "耳鼻喉科", "骨科", "皮肤科")

#: 路由标签（模型面）→ Agent key（系统面）的映射，即「合并层」。
#:
#: 眼科与耳鼻喉科都指向 `ent_eye`（五官科）——这就是本次合并的全部实现方式：
#: 模型输出不变、Agent 名单收敛、映射发生在这里。下游 `dispatch` 拿到的
#: 永远是 Agent key，因此 `Send` 派发、Prompt 装载、RAG 检索都只需认识三个 key。
ROUTING_LABEL_TO_KEY: dict[str, str] = {
    "眼科": "ent_eye",
    "耳鼻喉科": "ent_eye",
    "骨科": "orthopedics",
    "皮肤科": "dermatology",
}

#: 路由标签 → 细粒度子类（subtype）。仅用于统计与回溯，不参与派发。
#:
#: ⚠ 现状限制（2026-09-28 实测，勿据此做「眼/耳鼻咽喉」口径统计）
#: ---------------------------------------------------------------
#: 本映射是**忠实的**：模型输出什么中文标签，它就记什么。但实测模型对**单侧**主诉
#: 也经常同时吐出两个标签，例如「右侧耳朵疼两天，有点耳鸣」→
#: `{"specialties": ["耳鼻喉科", "眼科"]}`（拦截 provider 层拿到的原样输出，
#: 证据文件 tools/acceptance/probe_raw_text.json）。于是 `subtypes` 普遍是
#: `["ent", "eye"]` 双侧齐全，**无法**区分「这个患者是眼科类主诉还是耳鼻喉类主诉」。
#:
#: 结论：`subtypes` 只能回答「模型这一轮提到了哪些细粒度科室」（回溯模型判断用），
#: 不能回答「五官科里眼科类占多少」。要做后者需要另一套口径（例如按主诉文本分类，
#: 或改提示词让模型只输出真正命中侧）——属于新增功能，未在本轮合并范围内实施。
SPECIALTY_LABEL_SUBTYPES: dict[str, str] = {
    "眼科": "eye",
    "耳鼻喉科": "ent",
}

#: 每个路由标签都必须能落到一个已注册的 Agent 上，且每个 Agent 都必须可达。
#:
#: 这里替代的是旧版
#: `assert set(SPECIALTY_ROUTING_LABELS) == {spec.name for spec in SPECIALTIES}`。
#: 那条断言把「模型面标签」与「Agent 名单」绑死了：合并科室时它会强制把枚举
#: 也改成 3 值，进而让微调模型的路由失效。改成「映射双向完备」才是真正要保证的
#: 性质——既不会把模型锁在目录外的中文名上，也不会出现路由到不存在的 Agent。
_partial_label_map = [
    label for label in SPECIALTY_ROUTING_LABELS if label not in ROUTING_LABEL_TO_KEY
]
assert not _partial_label_map, (
    f"SPECIALTY_ROUTING_LABELS 里的科室名没有对应的 Agent key：{_partial_label_map}"
)
assert set(ROUTING_LABEL_TO_KEY.values()) == {spec.key for spec in SPECIALTIES}, (
    "ROUTING_LABEL_TO_KEY 的目标集合必须与 SPECIALTIES 的 key 集合相等，"
    "否则会出现「路由到不存在的 Agent」或「某个 Agent 永远不可达」。"
    f"映射目标={sorted(set(ROUTING_LABEL_TO_KEY.values()))} "
    f"Agent 名单={sorted(spec.key for spec in SPECIALTIES)}"
)

#: 路由输出 → 专科 key 的一对一别名映射（后处理归一用，第 16 节的双重保障）。
#:
#: 即使 grammar 已经把模型锁在 `SPECIALTY_ROUTING_LABELS` 里，仍要保留这张表——
#: grammar 是「请求」+「硬约束」，但个别实现/模型可能不完整支持 json_schema，
#: 或输出带变体（「耳鼻咽喉科」）、标准英文（`otolaryngology`）、英式拼写
#: （`orthopaedics`）、常见缩写（`derm`/`ortho`）。归一在这里兜底，保证
#: `route()` 返回的永远是稳定的英文 key，下游 dispatch 无需感知这些变体。
SPECIALTY_ALIASES: dict[str, str] = {
    # ---- 中文正名（与 grammar 枚举一致）----
    # ⚠ 眼科 / 耳鼻喉科 现在都指向合并后的 `ent_eye`；与 `ROUTING_LABEL_TO_KEY`
    #   的一致性由下面的断言保证，改一处忘了另一处会直接在 import 期报错。
    "皮肤科": "dermatology",
    "骨科": "orthopedics",
    "耳鼻喉科": "ent_eye",
    "眼科": "ent_eye",
    # 合并后的科室正名（模型若学会输出它，也能正确落地）
    "五官科": "ent_eye",
    # ---- 中文变体 / 历史习惯叫法 ----
    "皮肤性病科": "dermatology",
    "皮科": "dermatology",
    "耳鼻咽喉科": "ent_eye",
    "耳鼻喉": "ent_eye",
    "五官": "ent_eye",
    "眼": "ent_eye",
    # ---- 英文 key（含大小写变体，双保险）----
    "dermatology": "dermatology",
    "Dermatology": "dermatology",
    "DERMATOLOGY": "dermatology",
    "orthopedics": "orthopedics",
    "Orthopedics": "orthopedics",
    "ent": "ent_eye",
    "ENT": "ent_eye",
    "ent_eye": "ent_eye",
    "ENT_EYE": "ent_eye",
    "ophthalmology": "ent_eye",
    "Ophthalmology": "ent_eye",
    # ---- 标准英文全称（幻觉 key 的主要来源）----
    "otolaryngology": "ent_eye",
    "Otorhinolaryngology": "ent_eye",
    "otorhinolaryngology": "ent_eye",
    # ---- 英式拼写 / 常见拼写变体 ----
    "orthopaedics": "orthopedics",
    "orthopaedic": "orthopedics",
    "opthalmology": "ent_eye",  # 常见拼错（少一个 h）
    # ---- 常见缩写 / 英文俗名 ----
    "derm": "dermatology",
    "derma": "dermatology",
    "skin": "dermatology",
    "ortho": "orthopedics",
    "orthopedic": "orthopedics",
    "bone": "orthopedics",
    "ophthal": "ent_eye",
    "eye": "ent_eye",
    "eyes": "ent_eye",
    "eye_ent": "ent_eye",
    "face_sense": "ent_eye",
}

#: 路由标签必须与别名表一致（中文正名这一层）。
#: 两处不一致时，模型输出的中文名会先被 grammar 放行、再被别名表映射到
#: 另一个科室——这类「静默错派」比直接报错难查得多，所以在 import 期拦下。
for _label, _key in ROUTING_LABEL_TO_KEY.items():
    assert SPECIALTY_ALIASES.get(_label) == _key, (
        f"路由标签「{_label}」在 SPECIALTY_ALIASES 里是 "
        f"{SPECIALTY_ALIASES.get(_label)!r}，在 ROUTING_LABEL_TO_KEY 里是 {_key!r}，"
        "两处必须一致。"
    )

#: 粗粒度科室标签 → 展开成的多个专科 key（无法一对一映射的合并标签）。
#:
#: 历史上「五官科」在这里被展开成 `(ophthalmology, ent)`。2026-09-28 合并后，
#: 五官科本身就是一个真实科室（`ent_eye`），已升级为一对一映射并搬进
#: `SPECIALTY_ALIASES`，因此本表清空。
#:
#: 保留这个空表而不是删掉：`normalize_specialty_keys` 的结构不变，
#: 未来若再出现「一个粗标签对应多个科室」的情况（例如引入「内科」），
#: 仍从这里展开，不必改动归一函数的逻辑。
SPECIALTY_MULTI_ALIASES: dict[str, tuple[str, ...]] = {}


def normalize_specialty_keys(value: object) -> list[str]:
    """把模型输出的任意科室写法归一成 key 列表（可能为空）。

    覆盖三类输入：
    - 中文正名 / 变体 / 英文 key / 标准英文 / 拼写变体 / 缩写 → 单个 key
    - 粗粒度合并标签（如「五官科」）→ 展开成多个 key
    - 无法识别 / 空值 → 空列表（由调用方决定丢弃还是兜底）

    这是 `_sanitize_routing` 的归一来源，与 grammar 枚举（中文）构成双重保障：
    模型被 grammar 锁在中文 4 值，若仍漂移出英文/变体，由本函数兜底回 key。
    """
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    if text in SPECIALTY_ALIASES:
        return [SPECIALTY_ALIASES[text]]
    # 忽略大小写兜底：英文变体（Derm/Skin/Ortho…）不必逐字收录，统一按小写匹配。
    # 中文不受 lower() 影响，仍走上面的精确匹配。
    lowered = text.lower()
    if lowered != text and lowered in SPECIALTY_ALIASES:
        return [SPECIALTY_ALIASES[lowered]]
    if text in SPECIALTY_MULTI_ALIASES:
        return list(SPECIALTY_MULTI_ALIASES[text])
    return []


def subtype_of_label(label: object) -> str:
    """路由标签 → 细粒度子类（`eye` / `ent`）；非细粒度标签返回空串。"""
    return SPECIALTY_LABEL_SUBTYPES.get(str(label).strip(), "")


def subtypes_for_labels(raw_labels: Iterable[object]) -> dict[str, list[str]]:
    """模型输出的原始科室名列表 → `{Agent key: [subtype, ...]}`。

    这是「合并但不丢信息」的落地点。举例::

        ["眼科", "耳鼻喉科", "骨科"]
            → {"ent_eye": ["eye", "ent"]}      # 骨科没有 subtype，不出现在结果里

    只对**声明了 subtypes 的专科**产出条目。调用方（主 Agent 的
    `_sanitize_routing`）把它写进 `RoutingDecision.subtypes`，供统计与回溯；
    派发逻辑完全不依赖它，因此它缺失也不会影响一次问诊。

    ⚠ 但它**不能**当「眼/耳鼻咽喉」的统计指标 —— 模型对单侧主诉也常同时给出
    两个标签，于是结果普遍是 `["ent", "eye"]`。详见
    `SPECIALTY_LABEL_SUBTYPES` 上方「现状限制」一节。
    """
    with_subtype = {spec.key for spec in SPECIALTIES if spec.subtypes}
    out: dict[str, list[str]] = {}
    for raw in raw_labels or ():
        sub = subtype_of_label(raw)
        if not sub:
            continue
        for key in normalize_specialty_keys(raw):
            if key not in with_subtype:
                continue
            bucket = out.setdefault(key, [])
            if sub not in bucket:
                bucket.append(sub)
    return out

# 第二阶段（第 71/72 节）预留：出现以下症状但没有任何专科命中时的兜底提示。
UNSUPPORTED_SPECIALTY_HINTS: dict[str, str] = {
    "心内科": "心悸、胸闷、血压异常",
    "神经内科": "头痛、眩晕、肢体麻木",
    "消化内科": "腹痛、腹泻、反酸",
    "呼吸科": "咳嗽、咳痰、气促",
}


def get_specialty(key: str) -> SpecialtySpec | None:
    """按 key 取专科声明。"""
    return SPECIALTY_BY_KEY.get(key)


__all__ = [
    "ROUTING_CATALOG",
    "ROUTING_LABEL_TO_KEY",
    "SPECIALTIES",
    "SPECIALTY_ALIASES",
    "SPECIALTY_BY_KEY",
    "SPECIALTY_BY_TOOL",
    "SPECIALTY_LABEL_SUBTYPES",
    "SPECIALTY_MULTI_ALIASES",
    "SPECIALTY_ROUTING_LABELS",
    "UNSUPPORTED_SPECIALTY_HINTS",
    "SpecialtySpec",
    "get_specialty",
    "normalize_specialty_keys",
    "routing_catalog_for",
    "spec_target",
    "subtype_of_label",
    "subtypes_for_labels",
]
