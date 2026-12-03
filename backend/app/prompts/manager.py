"""Prompt 管理器（对应完善程序文档第 30-33 节）。

职责边界：只负责**加载、组装、渲染、版本追踪**提示词。
不做任何模型调用，也不包含医学知识本身——知识写在 `.md` 模板里。

第 30 节把这条定为「整个项目非常重要的一点」：**Prompt 不能散落在 Agent 实现中**。
因此本模块之外，任何文件都不应出现超过一两行的提示词字面量。

第 31 节的引用链路
------------------
    Agent → Prompt Manager → Prompt Template → 公共 Prompt + 专科 Prompt → 最终模型上下文

第 32 节的四层结构
------------------
    Level 1  System Prompt        定义 Agent 身份
    Level 2  Medical Safety       不得过度诊断、不得虚构检查结果……
    Level 3  Specialist Prompt    当前 Agent 的专科职责
    Level 4  Task Prompt          本次请求的动态上下文

`compose()` 负责拼前三层（静态层），第四层由调用方用 `render()` 填充并追加。
之所以把第四层分出去：静态层可以在进程内缓存，动态层每次都变。

第 33 节的版本管理
------------------
每个模板的 frontmatter 带 `id / version / updated / model / reason`。
`version_of()` 供 Trace 记录「这条结论是哪个 Prompt 版本产生的」（第 55 节），
这是第 33 节要求的「Prompt Engineering → 测试 → 发布 → 回滚」可追踪性的前提。

模板占位符用 `{{name}}` 而不是 `{name}`
--------------------------------------
医疗 Prompt 里大量出现 JSON 示例，若用 `str.format` 会因 `{` 报 KeyError。
`{{name}}` 与 JSON 大括号不冲突，且一眼能看出是占位符。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from app.logging_config import get_logger

logger = get_logger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent

#: `{{name}}` 形式的占位符
_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")

#: frontmatter 分隔线
_FRONTMATTER_FENCE = "---"

#: 模板中「静态角色说明」与「本次病例数据」的分界标记。
#:
#: 有它才能把两者分别放进模型请求的 system 与 user 两条消息：
#:   system —— 角色职责 + 安全策略 + 输出规范（同一次部署内固定，可被缓存）
#:   user   —— 本次的症状、图片观察、主诉（每次都变，来自用户输入）
#: 把用户输入留在 user 里、不要混进 system，是任何多租户/可注入场景的基本卫生习惯。
CONTEXT_MARKER = "<!-- context -->"


class PromptNotFoundError(KeyError):
    """请求的 Prompt id 不存在。"""


class PromptRenderError(ValueError):
    """模板渲染失败（缺少必需变量）。"""


@dataclass(frozen=True)
class PromptTemplate:
    """一个带版本元信息的提示词模板（第 33 节）。"""

    id: str
    """形如 `specialist.dermatology`，与文件路径一一对应。"""

    version: str
    """版本号，进 Trace（第 55 节）。"""

    updated: str
    """最后修改日期。"""

    model: str
    """适用模型（第 33 节要求记录「适用模型」）。"""

    reason: str
    """修改原因（第 33 节要求记录「修改原因」）。"""

    body: str
    """模板正文（不含 frontmatter）。"""

    path: Path
    """来源文件，便于报错时定位。"""

    placeholders: tuple[str, ...] = field(default_factory=tuple)
    """模板中出现的占位符，供校验与调试。"""


def _parse_frontmatter(text: str, path: Path) -> tuple[dict[str, str], str]:
    """拆出 frontmatter 与正文。

    刻意不引入 PyYAML：模板元信息只有扁平的 `key: value`，
    为此增加一个依赖（以及它在 Windows 上的构建不确定性）不划算。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != _FRONTMATTER_FENCE:
        raise ValueError(
            f"Prompt 模板缺少 frontmatter：{path}\n"
            f"文件必须以 `{_FRONTMATTER_FENCE}` 开头，"
            f"并在其中声明 id / version / updated。"
        )

    meta: dict[str, str] = {}
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == _FRONTMATTER_FENCE:
            body = "\n".join(lines[index + 1 :]).strip()
            return meta, body
        if not line.strip() or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()

    raise ValueError(f"Prompt 模板的 frontmatter 没有结束分隔线：{path}")


def _load_template(path: Path, prompt_id: str) -> PromptTemplate:
    """从文件加载一个模板。"""
    text = path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(text, path)

    missing = [key for key in ("id", "version", "updated") if not meta.get(key)]
    if missing:
        raise ValueError(
            f"Prompt 模板 {path} 的 frontmatter 缺少字段：{', '.join(missing)}"
        )

    declared_id = meta["id"]
    if declared_id != prompt_id:
        raise ValueError(
            f"Prompt 模板 {path} 声明的 id='{declared_id}' 与路径推导出的 "
            f"'{prompt_id}' 不一致。两者必须一致，否则 Trace 里记录的版本无法定位到文件。"
        )

    placeholders = tuple(dict.fromkeys(_PLACEHOLDER.findall(body)))
    return PromptTemplate(
        id=declared_id,
        version=meta["version"],
        updated=meta.get("updated", ""),
        model=meta.get("model", ""),
        reason=meta.get("reason", ""),
        body=body,
        path=path,
        placeholders=placeholders,
    )


class PromptManager:
    """Prompt 加载与组装（第 31 节）。

    实例是无状态的（模板缓存是类级），可以安全地跨请求共享。
    """

    def __init__(self, root: Path = PROMPTS_DIR) -> None:
        self._root = root
        self._cache: dict[str, PromptTemplate] = {}

    # ---- 路径与查找 ----

    def _path_for(self, prompt_id: str) -> Path:
        """把 `specialist.dermatology` 映射到 `specialist/dermatology.md`。"""
        relative = prompt_id.replace(".", "/") + ".md"
        return self._root / relative

    def get(self, prompt_id: str) -> PromptTemplate:
        """按 id 取模板（带缓存）。

        Raises:
            PromptNotFoundError: 文件不存在。
        """
        cached = self._cache.get(prompt_id)
        if cached is not None:
            return cached

        path = self._path_for(prompt_id)
        if not path.is_file():
            raise PromptNotFoundError(
                f"找不到 Prompt：{prompt_id}（期望文件 {path}）"
            )

        template = _load_template(path, prompt_id)
        self._cache[prompt_id] = template
        return template

    def exists(self, prompt_id: str) -> bool:
        """模板是否存在。"""
        return self._path_for(prompt_id).is_file()

    def list_prompts(self) -> list[PromptTemplate]:
        """列出全部模板（管理后台 Prompt 管理用，第 67 节）。"""
        found: list[PromptTemplate] = []
        for path in sorted(self._root.rglob("*.md")):
            if path.name.startswith("_"):
                continue
            relative = path.relative_to(self._root).with_suffix("")
            prompt_id = ".".join(relative.parts)
            try:
                found.append(self.get(prompt_id))
            except (PromptNotFoundError, ValueError) as exc:
                logger.warning("跳过无法加载的 Prompt | %s | %s", prompt_id, exc)
        return found

    # ---- 渲染与组装 ----

    def render(self, prompt_id: str, **variables: object) -> str:
        """渲染模板并替换 `{{var}}` 占位符。

        Raises:
            PromptRenderError: 模板需要但调用方没提供的变量。
        """
        template = self.get(prompt_id)
        required = set(template.placeholders)
        provided = set(variables)
        missing = required - provided
        if missing:
            raise PromptRenderError(
                f"渲染 Prompt {prompt_id} 缺少变量：{', '.join(sorted(missing))}"
            )

        def substitute(match: re.Match[str]) -> str:
            value = variables[match.group(1)]
            return "" if value is None else str(value)

        return _PLACEHOLDER.sub(substitute, template.body).strip()

    def compose(self, *prompt_ids: str) -> str:
        """按顺序拼接多个模板的正文（第 32 节的分层组装）。

        顺序即层级：System → Safety → Specialist。
        用 `---` 分隔，让模型能分清层边界。
        """
        blocks = [self.get(pid).body for pid in prompt_ids]
        return "\n\n---\n\n".join(block for block in blocks if block).strip()

    def compose_and_render(self, prompt_ids: list[str], **variables: object) -> str:
        """先拼接再整体渲染。

        供「某一层本身带占位符」的场景使用（例如专科 Prompt 要嵌入专科名）。
        """
        joined = "\n\n---\n\n".join(
            self.get(pid).body for pid in prompt_ids if self.exists(pid)
        )
        # 只替换当前拼接结果里确实出现的占位符，避免要求调用方提供无关变量
        present = set(_PLACEHOLDER.findall(joined))

        def substitute(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in variables:
                raise PromptRenderError(f"渲染时缺少变量：{name}")
            value = variables[name]
            return "" if value is None else str(value)

        return _PLACEHOLDER.sub(substitute, joined).strip()

    def split_context(self, prompt_id: str) -> tuple[str, str]:
        """把模板拆成（静态角色说明, 上下文模板）。

        上下文模板**保留原样的 `{{placeholder}}`**，由调用方用 `render_text()`
        填上本次的实际数据后再作为 user 消息发出。

        模板里没有 `CONTEXT_MARKER` 时，第二项为空串——
        表示这个模板没有动态部分，整体当作静态说明使用。
        """
        body = self.get(prompt_id).body
        if CONTEXT_MARKER not in body:
            return body, ""
        static, _, context = body.partition(CONTEXT_MARKER)
        return static.strip(), context.strip()

    @staticmethod
    def render_text(template: str, **variables: object) -> str:
        """渲染一段含 `{{var}}` 的文本。

        与 `render()` 的区别：不校验变量是否齐全（模板是调用方传进来的字符串，
        缺哪个就在错误的时机报错，而不是在这里静默替换）。缺变量会抛
        `PromptRenderError`，与 `compose_and_render` 的行为一致。
        """
        def substitute(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in variables:
                raise PromptRenderError(f"渲染上下文模板时缺少变量：{name}")
            value = variables[name]
            return "" if value is None else str(value)

        return _PLACEHOLDER.sub(substitute, template).strip()

    # ---- 版本追踪（第 33、55 节）----

    def version_of(self, prompt_id: str) -> str:
        """取模板版本号，写入 Trace。模板不存在时返回空串而不抛错。

        刻意不抛错：版本追踪是观测手段，不应因为它导致问诊失败。
        """
        try:
            return self.get(prompt_id).version
        except (PromptNotFoundError, ValueError):
            return ""

    def versions_of(self, prompt_ids: list[str]) -> dict[str, str]:
        """批量取版本号，供 Trace 记录一次请求用到的全部 Prompt 版本。"""
        return {pid: self.version_of(pid) for pid in prompt_ids}


@lru_cache(maxsize=1)
def get_prompt_manager() -> PromptManager:
    """返回全局 Prompt 管理器（进程内单例）。"""
    manager = PromptManager()
    templates = manager.list_prompts()
    logger.info(
        "Prompt 层就绪 | 模板数=%d | 目录=%s",
        len(templates),
        PROMPTS_DIR,
    )
    return manager


def reset_prompt_manager() -> None:
    """清空单例与缓存，供模板热更新与测试使用。"""
    get_prompt_manager.cache_clear()


__all__ = [
    "PROMPTS_DIR",
    "PromptManager",
    "PromptNotFoundError",
    "PromptRenderError",
    "PromptTemplate",
    "get_prompt_manager",
    "reset_prompt_manager",
]
