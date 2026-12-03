"""Agent 抽象层（对应完善程序文档第 18 节「子 Agent 抽象层」）。

职责边界：定义**所有 Agent 必须具备的能力**——取模型、组装 Prompt、
调用、记录可观测信息。不含任何专科知识，也不含任何 MCP 协议细节。

第 18 节要求：

```text
Base Specialist Agent
        ├── Dermatology Agent
        ├── Orthopedics Agent
        ├── ENT Agent
        └── Ophthalmology Agent
```

本项目的实现方式
----------------
"一个 `SpecialistAgent` 类 + 四份专科配置" 而不是 "四个子类"。

原因：第 30 节把「专科知识全部写在 Prompt 模板里」定为硬要求，
第 32 节的 Level 3 Specialist Prompt 就是「当前 Agent 的专科职责」。
本文档第 21-24 节列出的皮肤科/骨科/耳鼻喉/眼科职责差异，
已经 100% 落在 `prompts/specialist/*.md` 里了。
再写四个只有类名不同的子类，只会制造「同一个知识点有两个来源」的风险——
改 Prompt 忘了改子类，或反过来。第 73 节原则三要的是**统一抽象接口**，
而统一恰恰意味着差异应该集中到配置与 Prompt，而不是复制到类型层次里。

新增科室因此只需两步：`config/agent_config.py` 加一条 `SpecialtySpec`，
`prompts/specialist/<key>.md` 加一份模板。第 26 节说的「Main Agent 不需要大规模修改」
由此得到保证——Main Agent 根本不知道有哪些专科。

⚠ 与上图的差异（2026-09-28 五官科合并）：上图是第 18 节的**原文引用**，保留不改；
但项目当前的专科配置是**三份**而非四份——ENT Agent 与 Ophthalmology Agent
已合并为 `ent_eye`（五官科），见 `config/agent_config.py::SPECIALTIES`。
注意上图的形状本身仍然成立：**路由模型面**依旧是眼科/耳鼻喉科/骨科/皮肤科四值，
合并只发生在派发层（`ROUTING_LABEL_TO_KEY`）与 Prompt 装载层。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.logging_config import get_logger
from app.models import ModelGateway, ModelRole, get_gateway
from app.prompts import PromptManager, get_prompt_manager

logger = get_logger(__name__)


@dataclass(frozen=True)
class AgentUsage:
    """一次 Agent 调用的可观测信息（第 55 节 Trace）。

    刻意不放进 Agent 的输出契约里：`SpecialistResult` 是给主 Agent 看的数据，
    而这里是给运维与审计看的元信息，两者的消费者不同。
    """

    agent_key: str
    model: str = ""
    role: str = ""
    prompt_versions: dict[str, str] = field(default_factory=dict)
    latency_ms: int = 0
    attempts: int = 1
    status: str = "ok"
    error: str = ""


class BaseAgent(ABC):
    """所有 Agent 的公共生命周期。

    子类只需要实现 `run()`；取模型、取 Prompt、记录版本与耗时都在基类统一处理，
    这样每个 Agent 的日志字段与 Trace 结构必然一致（第 55 节）。
    """

    #: 全局唯一标识，如 `specialist.dermatology`。进日志与 Trace。
    key: str = ""

    #: 面向用户的中文名。
    name: str = ""

    def __init__(
        self,
        *,
        gateway: ModelGateway | None = None,
        prompts: PromptManager | None = None,
    ) -> None:
        self.gateway = gateway or get_gateway()
        self.prompts = prompts or get_prompt_manager()

    @property
    @abstractmethod
    def prompt_ids(self) -> tuple[str, ...]:
        """本 Agent 用到的全部 Prompt id，用于把版本号写进 Trace（第 55 节）。"""

    @property
    def prompt_versions(self) -> dict[str, str]:
        """Prompt id → 版本号。模板缺失时值为空串而不是抛错。"""
        return self.prompts.versions_of(list(self.prompt_ids))

    @property
    def model_role(self) -> ModelRole:
        """本 Agent 使用的模型角色（第 35/36 节）。"""
        return ModelRole.MAIN

    # 刻意不在这里定义抽象的 `run()`：各 Agent 的入口签名不同
    # （专科是 `analyze(SpecialistRequest) -> SpecialistResult`，
    # 主 Agent 的节点各有各的入参），强行统一成一个 `**kwargs` 只会
    # 把类型信息丢掉，而调用方本来就通过注册表拿到具体类型。
    # 抽象方法只留真正对所有 Agent 都成立的 `prompt_ids`。

    def describe(self) -> dict[str, Any]:
        """能力自描述，供 MCP 能力发现与 `/api/health` 使用（第 27、50 节）。"""
        return {
            "key": self.key,
            "name": self.name,
            "role": self.model_role.value,
            "prompts": self.prompt_versions,
        }

    def _log_call(self, usage: AgentUsage) -> None:
        logger.info(
            "Agent 调用完成 | %s | 状态=%s | 模型=%s | 耗时=%dms | 尝试=%d | prompt=%s",
            usage.agent_key,
            usage.status,
            usage.model or "-",
            usage.latency_ms,
            usage.attempts,
            usage.prompt_versions,
        )
        if usage.error:
            logger.warning("Agent 调用异常 | %s | %s", usage.agent_key, usage.error)


class AgentTimer:
    """统计耗时的极简上下文管理器。"""

    def __init__(self) -> None:
        self.elapsed_ms = 0

    def __enter__(self) -> "AgentTimer":
        self._started = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.elapsed_ms = int((time.perf_counter() - self._started) * 1000)


__all__ = [
    "AgentTimer",
    "AgentUsage",
    "BaseAgent",
]
