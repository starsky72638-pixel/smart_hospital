"""模型抽象层（对应完善程序文档第 34 节 Model Gateway 的「提供商适配」一层）。

职责边界：只定义**接口与数据结构**，不包含任何具体厂商 SDK。

文档第 34 节要求模型层由「模型角色 → 模型提供商 → 具体模型」三层组成，
并且**业务代码不应该知道用的是哪家模型**。本文件就是那条边界：
Agent 节点只依赖 `ChatModel` 接口，换厂商时只改 `providers.py`。

第 73 节原则十「可扩展」在此的体现：新增一家厂商 = 新增一个 `ChatModel` 子类，
`graph/`、`agents/`、`services/` 一行都不用动。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ModelRole(str, Enum):
    """模型角色（第 35、36 节）。

    文档把模型按**用途**分成两类而不是按厂商分：
      MAIN       —— 主 Agent 使用，必须支持多模态（要读患处照片与检查报告）
      SPECIALIST —— 专科子 Agent 使用，纯文本模型即可，成本更低
    """

    MAIN = "main"
    SPECIALIST = "specialist"


@dataclass(frozen=True)
class ModelRequest:
    """一次模型调用请求。

    刻意做成厂商无关的中间表示：`ChatModel` 实现负责把它翻译成各家 SDK 的格式。
    """

    system: str
    """系统提示词（第 32 节的 System + Safety 层已由 PromptManager 拼好）。"""

    user: str
    """用户消息正文。"""

    images: tuple[str, ...] = ()
    """图片，元素为 data URL（`data:image/jpeg;base64,...`）。

    第 44 节要求文件走引用传递，但**模型这一层必须拿到像素**，
    所以这里是唯一出现 base64 载荷的地方，其余各层只传 `file_id`。
    """

    json_mode: bool = False
    """是否要求模型输出 JSON 对象（用于各节点的结构化输出）。"""

    json_schema: dict[str, Any] | None = None
    """JSON Schema（type/properties/required）。

    用于 Ollama 的 grammar 硬约束（response_format=json_schema），在解码层面
    锁死字段名——`json_object` 只保证「输出合法 JSON」但不约束字段，小模型
    （3b）会漂移成它训练数据里的 ReAct 风格（action/answer），而 grammar
    无论 prompt 长短都能锁住字段。None 表示走普通 json_object 弱约束。
    """

    task: str = ""
    """节点标识（如 `risk_analysis`、`specialist.dermatology`）。

    只用于日志与 mock 分发，**不会**进入提示词。
    """

    temperature: float | None = None
    """覆盖默认温度。None 表示用提供商配置里的默认值。"""

    max_tokens: int | None = None
    """输出长度上限。None 表示不限制。"""

    metadata: dict[str, Any] = field(default_factory=dict)
    """附加信息，**绝不进入提示词**。

    真实提供商只用它做日志（session_id / trace_id / 专科名等）；
    `MockModel` 会额外读取其中的若干 key（`user_text` / `file_ids` /
    `specialty_names` / `risk_level`）来生成形状正确的占位内容——
    这是 mock 能覆盖每个节点 schema 的唯一途径，因为 mock 无法理解提示词。
    """


@dataclass(frozen=True)
class ModelReply:
    """一次模型调用的返回。"""

    text: str
    model: str
    role: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    attempts: int = 1
    """实际尝试次数（含重试）。第 63 节的失败重试在这里被观测到。"""

    @property
    def total_tokens(self) -> int:
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


class ModelError(RuntimeError):
    """模型调用相关错误的统一异常类型。

    所有厂商 SDK 的异常都必须被翻译成本异常再抛出，
    这样上层（第 63 节失败处理）只需要捕获一种类型。

    Attributes:
        retryable: 该错误是否值得重试。传输层错误（连接/超时/限流/未知）为
            True；永久性错误（鉴权失败、参数被拒）为 False——后者重试只会
            白白消耗退避时间。默认 True 以保持既有 `ModelError("...")`
            调用向后兼容。
    """

    def __init__(self, message: str = "", *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class ModelTimeoutError(ModelError):
    """模型调用**超时**（区别于其它可重试错误）。

    为什么需要单独一个类型（2026-10-01）：重试阶梯的既定用途是
    「输出超长被截断」时抬 `max_tokens` 让它能逃逸。但 `ModelGateway`
    原先只判断 `retryable`，于是**超时也会把上限往上抬**——在本地慢解码
    （实测劣化态 1.95 tok/s）上这是**反向优化**：预算越大越不可能在固定
    超时内跑完，而且客户端超时后 llama-server 并不会立刻中断在跑的生成
    （上游 ggml-org/llama.cpp#11414：cancel 只被打印，生成继续到自然结束），
    被抬高的上限会**直接拉长槽位被占用的时长**，进而拖长后续请求的排队。
    所以超时必须能被识别出来，且**不参与**阶梯抬升。

    仍然是 `retryable=True`——超时值得重试，只是不该加大输出预算。
    """


class ChatModel(ABC):
    """模型统一接口。

    一个实现同时承担文本与多模态两种调用：是否有图片由 `ModelRequest.images`
    决定，而不是由两个不同的接口决定——这样主 Agent 与专科 Agent
    可以共用同一套调用代码。
    """

    #: 供日志与 Trace 使用的模型名（第 55 节）。
    model_name: str = "unknown"

    #: 单次调用最多重试几次（第 63 节）。
    max_retries: int = 0

    @abstractmethod
    async def acomplete(self, request: ModelRequest) -> ModelReply:
        """执行一次模型调用。

        Raises:
            ModelError: 网络、鉴权、限流、超时等任何调用失败。
        """

    async def aclose(self) -> None:
        """释放底层连接资源。默认无操作，需要时由子类覆盖。"""

    def describe(self) -> dict[str, Any]:
        """自描述信息，供 `/api/health` 展示当前生效的模型。"""
        return {"model": self.model_name, "provider": type(self).__name__}


__all__ = [
    "ChatModel",
    "ModelError",
    "ModelReply",
    "ModelRequest",
    "ModelRole",
]
