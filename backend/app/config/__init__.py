"""配置中心（对应完善程序文档第 49 节）。

文档第 49 节要求「所有 Agent 不应该把配置写死」，并把配置分为：
模型配置 / Prompt 配置 / MCP 配置 / Agent 配置 / 风险规则配置 / 文件配置 / 数据库配置。

本包是**全项目唯一读取环境变量的地方**（`os.getenv` 不得散落到其他模块）。
拆分为：

    config/__init__.py      本文件：Settings 与路径常量
    config/risk_rules.json  风险规则数据（第 49 节「风险规则配置」）
    config/risk_rules.py    风险规则加载器
    config/agent_config.py  Agent Registry 的声明式配置（第 50 节）

为什么把原先的 config.py 改成包
--------------------------------
第 49 节要求配置分域管理；单文件在加入 MySQL / MCP / 模型角色 / 存储路径后会失控。
包化后 `from app.config import settings` 保持不变，旧调用点无需改动。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# backend/app/config/__init__.py -> backend/app -> backend -> 项目根
CONFIG_DIR = Path(__file__).resolve().parent
APP_DIR = CONFIG_DIR.parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent

ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)

# 应用标识
APP_NAME = "smart-hospital"
APP_TITLE = "智慧医院 · 多模态智能分诊系统"
APP_VERSION = "0.2.0"


def _env(name: str, default: str = "") -> str:
    """读取环境变量并去除首尾空白。"""
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_opt_int(name: str) -> int | None:
    """读取**可选**整数：未定义或空串 ⇒ None。

    与 `_env_int` 的关键区别：这里的 None 是一个**有意义的取值**
    （语义 = 「不下发该参数，保持后端默认」），不能被兜底值覆盖。
    因此不能复用 `_env_int`——它的 default 是有值的兜底。

    空串与未定义都视为「不下发」，因为本项目的回滚习惯就是「注释掉该行」。
    非空但非整数 ⇒ 直接抛错：静默吞掉一个写错的种子，会让实验记录与
    实际行为不一致（本仓已有过「静默死键」的教训，改配置错必须响亮）。
    """
    raw = _env(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"环境变量 {name}={raw!r} 不是整数。留空表示不下发该参数，"
            f"若要下发必须给整数。"
        ) from exc


def _env_opt_bool(name: str) -> bool | None:
    """读取**可选**布尔：未定义或空串 ⇒ None（语义 = 不下发）。"""
    raw = _env(name).lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"环境变量 {name}={raw!r} 不是布尔值（可用 1/0/true/false/yes/no/on/off）。"
    )


def _env_int_list(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """读取逗号分隔的正整数列表（如重试输出上限阶梯）。

    与 `_env_int` 的区别在于「未配置」与「显式置空」可区分：
      - 变量**未定义**（`os.getenv` 返回 None）⇒ 用 `default`；
      - 变量**显式设为空串** ⇒ 返回空元组，语义是「关闭该特性」——
        调用方据此退回旧行为（这是本特性的官方回退开关）。
      - 任一分项非法或非正 ⇒ 跳过该项；全部分项非法 ⇒ 返回空元组。
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            continue
        if value > 0:
            out.append(value)
    return tuple(out)


# 供应商预设：换模型时只需要改 MODEL_PROVIDER，无需动 Agent 与 LangGraph 逻辑
PROVIDER_PRESETS = {
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "vision_model": "qwen3.5-omni-flash",
        "text_model": "qwen-plus",
        # Omni 系列专有参数；仅阿里云多模态端点接受
        "send_modalities": True,
        # 阿里云 DashScope 原生支持 response_format 强制 JSON，稳定
        "json_response_format": True,
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "vision_model": "qwen2.5vl:3b",
        "text_model": "qwen2.5vl:3b",
        # 本地显卡 6GB 显存，3b 可完整进显存跑纯 GPU；想切回 7b 改这两行即可
        # Ollama 的 OpenAI 兼容端点不认识 modalities，跳过该参数
        "send_modalities": False,
        # 3b 模型必须靠 response_format 强制 JSON，否则会自由发挥输出自然语言
        # （实测：关掉后眼科输出「好的，我已经整理了…」而非 JSON）。
        "json_response_format": True,
        # 抑制「token 重复死循环」：3b 在低温 + 默认 repeat_penalty(1.1) 下生成
        # 复杂长 JSON 会陷入 repeat limit（实测 temperature=0.3 + 默认 1.1 必死循环，
        # 1.3 仍偶发，1.5 可稳定打破）。此值仅在本地端点预设下透传，
        # 阿里云 qwen 端点不认该参数，故 qwen 预设保持 1.0（不下发）。
        "repeat_penalty": 1.5,
    },
    # ------------------------------------------------------------------
    # llama.cpp 的 llama-server（生产默认引擎，2026-09-28 起）
    # ------------------------------------------------------------------
    # 为什么需要它、而不是直接把 ollama 预设的 base_url 指向 8080：
    #   `providers.py` 用 `settings.model_provider == "ollama"` 作为
    #   「下发 json_schema 硬约束」的开关。若沿用 ollama 这个名字打 llama-server，
    #   配置读起来就是假的（/api/health 会报 provider=ollama，实际却是 llama.cpp），
    #   谁哪天想把名字改诚实一点，就会静默关掉 grammar 约束、放跑枚举锁。
    #   所以这里给 llama-server 一个独立预设，并把 grammar 开关改成集合判断。
    #
    # 关键：下列运行期开关与 ollama 预设**逐项相同**（send_modalities=False、
    # json_response_format=True、repeat_penalty=1.5），因此从 ollama 切到 llamacpp
    # 只改变「请求发往哪个端点」，不改变任何下发参数 —— 已验收的行为不重跑也不会漂。
    "llamacpp": {
        # llama-server 的 OpenAI 兼容端点（脚本 scripts/serve_model.sh 拉起）
        "base_url": "http://127.0.0.1:8080/v1",
        # llama-server 不校验 model 字段（只服务 -m 指定的那一个权重），
        # 这里给的是可读标识；真正生效的仍是 .env 的 MODEL_NAME。
        "vision_model": "qwen2.5vl-sft-7b",
        "text_model": "qwen2.5vl-sft-7b",
        # llama.cpp 端点不认识 modalities（那是 Omni 系列专有参数）
        "send_modalities": False,
        # llama.cpp 原生支持 response_format=json_schema，且**已实测** enum 会被
        # grammar 锁死（越界取值生成不出来）。这是本系统「零幻觉 key」的前提，必须保留。
        "json_response_format": True,
        # 与 ollama 预设保持一致：这是全部验收跑用的值，改它需要重新验收。
        "repeat_penalty": 1.5,
    },
}

#: 哪些供应商的端点支持 `response_format = json_schema`（grammar 硬约束）。
#:
#: 这两个后端分别是 Ollama 与 llama.cpp（llama-server）的 OpenAI 兼容端点，
#: 都**已实测**能把 `enum` 锁死 —— 越界取值在 grammar 层就生成不出来，
#: 这是本系统「模型不会吐出目录外的科室 key」的前提。
#: 阿里云 DashScope 兼容模式不保证支持，故不在集合内（回退 json_object）。
#:
#: 之所以做成集合而不是在 providers.py 里写 `== "ollama"`：换引擎时那个硬编码
#: 比较会**静默**关掉 grammar（不报错、不告警，只是枚举不再被锁），
#: 属于最难发现的一类回归。
GRAMMAR_PROVIDERS: frozenset[str] = frozenset({"ollama", "llamacpp"})


@dataclass(frozen=True)
class ModelRoleSettings:
    """单个模型角色的配置（第 34 节 Model Gateway 的「具体模型」一层）。

    文档第 35/36 节把模型分成两类角色：
      main       —— 主 Agent 使用，必须支持多模态（图片理解）
      specialist —— 专科子 Agent 使用，纯文本模型即可

    两者都允许独立覆盖模型名与超时，未覆盖时回落到全局 MODEL_* 配置。
    """

    name: str
    model: str
    base_url: str
    api_key: str
    timeout: float
    temperature: float
    max_retries: int


@dataclass(frozen=True)
class Settings:
    """运行期配置快照。"""

    # ---- 模型（全局默认）----
    model_provider: str
    send_modalities: bool
    json_response_format: bool
    repeat_penalty: float
    model_max_tokens: int
    #: 重试时逐级提升的输出上限阶梯（仅第 2 次及以后的重试按 attempt 取值）。
    #: 空元组 = 关闭该特性（退回「重试不改变 max_tokens」的旧行为）。
    model_max_tokens_retry_ladder: tuple[int, ...]
    #: 全局默认温度（main/specialist 未单独覆盖时继承它）。单一真实来源。
    temperature: float
    main_model: ModelRoleSettings
    specialist_model: ModelRoleSettings

    # ---- 图片预处理 ----
    # 官方建议：base64 载荷超过 20MB 会导致视觉请求报错；
    # 推荐缩放到约 1344x1344、JPEG 质量 85 后传输。
    max_upload_bytes: int
    max_image_side: int
    jpeg_quality: int

    # ---- 文件服务（第 44 节）----
    data_dir: Path
    max_report_bytes: int
    allowed_report_suffixes: tuple[str, ...]

    # ---- MySQL（第 45 节数据层）----
    mysql_host: str
    mysql_port: int
    mysql_user: str
    mysql_password: str
    mysql_database: str
    mysql_charset: str
    mysql_pool_size: int
    mysql_max_overflow: int
    mysql_pool_recycle: int
    mysql_echo: bool
    mysql_auto_create: bool

    # ---- MCP（第 25-29 节）----
    mcp_transport: str
    mcp_server_name: str
    mcp_call_timeout: float

    # ---- Agent 行为（第 63 节失败处理）----
    agent_specialist_retries: int
    agent_node_timeout: float
    agent_parallel_specialists: bool

    # ---- 日志 ----
    log_dir: Path
    log_level: str
    log_max_bytes: int
    log_backup_count: int

    # ---- 服务 ----
    host: str
    port: int
    cors_origins: tuple[str, ...] = field(default_factory=tuple)

    # ---- 可复现性（P0，2026-09-28）----
    #: 采样种子。**None = 不下发**，即保持后端默认采样行为（= 改动前状态）。
    #: 仅对本地端点（ollama / llamacpp）下发，云端预设不受影响。
    #: 注意：本项目全局 temperature=0（贪心），种子的实际作用是让「同参同判据」
    #: 这件事在账本里可核对，而不是改变输出分布。
    model_seed: int | None = None
    #: 本地端点的 prompt 缓存开关。**None = 不下发**。llama.cpp 的缓存命中会改变
    #: 批组成，是「同参数两次跑结果不同」的候选原因之一；置 0 可排除该因素。
    model_cache_prompt: bool | None = None
    #: 是否把每次模型调用的参数与指纹写入 `logs/model_calls.jsonl`（观测）。
    #: 默认开：它是 P0 之后所有质量结论能否被证伪的前提。
    model_call_ledger: bool = True

    # ---- A2 超时熔断（2026-10-01）----
    #: **超时是否允许重试**。默认 ``False`` = 快速失败。
    #:
    #: 为什么默认关：本地 llama-server 上「超时」不是瞬态错误。客户端超时后
    #: 服务端只打印 ``cancel task``、**不中断在跑的生成**
    #: （上游 ggml-org/llama.cpp#11414），槽位被占用到该次生成自然结束。
    #: 实测（生产配置 ``MODEL_MAX_RETRIES=2``）：**一次节点超时会下发 3 次请求**
    #: ⇒ 120s 被放大成 360s，并留下 **3 个**僵尸槽位（`-np 3` 时足以打满全部槽位）。
    #: 置 ``True`` 可回到「超时也重试」的旧行为。
    model_timeout_retry: bool = False
    #: 连续超时达到该次数即熔断（停止下发），避免每个后续请求再制造僵尸槽位。
    model_timeout_circuit_threshold: int = 3
    #: 熔断后的冷却秒数；到期放行**一次**探测，仍超时则立即重新熔断。
    model_timeout_circuit_cooldown: float = 60.0

    # ---- P1-A1 意图节点（2026-10-02）----
    #: 是否把 `input_analysis` 接回主链路。**默认 ``False``**。
    #:
    #: 为什么默认关：该节点已改为不调模型的纯代码节点，其唯一产物 `intent`
    #: 全仓只写不读（主图不按意图分叉、Service 不组装、前端不展示）。
    #: 接回链路只会多一次节点调度与状态合并，不产生任何用户可见差异。
    #: 置 ``True`` 仅供排查「某次问诊的 intent 为何是空串」时使用。
    intent_node_enabled: bool = False

    @property
    def has_api_key(self) -> bool:
        """是否已配置真实模型的 API Key。"""
        return bool(self.main_model.api_key or self.specialist_model.api_key)

    @property
    def uses_mock(self) -> bool:
        """是否使用离线 mock 模型（无需 API Key 即可验证整条链路）。"""
        return self.model_provider == "mock"

    @property
    def sqlalchemy_url(self) -> str:
        """SQLAlchemy 异步连接串（不含库名，用于建库）。"""
        return (
            f"mysql+aiomysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/?charset={self.mysql_charset}"
        )

    @property
    def sqlalchemy_database_url(self) -> str:
        """SQLAlchemy 异步连接串（含库名，业务使用）。"""
        return (
            f"mysql+aiomysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"
            f"?charset={self.mysql_charset}"
        )

    @property
    def upload_dir(self) -> Path:
        """上传文件的落地目录（第 44 节「对象存储」在本地的实现）。"""
        return self.data_dir / "uploads"


def _build_model_role(
    prefix: str,
    *,
    provider: str,
    preset: dict,
    default_model_key: str,
    global_api_key: str,
    global_base_url: str,
    default_timeout: float,
    default_temperature: float,
    default_retries: int,
) -> ModelRoleSettings:
    """构造一个模型角色配置，未单独指定的项回落到全局值。

    ⚠ 键名拼接曾有一个「静默死键」（2026-09-28 实测确认并修复）：
      `prefix` 传进来就已经是 ``MAIN_MODEL``，旧代码又拼了一次 ``_MODEL_NAME``，
      于是实际去读的是 ``MAIN_MODEL_MODEL_NAME`` —— 这个键**全仓零出现**，
      而 docs/RUNBOOK.md 与 .env 写的都是 ``MAIN_MODEL_NAME``。
      后果：per-role 覆盖静默失效，两个角色都退回 ``MODEL_NAME`` 的单一取值。
      修复方式取**加法**而非改名：优先 ``{prefix}_NAME``，找不到再回落到旧的
      ``{prefix}_MODEL_NAME``，最后才是全局 ``MODEL_NAME`` 与预设默认值。
      这样既让文档里的键生效，又不会让任何已经写成双 MODEL 形式的部署失效。
    """
    #: per-role 显式指定（文档口径优先，兼容旧拼接形式）
    explicit = _env(f"{prefix}_NAME") or _env(f"{prefix}_MODEL_NAME")
    return ModelRoleSettings(
        name=explicit or _env("MODEL_NAME") or preset.get(default_model_key, ""),
        model=explicit or _env("MODEL_NAME") or preset.get(default_model_key, ""),
        base_url=_env(f"{prefix}_BASE_URL") or global_base_url,
        api_key=_env(f"{prefix}_API_KEY") or global_api_key,
        timeout=_env_float(f"{prefix}_TIMEOUT", default_timeout),
        temperature=_env_float(f"{prefix}_TEMPERATURE", default_temperature),
        max_retries=_env_int(f"{prefix}_MAX_RETRIES", default_retries),
    )


def _build_settings() -> Settings:
    provider = _env("MODEL_PROVIDER", "qwen").lower()
    preset = PROVIDER_PRESETS.get(provider, {})

    # 是否下发 Omni 专有的 modalities 参数：默认跟随供应商预设，可被环境变量覆盖
    send_modalities = _env_bool(
        "MODEL_SEND_MODALITIES", bool(preset.get("send_modalities", False))
    )
    json_response_format = _env_bool(
        "MODEL_JSON_RESPONSE_FORMAT", bool(preset.get("json_response_format", True))
    )
    repeat_penalty = _env_float(
        "MODEL_REPEAT_PENALTY", float(preset.get("repeat_penalty", 1.0) or 1.0)
    )
    model_max_tokens = _env_int("MODEL_MAX_TOKENS", 1024)
    # 重试输出上限阶梯：未配置 ⇒ 默认 (1024, 2048, 3072)；显式置空 ⇒ () 关闭。
    model_max_tokens_retry_ladder = _env_int_list(
        "MODEL_MAX_TOKENS_RETRY_LADDER", (1024, 2048, 3072)
    )

    # MODEL_API_KEY 为主（符合可替换模型的设计），DASHSCOPE_API_KEY 作为便捷回退
    api_key = _env("MODEL_API_KEY") or _env("DASHSCOPE_API_KEY")
    base_url = _env("MODEL_BASE_URL") or preset.get(
        "base_url", PROVIDER_PRESETS["qwen"]["base_url"]
    )
    timeout = _env_float("MODEL_TIMEOUT", 120.0)
    # 默认温度 0.0：确定性贪心解码是实验协议的唯一真实来源（见 .env 注释）。
    temperature = _env_float("MODEL_TEMPERATURE", 0.0)

    main_model = _build_model_role(
        "MAIN_MODEL",
        provider=provider,
        preset=preset,
        default_model_key="vision_model",
        global_api_key=api_key,
        global_base_url=base_url,
        default_timeout=timeout,
        default_temperature=temperature,
        default_retries=_env_int("MODEL_MAX_RETRIES", 2),
    )
    specialist_model = _build_model_role(
        "SPECIALIST_MODEL",
        provider=provider,
        preset=preset,
        default_model_key="text_model",
        global_api_key=api_key,
        global_base_url=base_url,
        default_timeout=timeout,
        default_temperature=temperature,
        default_retries=_env_int("MODEL_MAX_RETRIES", 2),
    )

    origins = _env("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
    report_suffixes = _env(
        "ALLOWED_REPORT_SUFFIXES", ".pdf,.txt,.md,.csv,.json"
    )

    return Settings(
        model_provider=provider,
        send_modalities=send_modalities,
        json_response_format=json_response_format,
        repeat_penalty=repeat_penalty,
        model_max_tokens=model_max_tokens,
        model_max_tokens_retry_ladder=model_max_tokens_retry_ladder,
        temperature=temperature,
        main_model=main_model,
        specialist_model=specialist_model,
        max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", 20 * 1024 * 1024),
        max_image_side=_env_int("MAX_IMAGE_SIDE", 1344),
        jpeg_quality=_env_int("JPEG_QUALITY", 85),
        data_dir=PROJECT_ROOT / _env("DATA_DIR", "data"),
        max_report_bytes=_env_int("MAX_REPORT_BYTES", 20 * 1024 * 1024),
        allowed_report_suffixes=tuple(
            s.strip().lower() for s in report_suffixes.split(",") if s.strip()
        ),
        mysql_host=_env("MYSQL_HOST", "127.0.0.1"),
        mysql_port=_env_int("MYSQL_PORT", 3306),
        mysql_user=_env("MYSQL_USER", "root"),
        mysql_password=_env("MYSQL_PASSWORD"),
        mysql_database=_env("MYSQL_DATABASE", "smart_hospital"),
        mysql_charset=_env("MYSQL_CHARSET", "utf8mb4"),
        mysql_pool_size=_env_int("MYSQL_POOL_SIZE", 10),
        mysql_max_overflow=_env_int("MYSQL_MAX_OVERFLOW", 10),
        mysql_pool_recycle=_env_int("MYSQL_POOL_RECYCLE", 1800),
        mysql_echo=_env_bool("MYSQL_ECHO", False),
        mysql_auto_create=_env_bool("MYSQL_AUTO_CREATE", True),
        mcp_transport=_env("MCP_TRANSPORT", "inmemory").lower(),
        mcp_server_name=_env("MCP_SERVER_NAME", "medical-skills"),
        mcp_call_timeout=_env_float("MCP_CALL_TIMEOUT", 180.0),
        agent_specialist_retries=_env_int("AGENT_SPECIALIST_RETRIES", 1),
        agent_node_timeout=_env_float("AGENT_NODE_TIMEOUT", 180.0),
        agent_parallel_specialists=_env_bool("AGENT_PARALLEL_SPECIALISTS", True),
        log_dir=PROJECT_ROOT / _env("LOG_DIR", "logs"),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
        log_max_bytes=_env_int("LOG_MAX_BYTES", 10 * 1024 * 1024),
        log_backup_count=_env_int("LOG_BACKUP_COUNT", 5),
        host=_env("HOST", "127.0.0.1"),
        port=_env_int("PORT", 8000),
        cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
        # P0 可复现性三项：前两项默认 None（不下发 = 行为不变），账本默认开。
        model_seed=_env_opt_int("MODEL_SEED"),
        model_cache_prompt=_env_opt_bool("MODEL_CACHE_PROMPT"),
        model_call_ledger=_env_bool("MODEL_CALL_LEDGER", True),
        # A2 超时熔断：默认「超时不重试 + 连续 3 次即熔断」。
        # 三个键都可不配；回退到旧行为只需 MODEL_TIMEOUT_RETRY=true。
        model_timeout_retry=_env_bool("MODEL_TIMEOUT_RETRY", False),
        model_timeout_circuit_threshold=_env_int("MODEL_TIMEOUT_CIRCUIT_THRESHOLD", 3),
        model_timeout_circuit_cooldown=_env_float("MODEL_TIMEOUT_CIRCUIT_COOLDOWN", 60.0),
        # P1-A1：意图节点默认不接回链路（纯代码节点，产物无人消费）。
        intent_node_enabled=_env_bool("INTENT_NODE_ENABLED", False),
    )


settings = _build_settings()

__all__ = [
    "APP_NAME",
    "APP_TITLE",
    "APP_VERSION",
    "APP_DIR",
    "BACKEND_DIR",
    "CONFIG_DIR",
    "ENV_FILE",
    "GRAMMAR_PROVIDERS",
    "PROJECT_ROOT",
    "ModelRoleSettings",
    "PROVIDER_PRESETS",
    "Settings",
    "settings",
]
