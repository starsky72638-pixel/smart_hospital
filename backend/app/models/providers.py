"""模型提供商实现（对应完善程序文档第 34 节 Model Gateway 的「模型提供商」一层）。

职责边界：把厂商无关的 `ModelRequest` 翻译成具体 SDK 调用，并把 SDK 异常
翻译成 `ModelError`。

本文件包含两个实现：

    OpenAICompatModel —— 任何 OpenAI 兼容接口（当前接入阿里云百炼 DashScope）
    MockModel         —— 离线实现，**为每个节点的 schema 返回合法 JSON**

第 63 节要求「无 API Key 时全链路可跑」，MockModel 就是那条要求的落地：
它让 `graph/` 的每条分支都能在没有网络、没有密钥的情况下被端到端验证。
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from app.config import GRAMMAR_PROVIDERS, ModelRoleSettings, settings
from app.config.agent_config import SPECIALTIES
from app.logging_config import get_logger
from app.models.base import (
    ChatModel,
    ModelError,
    ModelReply,
    ModelRequest,
    ModelRole,
    ModelTimeoutError,
)
from app.models.repro import (
    log_model_call,
    sampling_extras,
    schema_fingerprint,
    text_fingerprint,
)
from app.schemas.symptom import FIELD_LABELS

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# OpenAI 兼容接口
# ---------------------------------------------------------------------------


class OpenAICompatModel(ChatModel):
    """OpenAI 兼容的 Chat Completions 接口。

    同时承担文本与多模态：只有 `request.images` 非空时才构造图文消息，
    并且只在这种情况下下发 `modalities`（那是 Omni 系列专有参数，
    纯文本模型收到会报参数错误）。
    """

    def __init__(self, role: ModelRole, role_settings: ModelRoleSettings) -> None:
        # 延迟导入：保证 mock 模式下即使没装 openai 也能跑
        from openai import AsyncOpenAI

        if not role_settings.api_key:
            raise ModelError(
                f"未配置 {role.value} 角色的 API Key。请在项目根目录 .env 中设置 "
                f"MODEL_API_KEY（或 {role.value.upper()}_MODEL_API_KEY），"
                f"或将 MODEL_PROVIDER 设为 mock 进行离线联调。"
            )

        self.role = role
        self.model_name = role_settings.model
        self.max_retries = role_settings.max_retries
        self._temperature = role_settings.temperature
        # 本角色实际生效的超时。必须存下来供超时报错引用：角色级
        # `{MAIN,SPECIALIST}_MODEL_TIMEOUT` 的优先级高于全局 `MODEL_TIMEOUT`
        # （见 config/__init__.py 的 _role_settings），所以报错文案若打印
        # 全局值或 AGENT_NODE_TIMEOUT，用户会照着一个**不生效**的键去调。
        self._role_timeout = role_settings.timeout
        # 本地推理服务（llama-server / ollama）**绝不能被系统代理接管**。
        #
        # `AsyncOpenAI` 不传 `http_client` 时会自建 `httpx.AsyncClient(trust_env=True)`，
        # 而 httpx 会把 Windows 注册表里的系统代理（以及 HTTP(S)_PROXY 环境变量）
        # 套到**所有**请求上——它不做 localhost 豁免。于是发往 127.0.0.1:8080 的
        # 本地调用会先送给代理，代理连不上本地端口时回 502 Bad Gateway。
        # 结果是「模型服务没启动」这种一眼能看懂的问题，被伪装成看不懂的 502。
        #
        # 2026-10-01 实测（Clash Verge 的 mihomo 占 127.0.0.1:7897）：
        #   直连 8080（服务已停）-> 连接失败；经代理请求同一地址 -> 502，
        #   与 app.log 里 `POST http://127.0.0.1:8080/... "HTTP/1.1 502 Bad Gateway"`
        #   逐字一致；而 llama-server 自己的日志里根本没有这批请求。
        #   `.venv` 里 `urllib.request.getproxies()` 返回 {'http': 'http://127.0.0.1:7897'}，
        #   证明这条代理确实会被自动套上。
        #
        # 所以这里显式关掉环境代理：本地调用必须直连。
        #
        # 用 **SDK 自己那一族** 的 client（openai 3.x 内部 `import httpx2`，
        # 依赖声明 `httpx2<3,>=2.7.0`），不要用 venv 里另外那个 `httpx 0.28.1`：
        # 异构 client 虽然能跑通，但它的请求日志走的是 `httpx` logger，而本项目
        # `logging_config.py` 把 `httpx` 降到了 WARNING（`httpx2` 没降），
        # 结果是「每个模型请求的状态码与耗时」从 app.log 里整体消失——而这个项目的
        # 排障高度依赖那行日志（本次故障就是靠它才认出 502 的）。
        from openai import DefaultAsyncHttpx2Client

        self._http_client = DefaultAsyncHttpx2Client(
            timeout=role_settings.timeout,
            trust_env=False,
        )
        self._client = AsyncOpenAI(
            api_key=role_settings.api_key,
            base_url=role_settings.base_url,
            http_client=self._http_client,
            timeout=role_settings.timeout,
            max_retries=0,  # 重试由 ModelGateway 统一控制，避免两层各重试一次
        )

    async def acomplete(self, request: ModelRequest) -> ModelReply:
        started = time.perf_counter()
        messages = self._build_messages(request)

        logger.info(
            "调用模型 | 角色=%s | 模型=%s | 图片=%d张 | 提示=%d字 | 任务=%s",
            self.role.value,
            self.model_name,
            len(request.images),
            len(request.system) + len(request.user),
            request.task or "-",
        )

        response = await self._create(messages, request)
        latency_ms = int((time.perf_counter() - started) * 1000)

        content = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)

        logger.info(
            "模型返回 | 角色=%s | 耗时=%dms | 输出=%d字 | tokens(in/out)=%s/%s",
            self.role.value,
            latency_ms,
            len(content),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )

        if not content:
            raise ModelError("模型返回了空内容，请检查输入图片与提示词。")

        return ModelReply(
            text=content,
            model=self.model_name,
            role=self.role.value,
            latency_ms=latency_ms,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    def _build_messages(self, request: ModelRequest) -> list[dict[str, Any]]:
        """把 ModelRequest 翻译成 OpenAI 消息格式。"""
        if not request.images:
            user_content: Any = request.user
        else:
            # 图片在前、文本在后：与阶段 1 的行为保持一致
            user_content = [
                {"type": "image_url", "image_url": {"url": url}}
                for url in request.images
            ]
            user_content.append({"type": "text", "text": request.user})

        return [
            {"role": "system", "content": request.system},
            {"role": "user", "content": user_content},
        ]

    async def _create(self, messages: list[dict[str, Any]], request: ModelRequest):
        """真正发起请求，含 JSON 模式的兼容性回退。

        P0 改动（2026-09-28）：把「实际下发的参数」提到局部变量后再落账本。
        之所以要先解析成变量、而不是落账本时再算一遍：账本存在的意义是
        **记录真实下发值**，重算一遍就有可能记下「代码意图」而非「实际请求」，
        那样账本就成了第二处真相来源（本仓已吃过「配置读起来是真的」的亏）。
        """
        started = time.perf_counter()
        temperature = (
            request.temperature
            if request.temperature is not None
            else self._temperature
        )
        # 输出上限：显式传入优先；否则用全局默认；两者都无 ⇒ 不下发。
        if request.max_tokens:
            max_tokens: int | None = request.max_tokens
        elif settings.model_max_tokens:
            max_tokens = settings.model_max_tokens
        else:
            max_tokens = None

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
            # 默认输出上限：防止小模型（3b）失控生成导致客户端超时、
            # 以及服务端未释放 GPU 阻塞后续请求（曾致 fusion 连锁超时）。
        if request.images and settings.send_modalities:
            # Omni 系列支持 ["text","audio"]；音频输出单价高得多，
            # 这里明确限定纯文本。纯文本模型 / 非 Omni 端点不下发该参数。
            kwargs["modalities"] = ["text"]
        if request.json_mode and settings.json_response_format:
            # 优先用 json_schema 硬约束（grammar 锁死字段名）：json_object 只保证
            # 「输出合法 JSON」但不约束字段，小模型（3b）会漂移成它训练数据里的
            # ReAct 风格（action/answer），导致 Pydantic 校验失败。
            # 阿里云 qwen 端点不一定支持 json_schema，且是大模型、漂移风险低，
            # 故只有本地端点（Ollama / llama.cpp，见 GRAMMAR_PROVIDERS）才走
            # json_schema，其余回退 json_object。
            if request.json_schema and settings.model_provider in GRAMMAR_PROVIDERS:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "result", "schema": request.json_schema},
                }
            else:
                kwargs["response_format"] = {"type": "json_object"}

        # extra_body 的装配（P0 起集中在一处，避免多段代码各写一半）：
        #   1. repeat_penalty —— Ollama/llama.cpp 抑制「token 重复死循环」的关键
        #      参数：3b 在低温 + 默认 repeat_penalty(1.1) 下生成复杂长 JSON 会
        #      陷入 repeat limit。阿里云 qwen 预设为 1.0，不会走到这里。
        #   2. seed / cache_prompt —— P0 新增，**默认不下发**（配置为 None 时
        #      返回空字典），因此默认配置的下发请求体与改动前完全一致。
        extras: dict[str, Any] = {}
        if settings.repeat_penalty > 1.0:
            extras["repeat_penalty"] = settings.repeat_penalty
        extras.update(
            sampling_extras(
                settings.model_provider,
                seed=settings.model_seed,
                cache_prompt=settings.model_cache_prompt,
            )
        )
        if extras:
            kwargs["extra_body"] = extras

        try:
            response = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 统一转换为领域异常
            translated = self._translate_error(exc)
            # 个别兼容实现在纯文本模型上不支持 response_format。
            # 这是唯一一处「参数不被接受就降级重试」——因为提示词里已含 JSON 示例，
            # 去掉该参数仍然能拿到结构化输出，不该因此让整个问诊失败。
            if (
                request.json_mode
                and isinstance(translated, _UnsupportedParameter)
                and "response_format" in str(exc)
            ):
                logger.warning("模型不支持 response_format，降级为纯提示词模式重试")
                kwargs.pop("response_format", None)
                try:
                    reply = await self._client.chat.completions.create(**kwargs)
                except Exception as retry_exc:  # noqa: BLE001
                    raise self._translate_error(retry_exc) from retry_exc
                self._ledger(
                    request,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extras=extras,
                    response=reply,
                    started=started,
                    note="response_format_dropped",
                )
                return reply
            # Ollama 的「token repeat limit」是随机采样路径触发的生成死循环，
            # 与网络/鉴权错误不同，重试一次（采样路径已变）大概率能成功。
            if "repeat limit" in str(exc).lower():
                logger.warning("模型生成陷入重复循环（repeat limit），重试一次 | 模型=%s", self.model_name)
                try:
                    reply = await self._client.chat.completions.create(**kwargs)
                except Exception as retry_exc:  # noqa: BLE001
                    raise self._translate_error(retry_exc) from retry_exc
                self._ledger(
                    request,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extras=extras,
                    response=reply,
                    started=started,
                    note="repeat_limit_retry",
                )
                return reply
            self._ledger(
                request,
                temperature=temperature,
                max_tokens=max_tokens,
                extras=extras,
                response=None,
                started=started,
                error=str(translated),
            )
            raise translated from exc

        self._ledger(
            request,
            temperature=temperature,
            max_tokens=max_tokens,
            extras=extras,
            response=response,
            started=started,
        )
        return response

    def _ledger(
        self,
        request: ModelRequest,
        *,
        temperature: float,
        max_tokens: int | None,
        extras: dict[str, Any],
        response: Any = None,
        started: float | None = None,
        note: str = "",
        error: str = "",
    ) -> None:
        """把一次调用的凭证写进 JSONL 账本（P0，纯观测）。

        Args:
            temperature / max_tokens / extras: **实际下发**的值，由调用处解析后传入。
            response: SDK 响应；失败时为 None，此时只记请求侧参数。
            note: 非空表示这次调用走过特殊分支（降级 / 重复循环重试）。
            error: 失败原因。

        失败绝不影响主流程：`log_model_call` 内部已吞异常，这里只是组装字段。
        """
        choice = None
        if response is not None:
            choices = getattr(response, "choices", None)
            if choices:
                choice = choices[0]
        message = getattr(choice, "message", None) if choice is not None else None
        content = ((getattr(message, "content", None) or "") if message is not None else "").strip()
        usage = getattr(response, "usage", None) if response is not None else None

        log_model_call(
            event="model_call",
            role=self.role.value,
            task=request.task or "-",
            model=self.model_name,
            attempt=request.metadata.get("attempt"),
            attempts_total=request.metadata.get("attempts_total"),
            temperature=temperature,
            max_tokens=max_tokens,
            json_schema=bool(request.json_schema),
            schema_fp=schema_fingerprint(request.json_schema),
            images=len(request.images),
            prompt_chars=len(request.system) + len(request.user),
            prompt_fp=text_fingerprint(request.system + "\x1f" + request.user),
            response_chars=len(content),
            response_fp=text_fingerprint(content) if content else "",
            finish_reason=getattr(choice, "finish_reason", None),
            seed=extras.get("seed"),
            cache_prompt=extras.get("cache_prompt"),
            repeat_penalty=extras.get("repeat_penalty"),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            latency_ms=(
                int((time.perf_counter() - started) * 1000)
                if started is not None
                else None
            ),
            note=note,
            error=error,
        )

    def _translate_error(self, exc: Exception) -> ModelError:
        """把 SDK 异常翻译成可读的中文提示，供用户看到。

        同时标记 `retryable`：永久性错误（鉴权失败、参数被拒）不重试，
        传输层错误（超时/连接/限流/未知）可重试——交由 ModelGateway 决定退避。

        为什么不是 `@staticmethod`（2026-09-30 改）：超时文案必须报**实际生效**的
        上限，而生效值来自实例上的 `role_settings.timeout`。此前该文案打印的是
        `settings.agent_node_timeout`（`.env` 的 `AGENT_NODE_TIMEOUT`，默认 180），
        但真正约束 SDK 调用的是角色级 `MAIN_MODEL_TIMEOUT` / `SPECIALIST_MODEL_TIMEOUT`
        （默认 120，且优先级高于全局 `MODEL_TIMEOUT`）。实测症状：日志写「当前上限
        180 秒」，而模型调用账本里 `latency_ms = 120026` 被切断——差了 60 秒，
        用户照着提示去调 `MODEL_TIMEOUT` 也毫无效果。
        """
        import openai

        if isinstance(exc, openai.AuthenticationError):
            return ModelError(
                "API Key 无效或已过期，请检查 .env 中的 MODEL_API_KEY。",
                retryable=False,
            )
        if isinstance(exc, openai.RateLimitError):
            return ModelError("触发限流或额度不足，请稍后重试或检查账户余额。")
        if isinstance(exc, openai.APITimeoutError):
            role_key = f"{self.role.value.upper()}_MODEL_TIMEOUT"
            # 用 ModelTimeoutError 而不是裸 ModelError：gateway 需要把「超时」
            # 与其它可重试错误分开——超时**不参与**重试阶梯抬升（见 base.py
            # 的 ModelTimeoutError 注释与 gateway.acomplete_model）。
            return ModelTimeoutError(
                f"模型调用超时（{self.role.value} 角色实际上限 "
                f"{self._role_timeout:.0f} 秒，来自 .env 的 {role_key}）。"
                f"要放宽请调大 {role_key}——角色级键优先于全局 MODEL_TIMEOUT。"
            )
        if isinstance(exc, openai.APIConnectionError):
            return ModelError("无法连接模型服务，请检查网络或 MODEL_BASE_URL 是否正确。")
        if isinstance(exc, openai.BadRequestError):
            return _UnsupportedParameter(
                f"请求参数被模型服务拒绝：{exc}", retryable=False
            )
        return ModelError(f"模型调用失败：{type(exc).__name__}: {exc}")

    async def aclose(self) -> None:
        await self._client.close()

    def describe(self) -> dict[str, Any]:
        return {
            "provider": "openai-compat",
            "role": self.role.value,
            "model": self.model_name,
        }


class _UnsupportedParameter(ModelError):
    """请求参数被模型服务拒绝。

    单独成类是为了让 `_create` 能识别出「可以降级重试」的那一类错误。
    """


# ---------------------------------------------------------------------------
# 离线 Mock
# ---------------------------------------------------------------------------

_MOCK_LATENCY = 0.05
"""模拟网络延迟，让前端能观察到 SSE 阶段推送，而不是瞬间结束。"""

_MOCK_TAG = "（Mock）"
"""所有占位内容都带这个标记，避免被误当成真实医学结论。"""

_MOCK_DISCLAIMER = "本分析由 AI 生成，仅供参考，不能替代医生面诊"


def _mock_input_analysis(meta: dict[str, Any]) -> dict[str, Any]:
    user_text = str(meta.get("user_text") or "")
    return {
        "intent": "describe_symptom",
        "has_symptom": bool(user_text),
        "has_image": bool(meta.get("file_ids")),
        "has_report": False,
        "normalized_text": f"{_MOCK_TAG}未做真实意图识别。原文：{user_text[:60]}",
        "reasoning": "Mock 模式固定返回，不构成任何判断",
    }


def _mock_multimodal(meta: dict[str, Any]) -> dict[str, Any]:
    file_ids = list(meta.get("file_ids") or [])
    observations = [
        {
            "file_id": file_id,
            "kind": "image",
            "observation": f"{_MOCK_TAG}已接收该文件但未做真实视觉识别。",
            "quality": "清晰",
            "related_to_symptom": True,
            "note": "Mock 模式占位描述",
        }
        for file_id in file_ids
    ]
    summary = (
        f"{_MOCK_TAG}共接收 {len(file_ids)} 个文件，未进行真实多模态理解。"
        if file_ids
        else f"{_MOCK_TAG}本轮没有附件。"
    )
    return {"observations": observations, "summary": summary}


def _mock_symptom_extraction(meta: dict[str, Any]) -> dict[str, Any]:
    """占位抽取。

    ⚠ 这里刻意**把三个核心字段填上占位值**，而不是全留空。

    原因：`graph/routing.should_ask_followup()` 判定「信息是否足够」用的就是
    部位 / 主要症状 / 持续时间有没有值。如果 mock 一律留空，那么离线模式下
    每一次问诊都会停在追问分支，**永远走不到专科分派之后的那半张图**——
    而离线模式存在的意义恰恰是让这半张图能在没有 API Key 的情况下被验证。

    填的是带 `（Mock）` 标记的占位值，不会被误当成真实症状；
    用户文字为空时仍然返回空（用于验证追问分支本身）。
    """
    user_text = str(meta.get("user_text") or "")
    if not user_text:
        return {
            "body_part": "",
            "symptoms": [],
            "duration": "",
            "severity": "",
            "trend": "",
            "time_pattern": "",
            "triggers": [],
            "relievers": [],
            "accompanying": [],
            "raw_text": "",
        }

    return {
        "body_part": f"{_MOCK_TAG}占位部位",
        "symptoms": [f"{_MOCK_TAG}占位症状"],
        "duration": f"{_MOCK_TAG}占位时长",
        "severity": "",
        "trend": "",
        "time_pattern": "",
        "triggers": [],
        "relievers": [],
        "accompanying": [],
        "raw_text": user_text,
    }


def _mock_risk_analysis() -> dict[str, Any]:
    return {
        # 固定 1 级：Mock 不识别急症。真正的风险等级由 `config/risk_rules.json`
        # 的规则层给出，并与本结果取最大值合并（第 41 节独立安全层）。
        "level": 1,
        "is_emergency": False,
        "needs_immediate_care": False,
        "signals": [],
        "rationale": f"{_MOCK_TAG}未做真实风险识别，最终等级由规则层合并决定",
    }


def _mock_routing(meta: dict[str, Any]) -> dict[str, Any]:
    # 默认返回全部专科：Mock 无法理解症状，而离线联调最需要验证的
    # 恰恰是「多专科并行 → 汇聚 → 融合」这条路径。
    # 单元测试可用 metadata["mock_specialties"] 覆盖成指定子集。
    specialties = list(meta.get("mock_specialties") or []) or [
        spec.key for spec in SPECIALTIES
    ]

    return {
        "specialties": specialties,
        "reasons": {
            key: f"{_MOCK_TAG}未做真实路由，为验证多专科链路而选中"
            for key in specialties
        },
        "focus_questions": {
            key: [f"{_MOCK_TAG}需要重点确认的问题"] for key in specialties
        },
        "unmatched_reason": "",
    }


def _mock_followup(meta: dict[str, Any]) -> dict[str, Any]:
    """占位追问：跟着「已知缺什么」走，而不是固定说「要问」。

    `missing_fields` 由 `graph/nodes.py::followup_ask` 从状态算出来传进来
    （`routing.missing_core_fields`）。因此 mock 的回答是**确定的、可解释的**：
    状态里缺什么就问什么，什么都不缺就回答「不用追问」。

    如果这里固定返回 `needs_followup: True`，主图会永远停在追问分支，
    专科分派之后的那半张图在离线模式下根本跑不到。
    """
    missing = [str(f) for f in (meta.get("missing_fields") or []) if f]
    if not missing:
        return {"needs_followup": False, "questions": [], "missing_fields": []}

    return {
        "needs_followup": True,
        "questions": [
            f"{_MOCK_TAG}请问{FIELD_LABELS.get(field, field)}是怎样的？"
            for field in missing[:3]
        ],
        "missing_fields": missing[:3],
    }


def _mock_specialist(meta: dict[str, Any]) -> dict[str, Any]:
    key = str(meta.get("specialty") or "")
    name = str(meta.get("specialty_name") or key or "专科")
    return {
        # specialty / specialty_name 是 SpecialistResult 的必填字段。
        # 真实调用时专科 Agent 会用注册表覆盖这两个值，mock 只需给出合法形状。
        "specialty": key or "mock",
        "specialty_name": name,
        "symptoms_summary": f"{_MOCK_TAG}未对{name}相关症状做真实分析。",
        "possible_directions": [f"{_MOCK_TAG}{name}占位方向"],
        "supporting_symptoms": [f"{_MOCK_TAG}占位依据"],
        "uncertainties": [f"{_MOCK_TAG}当前为离线 Mock 模式，未进行模型推理"],
        "suggested_info": [f"{_MOCK_TAG}建议补充的信息"],
        "suggested_exams": [f"{_MOCK_TAG}建议检查方向"],
        "urgency": 1,
        "disclaimer": _MOCK_DISCLAIMER,
    }


def _mock_fusion(meta: dict[str, Any]) -> dict[str, Any]:
    names = list(meta.get("specialty_names") or [])
    sections = [
        {
            "specialty": key,
            "specialty_name": name,
            "summary": f"{_MOCK_TAG}{name}意见的占位摘要。",
            "directions": [f"{_MOCK_TAG}占位方向"],
            "exams": [f"{_MOCK_TAG}占位检查"],
        }
        for key, name in zip(
            meta.get("specialty_keys") or [], names, strict=False
        )
    ]
    return {
        "symptom_summary": f"{_MOCK_TAG}未做真实症状总结。",
        "analysis_direction": f"{_MOCK_TAG}未做真实分析。",
        "specialty_sections": sections,
        "concerns": [f"{_MOCK_TAG}占位关注点"],
        "missing_info": [f"{_MOCK_TAG}占位待补充信息"],
        "suggested_exams": [f"{_MOCK_TAG}占位检查方向"],
        "care_advice": f"{_MOCK_TAG}建议到相应专科门诊评估。",
        "risk_notice": f"{_MOCK_TAG}如症状明显加重，请及时就医。",
        "conflicts": [],
        "unavailable_specialties": [],
        "risk_level": int(meta.get("risk_level") or 1),
    }


def _mock_final_answer(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "symptom_summary": f"{_MOCK_TAG}未做真实症状总结。",
        "analysis_direction": f"{_MOCK_TAG}未做真实分析，此为离线占位内容。",
        "concerns": [f"{_MOCK_TAG}占位关注点"],
        "missing_info": [f"{_MOCK_TAG}占位待补充信息"],
        "suggested_exams": [f"{_MOCK_TAG}占位检查方向"],
        "care_advice": f"{_MOCK_TAG}建议先观察症状变化，必要时到门诊评估。",
        "risk_notice": f"{_MOCK_TAG}如出现明显加重或新的不适，请及时就医。",
    }


def _mock_risk_review(meta: dict[str, Any]) -> dict[str, Any]:
    # 回显传入等级：风险复核只能维持或提高等级（第 40 节取最大值），
    # mock 回显 0 会把规则层识别出的高风险降下去。
    level = int(meta.get("risk_level") or 1)
    return {
        "level": level,
        "is_emergency": level >= 4,
        "needs_immediate_care": level >= 3,
        "signals": [],
        "rationale": f"{_MOCK_TAG}未做真实复核，沿用初筛等级 {level}",
    }


#: 节点标识 → 占位内容生成器。
#: 覆盖每一个会向模型要 JSON 的节点；新增节点时忘了加会被 `_dispatch` 显式报错。
_MOCK_HANDLERS: dict[str, Any] = {
    "input_analysis": _mock_input_analysis,
    "multimodal_analysis": _mock_multimodal,
    "symptom_extraction": _mock_symptom_extraction,
    "risk_analysis": lambda meta: _mock_risk_analysis(),
    "routing": _mock_routing,
    "followup": _mock_followup,
    "fusion": _mock_fusion,
    "final_answer": _mock_final_answer,
    "risk_review": _mock_risk_review,
}


class MockModel(ChatModel):
    """离线实现：不发网络请求，为每个节点的 schema 返回**合法 JSON**。

    设计要点
    --------
    - 按 `request.task` 分发到 `_MOCK_HANDLERS`，返回值一定符合对应 Pydantic 契约，
      因此 `graph/`、`services/`、`api/` 的代码路径与真实模型**完全相同**。
    - 所有占位文本带 `（Mock）` 标记，避免被误当作医学结论。
    - `risk_analysis` 固定返回 1 级而不识别急症——**这是刻意的**：
      高风险短路应当由规则层（`safety/guardrail.py`）触发，而不是由模型触发，
      这样离线联调验证到的正是生产环境真正起作用的那条安全路径。
    """

    def __init__(self, role: ModelRole = ModelRole.MAIN) -> None:
        self.role = role
        self.model_name = f"mock-{role.value}"

    async def acomplete(self, request: ModelRequest) -> ModelReply:
        logger.warning(
            "使用 Mock 模型（未调用真实 API）| 角色=%s | 任务=%s | 仅用于链路验证",
            self.role.value,
            request.task or "-",
        )
        started = time.perf_counter()
        await asyncio.sleep(_MOCK_LATENCY)

        payload = self._dispatch(request)
        text = (
            json.dumps(payload, ensure_ascii=False)
            if request.json_mode
            else f"{_MOCK_TAG}离线占位回复。"
        )

        return ModelReply(
            text=text,
            model=self.model_name,
            role=self.role.value,
            latency_ms=int((time.perf_counter() - started) * 1000),
            prompt_tokens=0,
            completion_tokens=0,
        )

    @staticmethod
    def _dispatch(request: ModelRequest) -> dict[str, Any]:
        """按 task 选占位内容。task 缺失或未知时明确报错。"""
        task = request.task
        if not task:
            raise ModelError(
                "Mock 模式要求 ModelRequest.task 非空——模型需要靠它决定"
                "返回哪个节点的 schema。请在调用处补上 task。"
            )

        handler = _MOCK_HANDLERS.get(task)
        if handler is None:
            # 专科任务形如 `specialist.dermatology`，统一走同一个生成器
            if task.startswith("specialist."):
                handler = _mock_specialist
            else:
                raise ModelError(
                    f"Mock 模式没有为任务 `{task}` 准备占位内容。"
                    f"请在 models/providers.py 的 _MOCK_HANDLERS 中补充，"
                    f"否则该节点在离线模式下无法运行。"
                )
        return handler(dict(request.metadata))

    async def aclose(self) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "provider": "mock",
            "role": self.role.value,
            "model": self.model_name,
            "note": "离线占位实现，不产生真实医学分析",
        }


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------


def create_provider(role: ModelRole) -> ChatModel:
    """按配置为指定角色创建模型实现。

    新增厂商时在此注册即可，Agent 侧无需改动（第 34 节）。
    """
    if settings.uses_mock:
        return MockModel(role)

    role_settings = (
        settings.main_model if role is ModelRole.MAIN else settings.specialist_model
    )
    return OpenAICompatModel(role, role_settings)


__all__ = [
    "MockModel",
    "OpenAICompatModel",
    "create_provider",
]
