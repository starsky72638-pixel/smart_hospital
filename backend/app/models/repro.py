"""可复现性凭证：模型调用账本 + 本地采样参数装配（P0 工程优化）。

为什么需要这个模块
------------------
2026-09-28 的真实网页链路复跑中出现过一个**无法归因**的现象：两次跑的提示词
版本相同、输入相同，用户可见正文质量却差异极大（一次干净、一次出现「裂 隙 川 染」
这类字符损坏）。当时能查的只有：

  - `providers.py` 打的「调用模型 / 模型返回」两行（有角色、模型、字数、耗时）；
  - llama-server 自己的 `slot release` 计数。

缺的恰恰是**判定「两次是不是同一条件」所需的字段**：这次调用是第几次尝试
（重试会在第 2 次把 max_tokens 提到阶梯值）、实际下发的 temperature/max_tokens、
提示词指纹、回复指纹、是否被长度截断（finish_reason）。没有这些，任何质量变化
都只能靠猜——这正是本模块要消除的东西。

职责边界（三条硬约束）
----------------------
1. **只读不写语义**：`text_fingerprint` / `sampling_extras` 是纯函数；
   `log_model_call` 只往日志写，**不参与任何请求构造**。
2. **默认不改变任何请求**：`sampling_extras` 在 `seed` / `cache_prompt` 为 None
   时返回空字典（None 的语义是「不下发，保持后端默认」），因此默认配置下
   下发给模型服务的请求体与改动前**逐字节一致**。
3. **账本写入失败绝不影响主流程**：任何异常都被吞掉并降级为 debug 日志——
   观测层不能成为新的故障源。

账本文件是 JSONL（每行一个 JSON 对象），一行一次调用，便于用 `diff` 比对两次跑。
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any, Iterable

from app.config import GRAMMAR_PROVIDERS, settings
from app.logging_config import LEDGER_LOGGER_NAME, get_logger, trace_id_var

logger = get_logger(__name__)

#: 指纹保留的十六进制位数。16 位 = 64 bit，碰撞概率对「同一次实验内比对」足够，
#: 又比全量 sha256 好读（日志里要能一眼扫过）。
_FP_LEN = 16


def text_fingerprint(text: str) -> str:
    """文本指纹（sha256 前 16 位十六进制）。

    用途：跨两次运行比对「提示词是否真是同一份」「回复是否逐字相同」。
    编码固定 UTF-8，保证 Windows/Linux 下同文本同指纹。
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_FP_LEN]


def sampling_extras(
    provider: str,
    *,
    seed: int | None,
    cache_prompt: bool | None,
    providers: Iterable[str] | None = None,
) -> dict[str, Any]:
    """装配本地端点专用的采样扩展参数（纯函数，无副作用）。

    Args:
        provider: 当前 `settings.model_provider`。
        seed: 采样种子。**None = 不下发**（后端默认行为 = 改动前状态）。
        cache_prompt: prompt 缓存开关。**None = 不下发**。
        providers: 允许下发这些参数的供应商集合，缺省用
            `config.GRAMMAR_PROVIDERS`（ollama / llamacpp 两个本地端点）。
            显式传入是为了让单测可以在不依赖全局配置的情况下钉死判定规则。

    Returns:
        可直接并入请求 `extra_body` 的字典；不该下发时返回空字典。

    Notes:
        只对本地点手下发的原因：`seed` / `cache_prompt` 是 llama.cpp 与 Ollama
        的原生字段，但云端 DashScope 兼容模式不保证接受未知字段（会被 400 拒）。
        与 `GRAMMAR_PROVIDERS`（是否支持 json_schema 语法约束）复用同一个集合，
        是因为「支持原生扩展字段」与「支持 grammar」在这两个后端上同源。
    """
    allowed = frozenset(GRAMMAR_PROVIDERS if providers is None else providers)
    out: dict[str, Any] = {}
    if provider not in allowed:
        return out
    if seed is not None:
        out["seed"] = int(seed)
    if cache_prompt is not None:
        out["cache_prompt"] = bool(cache_prompt)
    return out


def ledger_enabled() -> bool:
    """账本开关（`MODEL_CALL_LEDGER`，默认开）。"""
    return bool(getattr(settings, "model_call_ledger", False))


def schema_fingerprint(schema: dict[str, Any] | None) -> str:
    """JSON Schema 指纹：键序无关（`sort_keys=True`），保证同 schema 同指纹。"""
    if not schema:
        return ""
    canonical = json.dumps(schema, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return text_fingerprint(canonical)


def log_model_call(**fields: Any) -> None:
    """把一次模型调用的凭证写进 JSONL 账本（一行一条）。

    Args:
        **fields: 任意可 JSON 序列化的字段。调用方负责给全字段——
            本函数不做补全，避免「账本看起来有值、其实是默认值」的假象。

    自动附加 `trace_id`（取自 contextvar），这样账本行能与 app.log 里的
    节点日志按同一次问诊串起来，不需要额外传参。

    F1（2026-10-02）：自动附加 `timestamp`
    -------------------------------------
    实测账本行原本**只有 `trace_id`**，没有任何时间字段 ⇒ 只能靠行序 + 相邻
    `app.log` 行去猜「哪次调用是什么时候」。一旦要回答「这次劣化是从哪一刻
    开始的」「两次跑之间隔了多久」，就只能靠猜。故在此补一个标准 ISO 8601
    时间戳（带时区偏移，本地时区），与 `app.log` 的 `asctime` 口径对齐。

    为什么放在 `log_model_call` 而不是各调用点
    ------------------------------------------
    「一行一条、字段齐全」是账本自己的契约，应由写入口统一保证；分散到 6~7 个
    调用点去各写一遍，迟早在某个点上漏掉（这正是 F1 的成因）。

    ⚠ 显式传入的 `timestamp` 优先（便于回放/补录与单测钉死）。
    """
    if not ledger_enabled():
        return
    payload = {"trace_id": trace_id_var.get(), "timestamp": _now_iso(), **fields}
    try:
        logging.getLogger(LEDGER_LOGGER_NAME).info(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        )
    except Exception:  # noqa: BLE001 - 观测层不得影响主流程
        logger.debug("模型调用账本写入失败（已忽略）", exc_info=True)


def _now_iso() -> str:
    """当前本地时间，ISO 8601（带时区偏移），精确到毫秒。

    带时区偏移（`+08:00`）而不是裸 UTC：账本主要与**本机**的 `app.log`、
    DB 时间戳对读，本地时间少一次心算。毫秒精度足够区分同一秒内的多次调用。
    """
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


__all__ = [
    "ledger_enabled",
    "log_model_call",
    "sampling_extras",
    "schema_fingerprint",
    "text_fingerprint",
]
