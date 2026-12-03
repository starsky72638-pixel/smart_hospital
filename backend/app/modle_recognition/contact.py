# 用于对接 data/sign_data 的图片和数据，使用真实的模型，比对模型和数据，在 ability_map 展示真实数据

"""模型识别能力评估的「桥接」模块。

职责：把 `data/sign_data` 里的金标数据（图片 + 症状 + 科室）喂给真实模型，
拿模型的分诊结果，与金标比对，算出分诊准确率，再写入 `ability_map`
供 8088 端口网页展示。

数据格式（sign.json，三条字段）：
    {"image": "image/image1.jpg", "symptom": "皮肤起红疹，瘙痒三天", "specialty": "皮肤科"}

比对逻辑：
    金标 specialty（中文，如"皮肤科"）→ 转成专科 key（如"dermatology"）；
    真实模型对同一份（图片 + 症状）做分诊，得到路由的专科 key 列表；
    若金标 key 出现在模型路由列表里，算「分诊正确」，否则算「分诊错误」；
    分诊准确率 = 正确条数 / 总条数。

ROC/PR 说明：
    评估还会按「一个样本 × 一个候选专科」展开（one-vs-rest），用排名
    代理分数（`_proxy_score`）算 ROC/AUC 与 PR/AUPR——刻画「正确专科
    被模型排得靠不靠前」。模型 API 无真实概率，接入 logprobs 后可替换。

⚠️ 依赖真实模型：本模块直接调用主 Agent 的 route()（.env 里的
MODEL_PROVIDER 决定走本地 Ollama 还是云端 API）。路由环节不经过追问
分支与安全短路——那是完整问诊链的行为，会截胡评估（见 _predict_one）。

运行方式（在 backend 目录下）：
    python -m app.modle_recognition.contact
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from app.agents.main_agent import build_main_agent
from app.config import PROJECT_ROOT
from app.config.agent_config import SPECIALTIES
from app.logging_config import get_logger
from app.modle_recognition.ability_map import (
    compute_pr_auc,
    compute_roc_auc,
    evaluate,
    set_result,
)

logger = get_logger(__name__)

# sign.json 所在目录：<项目根>/data/sign_data
SIGN_DATA_DIR = PROJECT_ROOT / "data" / "sign_data"
SIGN_JSON = SIGN_DATA_DIR / "sign.json"

# 中文名 ↔ 专科 key 的映射（来自 config/agent_config.py 的 SPECIALTIES）
_NAME_TO_KEY: dict[str, str] = {spec.name: spec.key for spec in SPECIALTIES}
_KEY_TO_NAME: dict[str, str] = {spec.key: spec.name for spec in SPECIALTIES}

# 排名代理分数：路由第 1 名 = 1.0，第 2 名 = 0.5，第 3 名 = 0.25，第 4 名 = 0.125。
# 模型 API 只输出分类标签、没有真实概率；这份分数从「模型输出的排序」推导，
# 刻画「正确专科被排得靠不靠前」，不是编造数据。接入 API logprobs 后可替换。
_RANK_SCORES: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)


def _proxy_score(pred_keys: list[str], key: str) -> float:
    """专科 key 的排名代理分数（不在路由列表里 = 0.0）。"""
    if key in pred_keys:
        rank = pred_keys.index(key)
        return _RANK_SCORES[min(rank, len(_RANK_SCORES) - 1)]
    return 0.0


def load_sign_data() -> list[dict[str, str]]:
    """读取 sign.json 金标数据。

    Returns:
        金标条目列表，每项含 image / symptom / specialty 三字段。
    """
    with open(SIGN_JSON, encoding="utf-8") as f:
        return json.load(f)


# 路由评估专用 Agent（惰性创建，整个评估过程复用同一个实例）
_route_agent = None


async def _predict_one(item: dict[str, str]) -> list[str]:
    """对一条金标数据，用真实模型跑一次**分诊路由**。

    ⚠ 为什么不跑完整问诊链（agent_service.run）：
    完整链里有两个与「路由能力」无关的环节会把评估截胡——
      1. 追问分支：金标症状只有一句话，本地小模型常抽不出 duration 等
         核心字段，`should_ask_followup` 判定信息不足 → 本轮停在追问、
         根本走不到路由，`state["routing"]` 为空（实测 9 条全部如此）；
      2. 安全短路：命中急症规则（如"骨折"）时直接进入紧急响应，也跳过路由。
    评估目标是「分诊路由能力」，所以直接调用主 Agent 的 route()——
    它与 dispatch 节点用的是**同一个模型、同一份 PROMPT_ROUTING**，
    路由结果的清洗逻辑（_sanitize_routing）也完全一致。

    Args:
        item: 含 image / symptom / specialty 的字典。

    Returns:
        模型路由到的专科 key 列表（可能为空，表示没匹配到任何专科）。
    """
    global _route_agent
    if _route_agent is None:
        _route_agent = build_main_agent()

    image_rel = item.get("image", "")
    decision = await _route_agent.route(
        user_text=item.get("symptom", ""),
        media=[
            {
                "file_id": uuid.uuid4().hex,
                "kind": "image",
                "name": Path(image_rel).name,
            }
        ],
    )
    return list(decision.specialties or [])


async def evaluate_sign_data() -> dict[str, Any]:
    """跑完整评估：逐条分诊、比对金标、算准确率、写入 ability_map。

    Returns:
        评估结果字典，含 metrics / evaluation_details / per_specialty 等。
    """
    data = load_sign_data()
    if not data:
        logger.warning("sign.json 为空，无法评估")
        return {"metrics": {}, "evaluation_details": []}

    details: list[dict[str, Any]] = []
    per_specialty: dict[str, dict[str, int]] = {}
    # ROC/PR 用：one-vs-rest 展开（每条金标 × 每个专科 → 0/1 标签 + 代理分数）
    roc_labels: list[int] = []
    roc_scores: list[float] = []

    for index, item in enumerate(data, 1):
        golden_name = item.get("specialty", "")
        golden_key = _NAME_TO_KEY.get(golden_name)
        pred_keys = await _predict_one(item)
        pred_names = [_KEY_TO_NAME.get(k, k) for k in pred_keys]

        # 金标 key 出现在模型路由列表里 → 分诊正确
        correct = golden_key is not None and golden_key in pred_keys

        # 展开：金标专科 label=1、其余专科 label=0，分数 = 排名代理分数
        for spec in SPECIALTIES:
            roc_labels.append(1 if spec.key == golden_key else 0)
            roc_scores.append(_proxy_score(pred_keys, spec.key))

        details.append(
            {
                "index": index,
                "image": item.get("image", ""),
                "symptom": item.get("symptom", ""),
                "golden": golden_name,
                "predicted": pred_names,
                "correct": correct,
            }
        )

        # 每个科室的命中统计
        bucket = per_specialty.setdefault(golden_name, {"total": 0, "correct": 0})
        bucket["total"] += 1
        if correct:
            bucket["correct"] += 1

        logger.info(
            "评估进度 %d/%d | 金标=%s 预测=%s 对=%s",
            index, len(data), golden_name, pred_names, correct,
        )

    total = len(data)
    correct_count = sum(1 for d in details if d["correct"])
    triage_accuracy = correct_count / total

    # 复用 ability_map 的 evaluate（对/错 当二分类），accuracy 即分诊准确率
    y_true = [1] * total
    y_pred = [1 if d["correct"] else 0 for d in details]
    result = evaluate(y_true, y_pred, positive=1)

    # 附加评估明细（网页 / 日志查看用）
    result["evaluation_details"] = details
    result["triage_accuracy"] = triage_accuracy
    result["per_specialty"] = {
        name: {
            "total": v["total"],
            "correct": v["correct"],
            "accuracy": v["correct"] / v["total"] if v["total"] else 0.0,
        }
        for name, v in per_specialty.items()
    }

    # ROC/AUC、PR/AUPR：基于排名代理分数（模型 API 无真实概率，见 _proxy_score）
    result["roc_auc"] = compute_roc_auc(roc_labels, roc_scores)
    result["pr_auc"] = compute_pr_auc(roc_labels, roc_scores)

    logger.info(
        "评估完成 | 总数=%d 正确=%d 分诊准确率=%.2f%%",
        total, correct_count, triage_accuracy * 100,
    )

    # 写入 ability_map，8088 端口网页即可看到
    set_result(result)
    return result


# 合并后的 RAG 对比结果 JSON（由 scripts/build_rag_compare_result.py 生成）
RAG_COMPARE_JSON = PROJECT_ROOT / "data" / "evaluation" / "lcmdc" / "rag_model_compare_result.json"


async def evaluate_rag_compare() -> dict[str, Any]:
    """加载「模型能力 + RAG 检索能力」三路对比结果，写入 ability_map 供 8088 展示。

    与 `evaluate_sign_data`（9 条手工金标，需实时调模型）不同，本函数**不调模型**，
    只读取预先由评测脚本算好的量化结果 JSON（实验 A + 实验 B 的合并产物），
    因此启动 8088 页面是秒级的，不会因重新推理 600 条而卡 8~10 分钟。

    结果 JSON 由以下两条命令产出：
        python scripts/eval_rag_channels.py          # 实验 A：纯检索对比（800 条）
        python scripts/eval_model_rag_compare.py     # 实验 B：模型三路对比（每路 200 条）
        python scripts/build_rag_compare_result.py   # 合并成标准结果 JSON

    Returns:
        结果字典（含 model_compare / retrieval_compare）；文件缺失时返回
        「未评估」占位结构，页面会提示如何生成数据，不会崩溃。
    """
    if not RAG_COMPARE_JSON.exists():
        logger.warning(
            "RAG 对比结果缺失：%s | 请先运行 scripts/build_rag_compare_result.py",
            RAG_COMPARE_JSON,
        )
        placeholder = {"evaluation_kind": "none"}
        set_result(placeholder)
        return placeholder

    try:
        with open(RAG_COMPARE_JSON, encoding="utf-8") as f:
            result = json.load(f)
        set_result(result)
        model_compare = result.get("model_compare", {})
        retrieval = result.get("retrieval_compare", {})
        logger.info(
            "RAG 对比结果加载完成 | 三路=%s | 纯检索 vector=%.2f%%",
            list(model_compare.keys()),
            retrieval.get("vector", {}).get("accuracy", 0.0) * 100,
        )
        return result
    except Exception as exc:  # noqa: BLE001 - 展示层容错
        logger.error("加载 RAG 对比结果失败 | %s: %s", type(exc).__name__, exc)
        placeholder = {"evaluation_kind": "none"}
        set_result(placeholder)
        return placeholder


if __name__ == "__main__":
    result = asyncio.run(evaluate_sign_data())
    print("\n=== 分诊评估结果 ===")
    print(f"分诊准确率：{result.get('triage_accuracy', 0) * 100:.2f}%")
    print("各科室命中：", result.get("per_specialty", {}))
    for d in result.get("evaluation_details", []):
        mark = "✓" if d["correct"] else "✗"
        print(f"  {mark} {d['image']} | 金标={d['golden']} 预测={d['predicted']}")
