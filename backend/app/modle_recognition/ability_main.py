#用于启动8088端口显示具体量化数据

"""「模型识别能力评估」的独立启动入口（量化数据前端显示）。

与主服务 `app/main.py`（8000 端口，分诊）**完全分离**——两者是**两个
独立的进程**，都可以在 PyCharm 里分别用绿色三角启动：

    main.py          8000  分诊主服务（用户问诊）
    ability_main.py  8088  量化数据前端显示（模型能力 + RAG 检索能力对比）

为什么分开
----------
评估结果存在 `ability_map` 的**进程内变量**里。若把 8088 评估服务用
后台线程并进 main.py，那「单独跑评估脚本」与「main.py 起的 8088」就
不在同一进程，数据传不过去（进程隔离，8088 永远显示「尚未评估」）。

改成**两个独立启动**后，本文件在**自己的进程里**先加载评估结果、再起
8088，结果与展示服务同进程，数据自然可见。

本文件做的事（按顺序）：
    1. 读取 data/evaluation/lcmdc/rag_model_compare_result.json
       （由 scripts/build_rag_compare_result.py 合并实验 A + 实验 B 产出）；
    2. 把结果写入 ability_map（进程内变量）；
    3. 启动 8088 端口网页服务，前端展示量化指标。

8088 页面展示（见 ability_map._build_html）：
    - 模型能力 + RAG 增益三路对比（无RAG / 向量RAG / 混合RAG）：
      核心指标对比表、每类 Recall / F1 分组柱状图、三路混淆矩阵；
    - 纯检索通道命中率对比（vector vs hybrid，无模型，800 条）。

⚠ 不实时调模型
--------------
本入口**不调用真实模型**，只加载预先由评测脚本算好的量化结果 JSON，
因此启动是秒级的，不会因重新推理几百条而卡 8~10 分钟。评测脚本为：

    python scripts/eval_rag_channels.py          # 实验 A：纯检索对比（800 条）
    python scripts/eval_model_rag_compare.py     # 实验 B：模型三路对比（每路 200 条）
    python scripts/build_rag_compare_result.py   # 合并成标准结果 JSON

结果 JSON 缺失时页面显示「尚未评估」并提示如何生成，服务照常启动、不崩溃。

运行方式（任选其一）：
    在 PyCharm 里右键本文件 -> Run 'ability_main'（绿色三角）
    或：cd backend && python -m app.modle_recognition.ability_main
    或：cd backend && python app/modle_recognition/ability_main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# sys.path 处理：本文件位于 backend/app/modle_recognition/ 子目录，
# 直接运行时 sys.path[0] 是这个子目录，`import app.xxx` 会找不到。
# 把 backend/ 插到最前面，并摘掉会遮蔽第三方 `mcp` 包的 backend/app/。
# 必须放在所有 `from app.* import ...` 之前。
# ---------------------------------------------------------------------------
_APP_DIR = Path(__file__).resolve().parent.parent          # backend/app
_BACKEND_DIR = _APP_DIR.parent                              # backend/


def _shadows_local_package(entry: str) -> bool:
    """sys.path 里的这一项是否就是 backend/app/（会遮蔽第三方 mcp 包）。"""
    if not entry:
        return False
    try:
        return Path(entry).resolve() == _APP_DIR
    except OSError:  # 路径非法——当它不存在即可
        return False


sys.path[:] = [p for p in sys.path if not _shadows_local_package(p)]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import asyncio  # noqa: E402

from app.logging_config import get_logger, setup_logging  # noqa: E402
from app.modle_recognition.ability_map import start_server  # noqa: E402
from app.modle_recognition.contact import evaluate_rag_compare  # noqa: E402

setup_logging()
logger = get_logger(__name__)


def _run_evaluation() -> None:
    """加载 RAG 对比量化结果，写进 ability_map。

    结果 JSON 缺失或加载失败**不阻止**展示服务启动，只记一条日志——
    页面此时会显示「尚未评估」，不会崩溃。
    """
    try:
        result = asyncio.run(evaluate_rag_compare())
        model_compare = result.get("model_compare", {})
        retrieval = result.get("retrieval_compare", {})
        logger.info(
            "评估结果加载完成 | 三路=%s | 检索对比 vector=%.2f%% hybrid=%.2f%%",
            list(model_compare.keys()),
            retrieval.get("vector", {}).get("accuracy", 0.0) * 100,
            retrieval.get("hybrid", {}).get("accuracy", 0.0) * 100,
        )
    except Exception as exc:  # noqa: BLE001 - 见 docstring
        logger.error(
            "评估结果加载失败，页面将显示「尚未评估」 | %s: %s",
            type(exc).__name__,
            exc,
        )


def main() -> None:
    """加载评估结果 + 启动 8088 端口展示服务（量化数据前端显示）。"""
    _run_evaluation()
    logger.info("启动模型识别能力评估展示服务 | http://127.0.0.1:8088")
    start_server(host="127.0.0.1", port=8088)


if __name__ == "__main__":
    main()
