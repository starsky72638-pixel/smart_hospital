"""RAG 检索增强模块（对外入口）。

对系统只暴露两个接口函数，其余全部封装在包内：

    - `guideline_for(specialty, query)`  → 专科诊断时检索专科库
    - `routing_evidence_for(query)`      → 主 Agent 路由时检索路由证据库

系统侧调用方式（最小嵌入，不感知内部实现）：

    from app.rag import guideline_for
    guideline = guideline_for("dermatology", "皮肤红疹瘙痒")

两个函数都保证永不抛异常、失败返回空串，因此系统可以放心调用：
RAG 不可用时自动退化为无 RAG 的原有行为。
"""

from __future__ import annotations

from app.rag.retriever import guideline_for, routing_evidence_for

__all__ = ["guideline_for", "routing_evidence_for"]
