"""数据访问层（对应完善程序文档第 45 节）。

文档第 45 节要求至少存在四类数据：

    用户数据     —— users
    会话数据     —— sessions / messages
    医疗分析数据 —— symptom_records / analyses / analysis_results
    文件数据     —— files

本包分为三层，依赖单向向下：`repository.py` → `models.py` → `engine.py`。
Service 层只调用 repository，不直接写 SQL；Agent 层不接触数据库（第 53 节：
子 Agent 不管理用户会话）。
"""

from __future__ import annotations

from app.db.engine import (
    dispose_engine,
    get_engine,
    get_sessionmaker,
    init_database,
    render_schema_sql,
    session_scope,
)

__all__ = [
    "dispose_engine",
    "get_engine",
    "get_sessionmaker",
    "init_database",
    "render_schema_sql",
    "session_scope",
]
