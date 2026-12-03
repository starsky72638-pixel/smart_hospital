"""Service 层（对应完善程序文档第 7.2 节）。

职责边界：**业务编排**——一个用例从入口到落库的完整过程。

    用户/会话    session_service.py       登录、建会话、列历史
    一轮问诊     conversation_service.py  跑图 + 落库 + 组装响应
    文件         file_service.py          上传校验、落盘、登记
    图的执行     agent_service.py         State 组装、Trace 绑定、流式推送

第 7.2 节的三层分工在这里最能看出来：

    API 层     只做参数校验与响应组装，不碰数据库、不碰模型
    Service 层 组合记忆层 / 图 / 仓储，**持有事务边界**
    Graph 层   纯计算：给定状态，产出状态，不碰数据库

`agent_service` 单独拆出来，是因为「怎么调图」和「一轮问诊业务上要做什么」
是两件会分别变化的事：将来接入第 57 节的评估体系要在图外面挂评测钩子，
接第 71/72 节的更多科室要改的是 `conversation_service` 怎么读结果，
两边互不影响。图本身（`graph/`）在这两种情况下都不用动。
"""

from __future__ import annotations

from app.services.agent_service import AgentService, TurnOutcome, agent_service
from app.services.conversation_service import ConversationService, conversation_service
from app.services.file_service import FileService, file_service
from app.services.session_service import SessionService, session_service

__all__ = [
    "AgentService",
    "ConversationService",
    "FileService",
    "SessionService",
    "TurnOutcome",
    "agent_service",
    "conversation_service",
    "file_service",
    "session_service",
]
