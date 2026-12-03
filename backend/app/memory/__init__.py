"""记忆层（对应完善程序文档第 42、43 节）。

第 42 节把记忆分成两类，本包就是这两类，一个文件一类：

    conversation.py   Conversation Memory —— 对话消息本身
    medical.py        Medical Context Memory —— 结构化医疗上下文

为什么要分成两个文件而不是一个「MemoryManager」
------------------------------------------------
因为它们的**生命周期与读取方式完全不同**：

- 对话记忆是**只增不改**的消息流水，按时间读取，用户翻历史时原样展示；
- 医疗上下文是**不断被覆盖更新的结构化事实**（部位、症状、时长、已做过的
  专科分析），每轮问诊开始时要读出来喂给模型。

把它们塞进一个类，最直接的后果是「更新症状」和「追加消息」共享一套读写
接口，调用方迟早会误用——比如把整条消息流水当成症状上下文喂给模型。

⚠ 与 `db/repository.py` 的分工
------------------------------
`repository` 只管「对象 ↔ 表」的转换，**不管事务**；本包在此之上加的是
**记忆语义**：什么该被记住、两轮之间怎么合并、什么绝对不能带进模型上下文。
事务边界仍由 Service 层用 `db.session_scope()` 控制。
"""

from __future__ import annotations

from app.memory.conversation import ConversationMemory, conversation_memory
from app.memory.medical import MedicalContextMemory, medical_context_memory

__all__ = [
    "ConversationMemory",
    "MedicalContextMemory",
    "conversation_memory",
    "medical_context_memory",
]
