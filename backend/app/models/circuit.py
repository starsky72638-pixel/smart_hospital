"""连续超时熔断器（A2 修复，2026-10-01）。

为什么需要
----------
本地 llama-server 的「超时」**不是瞬态错误**。客户端超时后会取消请求，但服务端
只打印 ``cancel task``、**不中断正在跑的生成**（上游 ggml-org/llama.cpp#11414），
于是槽位被占用到该次生成自然结束为止（实测 release 时 ``n_tokens = 2001``）。
后果是一个自我加重的循环：

    一个节点超时        → 该槽位被占满整个生成长度
    后续请求拿不到槽位  → 逐个超时
    每个超时            → 再留下一个新的僵尸槽位

实测（2026-10-01 生产日志）：挂死窗口内「模型调用超时」**54 条**，散落在全部
8 种任务；最后直连 llama-server 发 16 token 也**连续 3 次 90 秒超时**，而
``/api/health`` 一直 200。也就是说：**服务端已经停止服务，但客户端每失败一次
还会再加压一次**，观测行为本身在加重故障。

熔断器的职责只有一件：**连续超时达到阈值后，停止继续下发请求**，
让上层的降级分支接手，而不是让每个新请求都去撞一个已经死掉的槽位。

刻意不做的边界
--------------
- **不重启任何进程**。那是 ``scripts/llama_watchdog.py``（A2-3）的职责，涉及
  kill/拉起服务端，属独立决策，不在本模块内。
- **不改成功路径的任何行为**：只有超时才计数，任何一次拿到回复立即清零。
- **不做跨进程共享**：本地部署为单进程，进程内状态足够；引入外部存储反而
  增加故障点。
"""

from __future__ import annotations

import threading
import time
from typing import Callable

__all__ = ["TimeoutCircuitBreaker"]


class TimeoutCircuitBreaker:
    """进程内的「连续模型超时」熔断器。

    状态机极简，只有三个状态：

        CLOSED（放行）  --连续超时达到阈值-->  OPEN（短路）
        OPEN            --冷却时间到期-->    CLOSED 且计数退一格（半开探测）

    「计数退一格」是半开语义的实现方式：冷却到期后放行**一次**请求，若它仍超时，
    只需再超时一次即重新开路（总计数回到阈值），不会一次性放开一整批请求。

    线程/协程安全：``allow`` 与 ``record_*`` 都在同一把锁内改状态。
    本模块不做 await，不会阻塞事件循环。
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        #: 注入时钟，便于单测直接控制时间流逝，不依赖 sleep。
        self._clock = clock
        self._consecutive = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    # ---- 查询 ----

    def allow(self, *, threshold: int, cooldown: float) -> tuple[bool, str]:
        """是否允许下发请求。

        Returns:
            ``(True, "")`` 放行；``(False, 原因)`` 短路。原因文本会进日志与异常，
            必须自带「为什么」与「等多久」，便于排障时不必翻代码。
        """
        with self._lock:
            if self._opened_at is None:
                return True, ""
            elapsed = self._clock() - self._opened_at
            if elapsed < cooldown:
                return False, (
                    f"已连续 {self._consecutive} 次模型调用超时，熔断中"
                    f"（已持续 {elapsed:.0f}s，{cooldown - elapsed:.0f}s 后放行探测）。"
                    "本地 llama-server 超时后不会中断在跑的生成，继续下发只会"
                    "制造新的僵尸槽位，因此这里直接失败、交由上层降级。"
                )
            # 冷却到期：半开放行一次探测。计数退一格 ⇒ 再超时一次即重新开路。
            self._opened_at = None
            self._consecutive = max(0, threshold - 1)
            return True, ""

    def snapshot(self) -> dict[str, object]:
        """当前状态，供 `/api/health` 或日志观测。"""
        with self._lock:
            return {
                "consecutive_timeouts": self._consecutive,
                "open": self._opened_at is not None,
                "opened_at": self._opened_at,
            }

    # ---- 记账 ----

    def record_timeout(self, *, threshold: int, cooldown: float) -> bool:
        """记一次超时。

        Returns:
            本次是否**刚刚**触发开路（用于只打一次告警，避免刷屏）。
        """
        with self._lock:
            self._consecutive += 1
            if self._opened_at is None and self._consecutive >= max(1, threshold):
                self._opened_at = self._clock()
                return True
            return False

    def record_success(self) -> None:
        """记一次成功：连续超时计数清零。

        只要服务端返回了任何内容（哪怕内容解析失败），就说明它还在服务、
        槽位还在正常释放，因此必须清零——否则会把「一次偶发超时」误记成
        「正在持续挂死」。
        """
        with self._lock:
            self._consecutive = 0
            self._opened_at = None

    def reset(self) -> None:
        """清空状态（测试与配置热更新用）。"""
        with self._lock:
            self._consecutive = 0
            self._opened_at = None
