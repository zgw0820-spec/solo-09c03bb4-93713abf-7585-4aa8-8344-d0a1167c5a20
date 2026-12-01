"""备路全局在途名额（信号量）。

- 进程级全局上限，所有请求共享；
- 名额在"本地回源结束"时才释放：即备路请求拿到完整结果、失败或被超时取消之后，
  而不是客户端已经从主路拿到结果的时候；
- 名额用完时不阻塞主路，主路照常查询（调用方决定是否等待名额）；
- 排队等待名额同样受调用方给出的总时限约束：等待超时或被外部取消时，
  直接退出排队、不补发、不占用名额；
- 主路先成功时，调用方可取消仍在排队的备路任务，本器负责让它干净地退出队列。
"""
from __future__ import annotations

import asyncio
import contextlib
import time


class BackupSlotLimiter:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._sem = asyncio.Semaphore(limit)
        self.inflight = 0   # 已拿到名额、回源进行中
        self.waiting = 0    # 等待名额的补发请求
        self._lock = asyncio.Lock()
        # 观测用：最近一次名额耗尽的时间戳与累计次数
        self.last_exhausted_at: float | None = None
        self.exhausted_events = 0
        # 观测用：未拿到名额就退出排队的累计次数（等待超时 / 主路成功被撤销）
        self.abandoned_waiters = 0

    @contextlib.asynccontextmanager
    async def acquire_slot(self, wait_timeout: float | None = None):
        """获取一个备路名额。

        wait_timeout 给定时，排队等待最多这么多秒（调用方传"接单起算的剩余
        总时限"）；超时抛 asyncio.TimeoutError，退出排队且不占用名额。
        等待期间被 cancel 同样干净退出队列。
        """
        async with self._lock:
            if self.inflight >= self._limit:
                self.last_exhausted_at = time.time()
                self.exhausted_events += 1
            self.waiting += 1

        try:
            if wait_timeout is None:
                await self._sem.acquire()
            else:
                # wait_for 超时/被取消时会连带取消 sem.acquire()，
                # Semaphore 会把该等待者从 FIFO 队列中移除。
                await asyncio.wait_for(
                    self._sem.acquire(),
                    timeout=max(wait_timeout, 0.0),
                )
        except BaseException:
            # 未拿到名额（等待超时 / 等待期间被外部取消）：
            # 退出排队，绝不能释放一个不属于自己的名额。
            async with self._lock:
                self.waiting -= 1
                self.abandoned_waiters += 1
            raise

        # 走到这里信号量许可必然已持有，此后任何异常都要释放它
        async with self._lock:
            self.waiting -= 1
            self.inflight += 1
        try:
            yield
        finally:
            # 名额只在本地回源实际结束（成功/失败/取消）后释放
            async with self._lock:
                self.inflight -= 1
            self._sem.release()

    def stats(self) -> dict:
        return {
            "limit": self._limit,
            "inflight": self.inflight,
            "waiting": self.waiting,
            "last_exhausted_at": self.last_exhausted_at,
            "exhausted_events": self.exhausted_events,
            "abandoned_waiters": self.abandoned_waiters,
        }
