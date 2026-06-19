"""asyncio.Queue 기반 배치 추론 프로세서."""
import asyncio
import time
from dataclasses import dataclass, field

import numpy as np


BATCH_SIZE = 4        # 최대 배치 크기
BATCH_TIMEOUT = 0.05  # 배치 수집 최대 대기 시간 (초)


@dataclass
class InferenceRequest:
    """단일 추론 요청."""
    tensor: np.ndarray
    future: asyncio.Future = field(default_factory=asyncio.Future)


class BatchProcessor:
    """요청을 수집해 배치로 ORT 추론을 실행합니다."""

    def __init__(self, session, input_name: str, output_name: str) -> None:
        self.session = session
        self.input_name = input_name
        self.output_name = output_name
        self._queue: asyncio.Queue[InferenceRequest] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        """배치 처리 루프를 백그라운드 태스크로 시작합니다."""
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def infer(self, tensor: np.ndarray) -> np.ndarray:
        """큐에 요청을 넣고 결과를 기다립니다."""
        req = InferenceRequest(tensor=tensor)
        await self._queue.put(req)
        return await req.future

    async def _loop(self) -> None:
        """주기적으로 큐를 드레인해 배치 추론을 실행합니다."""
        while True:
            batch: list[InferenceRequest] = []

            # 첫 요청 대기 (블로킹)
            first = await self._queue.get()
            batch.append(first)

            # BATCH_TIMEOUT 동안 추가 요청 수집
            deadline = time.monotonic() + BATCH_TIMEOUT
            while len(batch) < BATCH_SIZE:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    req = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(req)
                except asyncio.TimeoutError:
                    break

            # 배치 텐서 결합 및 추론
            inputs = np.concatenate([r.tensor for r in batch], axis=0)
            loop = asyncio.get_event_loop()
            outputs = await loop.run_in_executor(
                None,
                lambda: self.session.run([self.output_name], {self.input_name: inputs})[0],
            )

            # 결과를 각 요청 Future에 배분
            for i, req in enumerate(batch):
                req.future.set_result(outputs[i : i + 1])
