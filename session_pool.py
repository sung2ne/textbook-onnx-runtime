import onnxruntime as ort

class SessionPool:
    def __init__(self, model_path: str, pool_size: int = 4):
        self._pool = [
            ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            for _ in range(pool_size)
        ]
        self._idx = 0

    def get(self) -> ort.InferenceSession:
        sess = self._pool[self._idx % len(self._pool)]
        self._idx += 1
        return sess
