import numpy as np
import onnxruntime as ort
import time

sess = ort.InferenceSession("resnet18.onnx", providers=["CPUExecutionProvider"])
dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)

# Warmup — 3회 실행
print("Warmup 시작...")
for i in range(3):
    _ = sess.run(None, {"input": dummy_input})
print("Warmup 완료.")

# 실제 측정
times = []
for _ in range(20):
    start = time.perf_counter()
    _ = sess.run(None, {"input": dummy_input})
    times.append((time.perf_counter() - start) * 1000)

avg_ms = sum(times) / len(times)
print(f"평균 추론 시간: {avg_ms:.2f} ms")
