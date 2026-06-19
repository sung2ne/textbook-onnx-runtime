import time
import numpy as np
from onnxruntime import InferenceSession, SessionOptions, GraphOptimizationLevel

def make_session(model_path: str, level: GraphOptimizationLevel) -> InferenceSession:
    opts = SessionOptions()
    opts.graph_optimization_level = level
    return InferenceSession(model_path, sess_options=opts)

dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
RUNS = 200

for label, level in [
    ("DISABLE",  GraphOptimizationLevel.ORT_DISABLE_ALL),
    ("BASIC",    GraphOptimizationLevel.ORT_ENABLE_BASIC),
    ("EXTENDED", GraphOptimizationLevel.ORT_ENABLE_EXTENDED),
    ("ALL",      GraphOptimizationLevel.ORT_ENABLE_ALL),
]:
    sess = make_session("model.onnx", level)
    # 웜업
    for _ in range(10):
        sess.run(None, {"input": dummy})
    # 측정
    t0 = time.perf_counter()
    for _ in range(RUNS):
        sess.run(None, {"input": dummy})
    elapsed = (time.perf_counter() - t0) / RUNS * 1000
    print(f"{label:10s}: {elapsed:.2f} ms/iter")
