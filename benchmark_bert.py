import time
import numpy as np
from onnxruntime import InferenceSession, SessionOptions, GraphOptimizationLevel

def bench_bert(model_path: str, runs: int = 100) -> float:
    opts = SessionOptions()
    opts.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    sess = InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    feed = {
        "input_ids":      np.ones((1, 128), dtype=np.int64),
        "attention_mask": np.ones((1, 128), dtype=np.int64),
    }
    for _ in range(10):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, feed)
    return (time.perf_counter() - t0) / runs * 1000

ms_orig = bench_bert("bert.onnx")
ms_opt  = bench_bert("bert_optimized.onnx")
print(f"원본:       {ms_orig:.2f} ms")
print(f"ORT-Opt:    {ms_opt:.2f} ms  ({ms_orig/ms_opt:.2f}× 빠름)")
