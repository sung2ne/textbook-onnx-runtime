
def bench(path: str, runs: int = 200) -> float:
    opts = SessionOptions()
    opts.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    sess = InferenceSession(path, sess_options=opts)
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(20):
        sess.run(None, {"input": x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"input": x})
    return (time.perf_counter() - t0) / runs * 1000

ms_orig   = bench("resnet18.onnx")
ms_dyn    = bench("resnet18_dynamic_q.onnx")
ms_static = bench("resnet18_static_q.onnx")

print(f"원본:      {ms_orig:.2f} ms")
print(f"Dynamic:   {ms_dyn:.2f} ms  ({ms_orig/ms_dyn:.2f}×)")
print(f"Static:    {ms_static:.2f} ms  ({ms_orig/ms_static:.2f}×)")
