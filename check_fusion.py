import onnx
from onnxruntime import InferenceSession, SessionOptions, GraphOptimizationLevel

def count_op_types(model_path: str) -> dict:
    model = onnx.load(model_path)
    counts: dict = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts

opts = SessionOptions()
opts.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_EXTENDED
opts.optimized_model_filepath = "model_fused.onnx"

# 세션 로드 시 최적화된 모델이 저장됨
_ = InferenceSession("model.onnx", sess_options=opts)

before = count_op_types("model.onnx")
after  = count_op_types("model_fused.onnx")

print("=== Before ===")
for k, v in sorted(before.items()):
    print(f"  {k}: {v}")

print("=== After ===")
for k, v in sorted(after.items()):
    print(f"  {k}: {v}")
