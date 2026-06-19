import onnx

def count_nodes(model_path: str) -> dict:
    model = onnx.load(model_path)
    counts: dict = {}
    for n in model.graph.node:
        counts[n.op_type] = counts.get(n.op_type, 0) + 1
    return counts

before = count_nodes("bert.onnx")
after  = count_nodes("bert_optimized.onnx")

print("=== Attention 관련 노드 변화 ===")
for op in ["MatMul", "Softmax", "Reshape", "Transpose", "Attention"]:
    b = before.get(op, 0)
    a = after.get(op, 0)
    if b or a:
        print(f"  {op:15s}: {b:3d} → {a:3d}")
