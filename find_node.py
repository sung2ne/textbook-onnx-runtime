import onnx

model = onnx.load("model_with_issue.onnx")

target_op = "Reshape"   # 찾고 싶은 연산자 타입

for node in model.graph.node:
    if node.op_type == target_op:
        print(f"노드: {node.name}")
        print(f"  입력: {list(node.input)}")
        print(f"  출력: {list(node.output)}")
        print(f"  속성: {[attr.name for attr in node.attribute]}")
        print()
