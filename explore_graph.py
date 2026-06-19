import onnx

model = onnx.load("resnet18.onnx")
graph = model.graph

print(f"=== 모델 정보 ===")
print(f"IR 버전: {model.ir_version}")
print(f"opset 버전: {model.opset_import[0].version}")
print(f"모델 생성 도구: {model.producer_name}")
print()

print(f"=== 그래프 요약 ===")
print(f"총 노드 수: {len(graph.node)}")
print(f"initializer 수 (가중치): {len(graph.initializer)}")
print(f"그래프 입력: {[i.name for i in graph.input]}")
print(f"그래프 출력: {[o.name for o in graph.output]}")
print()

print(f"=== 노드 목록 (처음 10개) ===")
for i, node in enumerate(graph.node[:10]):
    print(f"[{i:03d}] op={node.op_type:15s} "
          f"in={list(node.input)[:2]} "
          f"out={list(node.output)}")
