import onnx

model = onnx.load("yolov8n.onnx")
onnx.checker.check_model(model)

print(f"opset: {model.opset_import[0].version}")
print(f"입력 이름: {[i.name for i in model.graph.input]}")
print(f"출력 이름: {[o.name for o in model.graph.output]}")

# 입력 shape 확인
for inp in model.graph.input:
    shape = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
    print(f"  {inp.name}: {shape}")
