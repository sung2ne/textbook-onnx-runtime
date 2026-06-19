import onnx

model = onnx.load("resnet18_full.onnx")
onnx.checker.check_model(model)
print("모델 검증 통과.")
print(f"opset version: {model.opset_import[0].version}")
print(f"입력: {[i.name for i in model.graph.input]}")
print(f"출력: {[o.name for o in model.graph.output]}")
