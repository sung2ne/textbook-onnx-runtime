import onnx

model = onnx.load("resnet18.onnx")

for opset in model.opset_import:
    domain = opset.domain if opset.domain else "ai.onnx (default)"
    print(f"도메인: {domain}, opset 버전: {opset.version}")
