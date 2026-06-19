import onnx

model = onnx.load("resnet18.onnx")

try:
    onnx.checker.check_model(model)
    print("모델 유효성 검사 통과.")
except onnx.checker.ValidationError as e:
    print(f"유효성 오류: {e}")
