import onnx
from onnx import version_converter

# 기존 모델 로드 (opset 13 가정)
model = onnx.load("model_opset13.onnx")
print(f"변환 전 opset: {model.opset_import[0].version}")

# opset 17로 업그레이드
converted = version_converter.convert_version(model, 17)
print(f"변환 후 opset: {converted.opset_import[0].version}")

onnx.save(converted, "model_opset17.onnx")
print("저장 완료.")
