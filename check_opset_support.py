import onnxruntime as ort

# ORT 버전 확인
print(f"ORT 버전: {ort.__version__}")

# ONNX 스펙이 정의한 최대 opset 확인
import onnx
print(f"ONNX 라이브러리 버전: {onnx.__version__}")
print(f"ONNX 최대 지원 opset: {onnx.defs.get_schema_version('Add', '')}")
