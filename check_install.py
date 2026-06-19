import onnxruntime as ort
import numpy as np

print(f"ONNX Runtime 버전: {ort.__version__}")
print(f"사용 가능한 Execution Providers: {ort.get_available_providers()}")
print(f"기본 Provider: {ort.get_device()}")

# NumPy 버전도 함께 확인
print(f"NumPy 버전: {np.__version__}")
