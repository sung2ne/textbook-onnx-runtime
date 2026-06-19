import onnxruntime as ort
import numpy as np

providers = ort.get_available_providers()
print(f"사용 가능한 Providers: {providers}")

if "CUDAExecutionProvider" not in providers:
    print("CUDAExecutionProvider를 찾을 수 없습니다.")
    print("CUDA, cuDNN 설치 상태와 onnxruntime-gpu 설치 여부를 확인하세요.")
else:
    print("GPU 추론 환경이 준비됐습니다.")
    # CUDA Provider 세션 옵션 확인
    so = ort.SessionOptions()
    so.log_severity_level = 3  # ERROR만 출력
    print(f"CUDA Provider 우선 순서: {providers[0]}")
