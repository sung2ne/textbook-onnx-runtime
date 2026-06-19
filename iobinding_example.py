import numpy as np
import onnxruntime as ort

# CUDAExecutionProvider로 세션 생성
session = ort.InferenceSession(
    "model.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

# 입력 데이터 준비 (NumPy → OrtValue, CUDA:0)
input_array = np.random.randn(1, 3, 224, 224).astype(np.float32)


# OrtValue를 CUDA:0 장치에 직접 생성
input_ortvalue = ort.OrtValue.ortvalue_from_numpy(input_array, "cuda", 0)


# IOBinding 객체 생성
io_binding = session.io_binding()


# 입력 바인딩: OrtValue를 세션에 연결
io_binding.bind_ortvalue_input("input", input_ortvalue)

# 출력 바인딩: 출력도 CUDA:0에 받음
io_binding.bind_output("output", "cuda")

# 추론 실행 — 데이터가 CPU를 거치지 않음
session.run_with_iobinding(io_binding)

# 결과를 CPU로 가져와 NumPy로 변환
output = io_binding.get_outputs()[0].numpy()


print("출력 shape:", output.shape)
print("출력 dtype:", output.dtype)
