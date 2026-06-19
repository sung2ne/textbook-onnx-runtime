import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    "classifier.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

# 출력 버퍼 미리 할당 (배치 크기 1, 클래스 수 1000)
output_shape = (1, 1000)
output_ortvalue = ort.OrtValue.ortvalue_from_shape_and_type(
    output_shape, np.float32, "cuda", 0
)

io_binding = session.io_binding()

# 추론 루프 — 매 반복마다 할당 없이 재사용
for i in range(100):
    input_array = np.random.randn(1, 3, 224, 224).astype(np.float32)

    
    input_ortvalue = ort.OrtValue.ortvalue_from_numpy(input_array, "cuda", 0)
    io_binding.bind_ortvalue_input("input", input_ortvalue)

    # 미리 할당한 출력 버퍼를 재사용
    io_binding.bind_ortvalue_output("output", output_ortvalue)
    

    session.run_with_iobinding(io_binding)

    result = output_ortvalue.numpy()
    predicted_class = result.argmax()
    print(f"반복 {i}: 예측 클래스 = {predicted_class}")
