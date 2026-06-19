import numpy as np
import onnxruntime as ort

class ZeroCopyInferenceSession:
    """IOBinding을 활용한 zero-copy 추론 세션."""

    def __init__(self, model_path: str, input_shape: tuple, output_shape: tuple):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.io_binding = self.session.io_binding()

        
        # 입출력 버퍼 미리 할당
        self.input_ortvalue = ort.OrtValue.ortvalue_from_shape_and_type(
            input_shape, np.float32, "cuda", 0
        )
        self.output_ortvalue = ort.OrtValue.ortvalue_from_shape_and_type(
            output_shape, np.float32, "cuda", 0
        )
        

        # 바인딩은 한 번만 설정
        self.io_binding.bind_ortvalue_input("input", self.input_ortvalue)
        self.io_binding.bind_ortvalue_output("output", self.output_ortvalue)

    def infer(self, input_array: np.ndarray) -> np.ndarray:
        # 기존 OrtValue 버퍼에 데이터 복사 (GPU 메모리 재사용)
        new_ortvalue = ort.OrtValue.ortvalue_from_numpy(input_array, "cuda", 0)
        self.io_binding.bind_ortvalue_input("input", new_ortvalue)

        self.session.run_with_iobinding(self.io_binding)
        return self.output_ortvalue.numpy()


# 사용 예시
pipeline = ZeroCopyInferenceSession(
    model_path="classifier.onnx",
    input_shape=(1, 3, 224, 224),
    output_shape=(1, 1000),
)

frame = np.random.randn(1, 3, 224, 224).astype(np.float32)
result = pipeline.infer(frame)
print("예측:", result.argmax())
