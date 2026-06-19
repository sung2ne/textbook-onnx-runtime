import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("transformer_dynamic.onnx")
input_name = session.get_inputs()[0].name

test_cases = [
    (1, 8),
    (2, 16),
    (4, 32),
    (1, 64),
]

for batch_size, seq_len in test_cases:
    dummy = np.random.randn(batch_size, seq_len, 128).astype(np.float32)
    output = session.run(None, {input_name: dummy})[0]
    print(f"배치 {batch_size}, 시퀀스 {seq_len}: 출력 shape {output.shape}")
