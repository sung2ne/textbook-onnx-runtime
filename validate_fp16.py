import numpy as np
from onnxruntime import InferenceSession

sess_fp32 = InferenceSession("bert_optimized.onnx",     providers=["CPUExecutionProvider"])
sess_fp16 = InferenceSession("bert_optimized_fp16.onnx", providers=["CUDAExecutionProvider"])

feed = {
    "input_ids":      np.ones((1, 128), dtype=np.int64),
    "attention_mask": np.ones((1, 128), dtype=np.int64),
}

out_fp32 = sess_fp32.run(None, feed)[0]
out_fp16 = sess_fp16.run(None, feed)[0].astype(np.float32)

np.testing.assert_allclose(
    out_fp32, out_fp16,
    rtol=1e-2,   # FP16 허용 오차는 FP32보다 완화
    atol=1e-2,
    err_msg="FP16 출력이 FP32와 허용 오차를 벗어납니다.",
)
print("FP16 정밀도 검증 통과")
