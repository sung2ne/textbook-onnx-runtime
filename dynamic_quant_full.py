import os
import time
import numpy as np
import torch
import torchvision.models as models
from onnxruntime import InferenceSession, SessionOptions, GraphOptimizationLevel
from onnxruntime.quantization import quantize_dynamic, QuantType

# ── 1. ONNX 내보내기 ────────────────────────────────────────────────────────
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()

dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model, dummy,
    "resnet18.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
)
print("ONNX 내보내기 완료")

# ── 2. 동적 양자화 ──────────────────────────────────────────────────────────
quantize_dynamic(
    model_input="resnet18.onnx",
    model_output="resnet18_dynamic_q.onnx",
    weight_type=QuantType.QInt8,
)
print("동적 양자화 완료")

# ── 3. 파일 크기 비교 ───────────────────────────────────────────────────────
size_orig = os.path.getsize("resnet18.onnx") / 1e6
size_quant = os.path.getsize("resnet18_dynamic_q.onnx") / 1e6
print(f"원본 모델:      {size_orig:.1f} MB")
print(f"동적 양자화:    {size_quant:.1f} MB  ({size_quant/size_orig*100:.0f}%)")

# ── 4. 추론 속도 비교 ───────────────────────────────────────────────────────
def make_session(path: str) -> InferenceSession:
    opts = SessionOptions()
    opts.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    return InferenceSession(path, sess_options=opts)

def benchmark(session: InferenceSession, runs: int = 200) -> float:
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(20):
        session.run(None, {"input": x})
    t0 = time.perf_counter()
    for _ in range(runs):
        session.run(None, {"input": x})
    return (time.perf_counter() - t0) / runs * 1000

sess_orig  = make_session("resnet18.onnx")
sess_quant = make_session("resnet18_dynamic_q.onnx")

ms_orig  = benchmark(sess_orig)
ms_quant = benchmark(sess_quant)

print(f"\n추론 속도 (1장, CPU):")
print(f"  원본:      {ms_orig:.2f} ms")
print(f"  동적 양자화: {ms_quant:.2f} ms  ({ms_orig/ms_quant:.2f}× 빠름)")
