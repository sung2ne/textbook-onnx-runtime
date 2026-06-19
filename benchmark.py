import time
import timeit
import numpy as np
import torch
import torchvision.models as models
import onnxruntime as ort

# ─── 공통 설정 ───────────────────────────────────────────────
WARMUP = 10
REPEATS = 100
INPUT_SHAPE = (1, 3, 224, 224)
ONNX_PATH = "resnet18.onnx"

# ─── 모델 준비 ───────────────────────────────────────────────
print("모델 준비 중...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()

dummy_torch = torch.randn(*INPUT_SHAPE)
dummy_numpy = dummy_torch.numpy()

# ONNX 파일이 없으면 생성
import os
if not os.path.exists(ONNX_PATH):
    torch.onnx.export(
        model, dummy_torch, ONNX_PATH,
        input_names=["input"], output_names=["output"],
        opset_version=17, dynamo=False,
    )
    print(f"  {ONNX_PATH} 생성 완료")


# ─── 1. PyTorch Eager 모드 ───────────────────────────────────
def bench_pytorch_eager():
    with torch.no_grad():
        _ = model(dummy_torch)

for _ in range(WARMUP):
    bench_pytorch_eager()

t_eager = timeit.timeit(bench_pytorch_eager, number=REPEATS) / REPEATS * 1000
print(f"\nPyTorch Eager:   {t_eager:.2f} ms/req")


# ─── 2. PyTorch compile 모드 ─────────────────────────────────
# torch.compile은 Python 3.12 + PyTorch 2.x 필요
try:
    compiled_model = torch.compile(model, mode="reduce-overhead")

    def bench_pytorch_compile():
        with torch.no_grad():
            _ = compiled_model(dummy_torch)

    # compile은 첫 몇 번의 실행에서 컴파일됨
    for _ in range(WARMUP):
        bench_pytorch_compile()

    t_compile = timeit.timeit(bench_pytorch_compile, number=REPEATS) / REPEATS * 1000
    print(f"PyTorch compile: {t_compile:.2f} ms/req")
except Exception as e:
    t_compile = None
    print(f"PyTorch compile: 지원되지 않는 환경 ({e})")


# ─── 3. ONNX Runtime ─────────────────────────────────────────
session = ort.InferenceSession(
    ONNX_PATH,
    providers=["CPUExecutionProvider"],
)
input_name = session.get_inputs()[0].name

def bench_onnxruntime():
    _ = session.run(None, {input_name: dummy_numpy})

for _ in range(WARMUP):
    bench_onnxruntime()

t_ort = timeit.timeit(bench_onnxruntime, number=REPEATS) / REPEATS * 1000
print(f"ONNX Runtime:    {t_ort:.2f} ms/req")


# ─── 결과 요약 ───────────────────────────────────────────────
print("\n" + "=" * 45)
print(f"{'방식':<20} {'ms/req':>10} {'배수':>10}")
print("-" * 45)
print(f"{'PyTorch Eager':<20} {t_eager:>10.2f} {'1.00x':>10}")
if t_compile is not None:
    ratio_c = t_eager / t_compile
    print(f"{'PyTorch compile':<20} {t_compile:>10.2f} {ratio_c:>9.2f}x")
ratio_ort = t_eager / t_ort
print(f"{'ONNX Runtime':<20} {t_ort:>10.2f} {ratio_ort:>9.2f}x")
print("=" * 45)
print(f"\n측정 조건: input {INPUT_SHAPE}, CPU, warmup={WARMUP}, repeats={REPEATS}")
