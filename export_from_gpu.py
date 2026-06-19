import torch

# GPU에서 학습된 모델
model = model.cuda()

# 변환 전에 CPU로 이동
model_cpu = model.cpu()
dummy_input_cpu = torch.randn(1, 3, 224, 224)  # CPU 텐서

torch.onnx.export(
    model_cpu,
    dummy_input_cpu,
    "model.onnx",
    opset_version=17,
)

# 변환 후 다시 GPU로
model = model.cuda()
