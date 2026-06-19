import torch
import torchvision

model = torchvision.models.resnet18(weights=None)
model.eval()
dummy = torch.randn(1, 3, 224, 224)


torch.onnx.export(
    model,
    dummy,
    "resnet18_dynamic.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamic_axes={
        "input": {0: "batch_size"},   # 0번 차원(배치)을 동적으로
        "output": {0: "batch_size"},
    },
)

print("동적 shape 모델 저장 완료.")
