import torch
import torchvision.models as models

# ResNet-18 불러오기
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()

# 더미 입력 생성 (배치 1, RGB, 224x224)
dummy_input = torch.randn(1, 3, 224, 224)

# ONNX로 내보내기
torch.onnx.export(
    model,
    dummy_input,
    "resnet18.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamo=False,
)

print("resnet18.onnx 생성 완료")
print("파일 크기:", round(__import__("os").path.getsize("resnet18.onnx") / 1e6, 1), "MB")
