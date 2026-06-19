import torch
import torchvision.models as models
import numpy as np
import onnxruntime as ort

# 1. PyTorch 모델 생성 (사전 학습 가중치 포함)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()

# 2. 더미 입력 생성 (배치 1, RGB, 224x224)
dummy = torch.randn(1, 3, 224, 224)

# 3. ONNX 파일로 내보내기
torch.onnx.export(
    model,
    dummy,
    "resnet18.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamo=False,
)
print("ONNX 내보내기 완료: resnet18.onnx")

# 4. ONNX Runtime 세션 생성
session = ort.InferenceSession(
    "resnet18.onnx",
    providers=["CPUExecutionProvider"],
)

# 5. 추론 실행
output = session.run(
    output_names=None,          # None이면 모든 출력 반환
    input_feed={"input": dummy.numpy()},
)

print("추론 완료:", output[0].shape)  # (1, 1000)
print("최고 확률 클래스:", output[0].argmax())
