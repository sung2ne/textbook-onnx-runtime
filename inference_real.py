from PIL import Image
import torchvision.transforms as T
import numpy as np
import onnxruntime as ort

# ImageNet 전처리 파이프라인
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 이미지 불러오기 및 전처리
img = Image.open("cat.jpg").convert("RGB")
input_tensor = transform(img).unsqueeze(0)  # (1, 3, 224, 224)

# 추론
session = ort.InferenceSession("resnet18.onnx", providers=["CPUExecutionProvider"])
output = session.run(None, {"input": input_tensor.numpy()})

predicted_class = output[0].argmax()
print(f"예측 클래스 인덱스: {predicted_class}")
