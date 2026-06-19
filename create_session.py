import onnxruntime as ort

sess = ort.InferenceSession(
    "resnet18.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

print(f"실제 사용 중인 Provider: {sess.get_providers()}")
print(f"입력 이름: {[i.name for i in sess.get_inputs()]}")
print(f"출력 이름: {[o.name for o in sess.get_outputs()]}")
