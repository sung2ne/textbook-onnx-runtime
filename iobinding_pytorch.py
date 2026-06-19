import numpy as np
import onnxruntime as ort
import torch

session = ort.InferenceSession(
    "model.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

# PyTorch 텐서를 GPU에 생성
torch_input = torch.randn(1, 3, 224, 224, device="cuda:0")

io_binding = session.io_binding()


# PyTorch 텐서의 GPU 메모리를 직접 바인딩
io_binding.bind_input(
    name="input",
    device_type="cuda",
    device_id=0,
    element_type=np.float32,
    shape=tuple(torch_input.shape),
    buffer_ptr=torch_input.data_ptr(),  # GPU 메모리 포인터 직접 전달
)
io_binding.bind_output("output", "cuda")


session.run_with_iobinding(io_binding)

# 출력도 PyTorch 텐서로 받아 후처리
output_ortvalue = io_binding.get_outputs()[0]
# OrtValue → PyTorch 텐서 변환 (여전히 복사 발생, 필요한 경우에만)
output_tensor = torch.from_numpy(output_ortvalue.numpy()).to("cuda:0")
