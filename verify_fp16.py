import numpy as np
import torch
import onnxruntime as ort


def verify_onnx_fp16(
    torch_model: torch.nn.Module,
    onnx_fp16_path: str,
    input_shape: tuple,
    n_samples: int = 10,
    rtol: float = 1e-2,
    atol: float = 1e-3,
) -> dict:
    """FP16 ONNX 모델을 FP32 PyTorch와 비교 검증합니다."""
    torch_model.eval()
    session = ort.InferenceSession(onnx_fp16_path)
    input_name = session.get_inputs()[0].name

    max_abs_errors = []

    for _ in range(n_samples):
        # ORT FP16 모델은 FP16 입력을 기대함
        dummy = torch.randn(*input_shape)
        dummy_fp16 = dummy.numpy().astype(np.float16)

        with torch.no_grad():
            pt_out = torch_model(dummy).numpy().astype(np.float32)

        ort_out = session.run(None, {input_name: dummy_fp16})[0].astype(np.float32)

        abs_err = np.abs(pt_out - ort_out).max()
        max_abs_errors.append(float(abs_err))

        np.testing.assert_allclose(pt_out, ort_out, rtol=rtol, atol=atol)

    return {
        "samples": n_samples,
        "max_abs_error": max(max_abs_errors),
        "rtol_used": rtol,
        "atol_used": atol,
        "passed": True,
    }
