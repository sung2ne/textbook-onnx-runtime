import numpy as np
import torch
import onnx
import onnxruntime as ort
from ultralytics import YOLO


def export_and_verify(
    model_path: str = "yolov8n.pt",
    output_path: str = "yolov8n.onnx",
    opset: int = 17,
    imgsz: int = 640,
    atol: float = 1e-4,
) -> None:
    """YOLOv8을 ONNX로 변환하고 수치 동치성을 검증합니다."""
    # 1. 변환
    yolo = YOLO(model_path)
    yolo.export(format="onnx", opset=opset, dynamic=True, imgsz=imgsz)
    print(f"변환 완료: {output_path}")

    # 2. 구조 검증
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print(f"구조 검증 통과 (opset {onnx_model.opset_import[0].version})")

    # 3. ORT 추론 테스트
    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    ort_out = session.run(None, {input_name: dummy})[0]
    print(f"ORT 출력 shape: {ort_out.shape}")

    # 4. PyTorch vs ORT 수치 비교
    yolo.model.eval()
    with torch.no_grad():
        pt_out = yolo.model(torch.from_numpy(dummy))[0].numpy()

    np.testing.assert_allclose(pt_out, ort_out, atol=atol, rtol=atol)
    max_diff = np.abs(pt_out - ort_out).max()
    print(f"수치 비교 통과 (최대 차이: {max_diff:.2e})")


if __name__ == "__main__":
    export_and_verify()
