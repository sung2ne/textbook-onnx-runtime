import numpy as np
import onnxruntime as ort

FP32_MODEL = "models/classifier_fp32.onnx"
INT8_MODEL = "models/classifier_int8.onnx"

# 허용 정확도 하락 임계값 (절댓값)
ACCURACY_DROP_THRESHOLD = 0.02   # FP32 대비 2% 이내 허용


def run_accuracy(model_path: str, images: np.ndarray, labels: np.ndarray) -> float:
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: images})[0]
    preds = np.argmax(outputs, axis=1)
    return float(np.mean(preds == labels))


def test_quantization_accuracy_regression(validation_data):
    images, labels = validation_data

    fp32_acc = run_accuracy(FP32_MODEL, images, labels)
    int8_acc = run_accuracy(INT8_MODEL, images, labels)

    drop = fp32_acc - int8_acc
    print(f"FP32: {fp32_acc:.4f}, INT8: {int8_acc:.4f}, drop: {drop:.4f}")

    assert drop <= ACCURACY_DROP_THRESHOLD, (
        f"정확도 회귀 감지: {drop:.4f} > 허용 {ACCURACY_DROP_THRESHOLD}. "
        "양자화 설정을 재검토하세요."
    )
