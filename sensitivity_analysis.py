import onnx
from onnxruntime.quantization import quantize_static, QuantType, CalibrationMethod

def get_matmul_nodes(model_path: str) -> list[str]:
    """MinMax 분석 대상 MatMul/Conv 노드 이름 목록 반환."""
    model = onnx.load(model_path)
    return [
        n.name for n in model.graph.node
        if n.op_type in ("MatMul", "Conv") and n.name
    ]

node_names = get_matmul_nodes("resnet18.onnx")

sensitivities: list[tuple[str, float]] = []

for node in node_names:
    # 해당 노드 하나만 제외하고 정적 양자화
    quantize_static(
        model_input="resnet18.onnx",
        model_output=f"tmp_exclude_{node.replace('/', '_')}.onnx",
        calibration_data_reader=reader,          # Ch 05에서 생성한 reader
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy,
        nodes_to_exclude=[node],
    )
    acc = evaluate_top1(
        f"tmp_exclude_{node.replace('/', '_')}.onnx",
        "val_images/", "val_labels.csv"
    )
    sensitivities.append((node, acc))

# 정확도가 가장 높아지는(손실이 줄어드는) 노드부터 정렬
sensitivities.sort(key=lambda x: -x[1])
for name, acc in sensitivities[:5]:
    print(f"{name}: {acc*100:.3f}%")
