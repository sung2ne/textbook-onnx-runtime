from onnxruntime.quantization import quantize_static, QuantType, CalibrationMethod

SENSITIVE_NODES = [
    "/layer4/layer4.1/conv1/Conv",
    "/layer4/layer4.1/conv2/Conv",
]

quantize_static(
    model_input="resnet18.onnx",
    model_output="resnet18_static_q_selective.onnx",
    calibration_data_reader=reader,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    calibrate_method=CalibrationMethod.Entropy,
    nodes_to_exclude=SENSITIVE_NODES,
)
