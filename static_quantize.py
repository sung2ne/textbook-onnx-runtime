from onnxruntime.quantization import CalibrationMethod

# Percentile 사용 예시 — percentile 범위 지정 필요
quantize_static(
    model_input="resnet18.onnx",
    model_output="resnet18_static_pct_q.onnx",
    calibration_data_reader=reader,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    calibrate_method=CalibrationMethod.Percentile,
    extra_options={"ActivationSymmetric": False, "CalibPercentile": 99.99},
)
