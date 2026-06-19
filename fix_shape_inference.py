import onnx
from onnx import shape_inference

model = onnx.load("model_with_issue.onnx")
inferred_model = shape_inference.infer_shapes(model)
onnx.save(inferred_model, "model_inferred.onnx")
print("shape inference 완료.")
