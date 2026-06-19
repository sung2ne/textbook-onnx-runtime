import onnx

model = onnx.load("resnet18.onnx")
model = onnx.shape_inference.infer_shapes(model)
onnx.save(model, "resnet18_inferred.onnx")
