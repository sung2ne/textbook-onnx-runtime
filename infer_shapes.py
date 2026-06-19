import onnx

model = onnx.load("resnet18.onnx")

# shape inference 실행
model_inferred = onnx.shape_inference.infer_shapes(model)

# 중간 텐서 shape 확인 (value_info에 채워짐)
print(f"shape 정보가 채워진 중간 텐서 수: {len(model_inferred.graph.value_info)}")

for vi in model_inferred.graph.value_info[:5]:
    t = vi.type.tensor_type
    shape = [d.dim_value for d in t.shape.dim]
    print(f"  {vi.name}: shape={shape}")
