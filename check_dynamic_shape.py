import onnx

model = onnx.load("resnet18.onnx")

for inp in model.graph.input:
    t = inp.type.tensor_type
    dims = []
    for d in t.shape.dim:
        if d.dim_param:          # 동적 차원 (이름으로 표현)
            dims.append(d.dim_param)
        elif d.dim_value > 0:   # 정적 차원
            dims.append(d.dim_value)
        else:
            dims.append("?")
    print(f"{inp.name}: {dims}")
