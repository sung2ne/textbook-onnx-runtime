import onnx
from onnx import TensorProto

model = onnx.load("resnet18.onnx")

dtype_map = {v: k for k, v in TensorProto.DataType.items()}

print("=== 그래프 입력 텐서 ===")
for inp in model.graph.input:
    t = inp.type.tensor_type
    dtype_name = dtype_map.get(t.elem_type, "unknown")
    shape = [
        d.dim_value if d.dim_value > 0 else "?" 
        for d in t.shape.dim
    ]
    print(f"  이름: {inp.name}, dtype: {dtype_name}, shape: {shape}")
