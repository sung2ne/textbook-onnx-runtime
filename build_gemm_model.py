import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

# 입력: x(batch, 4), 출력: y(batch, 2)
X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 4])
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 2])

# 가중치 초기화 (numpy → TensorProto)
W_np = np.random.randn(4, 2).astype(np.float32)
b_np = np.zeros(2, dtype=np.float32)

W_tensor = numpy_helper.from_array(W_np, name="W")
b_tensor = numpy_helper.from_array(b_np, name="b")

# Gemm 노드: Y = X @ W + b
gemm_node = helper.make_node(
    op_type="Gemm",
    inputs=["X", "W", "b"],
    outputs=["Y"],
    name="gemm_0",
    alpha=1.0,
    beta=1.0,
    transA=0,
    transB=0,
)

graph = helper.make_graph(
    nodes=[gemm_node],
    name="gemm_graph",
    inputs=[X],
    outputs=[Y],
    initializer=[W_tensor, b_tensor],
)

model = helper.make_model(
    graph,
    opset_imports=[helper.make_opsetid("", 17)],
)
model.ir_version = 10

onnx.checker.check_model(model)
onnx.save(model, "gemm.onnx")
print("gemm.onnx 저장 완료.")
