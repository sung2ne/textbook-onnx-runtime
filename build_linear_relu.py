import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 4])
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 2])

W_np = np.random.randn(4, 2).astype(np.float32)
b_np = np.zeros(2, dtype=np.float32)
W_tensor = numpy_helper.from_array(W_np, name="W")
b_tensor = numpy_helper.from_array(b_np, name="b")

gemm_node = helper.make_node(
    "Gemm",
    inputs=["X", "W", "b"],
    outputs=["hidden"],   # 중간 텐서 이름
    name="gemm_0",
)

relu_node = helper.make_node(
    "Relu",
    inputs=["hidden"],    # 이름으로 연결
    outputs=["Y"],
    name="relu_0",
)

graph = helper.make_graph(
    nodes=[gemm_node, relu_node],
    name="linear_relu",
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
onnx.save(model, "linear_relu.onnx")
print("linear_relu.onnx 저장 완료.")
