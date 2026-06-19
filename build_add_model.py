import onnx
from onnx import helper, TensorProto

# 1. 입출력 텐서 선언
X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 3])
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 3])
Z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [None, 3])

# 2. Add 노드 생성
add_node = helper.make_node(
    op_type="Add",
    inputs=["X", "Y"],
    outputs=["Z"],
    name="add_node_0",
)

# 3. 그래프 조립
graph = helper.make_graph(
    nodes=[add_node],
    name="add_graph",
    inputs=[X, Y],
    outputs=[Z],
)

# 4. 모델 생성 (opset 17)
model = helper.make_model(
    graph,
    opset_imports=[helper.make_opsetid("", 17)],
)
model.ir_version = 10

# 5. 유효성 검사 + 저장
onnx.checker.check_model(model)
onnx.save(model, "add.onnx")
print("add.onnx 저장 완료.")
