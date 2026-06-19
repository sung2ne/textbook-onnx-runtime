from torch.onnx import register_custom_op_symbolic

def my_op_symbolic(g, input):
    return g.op("com.example::MyOp", input)

register_custom_op_symbolic("my_module::my_op", my_op_symbolic, opset_version=17)
