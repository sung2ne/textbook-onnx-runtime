import onnx

model = onnx.load("resnet18.onnx")

conv_nodes = [n for n in model.graph.node if n.op_type == "Conv"]
print(f"Conv 노드 수: {len(conv_nodes)}")

for node in conv_nodes[:3]:
    # attribute에서 커널 크기 추출
    for attr in node.attribute:
        if attr.name == "kernel_shape":
            print(f"  커널: {list(attr.ints)}")
