from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.export(
    format="onnx",
    opset=17,
    dynamic=True,
    imgsz=640,
)

print("변환 완료: yolov8n.onnx")
