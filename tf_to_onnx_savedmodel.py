import tensorflow as tf
import tf2onnx
import onnx

def convert_savedmodel_to_onnx(
    saved_model_dir: str,
    output_path: str,
    opset: int = 17,
) -> None:
    """SavedModel 디렉토리를 ONNX로 변환합니다."""
    model_proto, _ = tf2onnx.convert.from_saved_model(
        saved_model_dir,
        opset=opset,
        output_path=output_path,
    )
    print(f"변환 완료: {output_path}")
    print(f"  입력: {[i.name for i in model_proto.graph.input]}")
    print(f"  출력: {[o.name for o in model_proto.graph.output]}")


if __name__ == "__main__":
    # 예제용 SavedModel 생성
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation="relu", input_shape=(10,)),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.save("./saved_model_example")

    convert_savedmodel_to_onnx(
        saved_model_dir="./saved_model_example",
        output_path="keras_dense.onnx",
    )
