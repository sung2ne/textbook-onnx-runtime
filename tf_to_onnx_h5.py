import tensorflow as tf
import tf2onnx
import onnx

def convert_h5_to_onnx(
    h5_path: str,
    output_path: str,
    opset: int = 17,
) -> None:
    """Keras H5 모델을 ONNX로 변환합니다."""
    keras_model = tf.keras.models.load_model(h5_path)

    input_signature = [
        tf.TensorSpec(
            shape=keras_model.input_shape,
            dtype=tf.float32,
            name="input",
        )
    ]

    model_proto, _ = tf2onnx.convert.from_keras(
        keras_model,
        input_signature=input_signature,
        opset=opset,
        output_path=output_path,
    )
    print(f"변환 완료: {output_path}")


if __name__ == "__main__":
    # 예제용 H5 모델 생성
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation="relu", input_shape=(10,)),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.save("model_example.h5")

    convert_h5_to_onnx(
        h5_path="model_example.h5",
        output_path="keras_dense_h5.onnx",
    )
