import numpy as np
import tensorflow as tf
import onnxruntime as ort

def verify_onnx_vs_tf(
    keras_model: tf.keras.Model,
    onnx_path: str,
    test_input: np.ndarray,
    rtol: float = 1e-3,
    atol: float = 1e-5,
) -> None:
    """TensorFlow 출력과 ORT 출력을 비교합니다."""
    # TensorFlow 추론
    tf_output = keras_model.predict(test_input, verbose=0)

    # ORT 추론
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    ort_output = session.run(None, {input_name: test_input.astype(np.float32)})[0]

    np.testing.assert_allclose(tf_output, ort_output, rtol=rtol, atol=atol)
    print("수치 검증 통과.")
    print(f"  TF 출력 shape: {tf_output.shape}")
    print(f"  ORT 출력 shape: {ort_output.shape}")
    print(f"  최대 절대 오차: {np.abs(tf_output - ort_output).max():.2e}")


if __name__ == "__main__":
    import tensorflow as tf

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation="relu", input_shape=(10,)),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    test_input = np.random.randn(8, 10).astype(np.float32)

    verify_onnx_vs_tf(
        keras_model=model,
        onnx_path="keras_dense.onnx",
        test_input=test_input,
    )
