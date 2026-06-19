import ai.onnxruntime.*;
import android.content.Context;
import java.io.*;

public class InferenceHelper {

    private final OrtSession session;
    private final OrtEnvironment env;

    
    public InferenceHelper(Context context) throws OrtException, IOException {
        env = OrtEnvironment.getEnvironment();

        // assets에서 모델을 byte[]로 읽기
        InputStream is = context.getAssets().open("model.onnx");
        byte[] modelBytes = is.readAllBytes();
        is.close();

        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        session = env.createSession(modelBytes, options);
    }
    

    public float[] predict(float[] inputData) throws OrtException {
        long[] inputShape = {1, 3, 224, 224};
        String inputName  = session.getInputNames().iterator().next();

        try (OnnxTensor tensor = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(inputData), inputShape)) {

            Map<String, OnnxTensor> inputs = Map.of(inputName, tensor);

            try (OrtSession.Result results = session.run(inputs)) {
                return (float[]) results.get(0).getValue();
            }
        }
    }

    public void close() {
        try { session.close(); } catch (OrtException ignored) {}
    }
}
