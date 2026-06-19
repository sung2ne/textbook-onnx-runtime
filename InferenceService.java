import ai.onnxruntime.*;
import org.springframework.stereotype.Service;
import java.util.*;
import java.nio.FloatBuffer;

@Service
public class InferenceService {

    private final OrtSession session;
    private final OrtEnvironment env;

    public InferenceService(OrtSession session) {
        this.session = session;
        this.env     = OrtEnvironment.getEnvironment();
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
}
