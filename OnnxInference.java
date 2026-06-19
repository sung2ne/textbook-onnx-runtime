import ai.onnxruntime.*;
import java.util.*;
import java.nio.FloatBuffer;

public class OnnxInference {

    public static void main(String[] args) throws OrtException {

        // 1. 환경 초기화 — 싱글턴
        
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        

        // 2. 세션 생성
        
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(Runtime.getRuntime().availableProcessors());
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        try (OrtSession session = env.createSession("model.onnx", options)) {
        

            // 3. 입출력 이름 확인
            String inputName  = session.getInputNames().iterator().next();
            String outputName = session.getOutputNames().iterator().next();
            System.out.println("입력 이름: " + inputName);
            System.out.println("출력 이름: " + outputName);

            // 4. 입력 텐서 준비
            float[] inputData = new float[1 * 3 * 224 * 224];  // 더미 데이터
            long[]  inputShape = {1, 3, 224, 224};

            
            try (OnnxTensor inputTensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(inputData), inputShape)) {
            

                // 5. 추론 실행
                
                Map<String, OnnxTensor> inputs = new HashMap<>();
                inputs.put(inputName, inputTensor);

                try (OrtSession.Result results = session.run(inputs)) {
                

                    // 6. 결과 읽기
                    float[] output = (float[]) results.get(outputName)
                                                       .get()
                                                       .getValue();

                    int predictedClass = argmax(output);
                    System.out.println("예측 클래스: " + predictedClass);

                } // results 자동 close
            }     // inputTensor 자동 close
        }         // session 자동 close
    }

    private static int argmax(float[] array) {
        int maxIndex = 0;
        for (int i = 1; i < array.length; i++) {
            if (array[i] > array[maxIndex]) maxIndex = i;
        }
        return maxIndex;
    }
}
