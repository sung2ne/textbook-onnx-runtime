import ai.onnxruntime.*;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class OrtSessionConfig {

    
    @Bean(destroyMethod = "close")  // 컨텍스트 종료 시 자동 close
    public OrtSession ortSession() throws OrtException {
        OrtEnvironment env = OrtEnvironment.getEnvironment();

        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

        return env.createSession("model.onnx", options);
    }
    
}
