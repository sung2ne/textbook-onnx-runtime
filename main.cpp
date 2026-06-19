#include <iostream>
#include <vector>
#include <array>
#include <string>
#include <cassert>
#include <onnxruntime_cxx_api.h>

int main() {
    // 1. 환경 초기화 — 프로세스당 한 번
    
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "inference");
    

    // 2. 세션 옵션 설정
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_EXTENDED
    );

    // 3. 모델 로드
    
#ifdef _WIN32
    const wchar_t* model_path = L"model.onnx";
#else
    const char* model_path = "model.onnx";
#endif
    Ort::Session session(env, model_path, session_options);
    

    // 4. 입출력 이름 조회
    Ort::AllocatorWithDefaultOptions allocator;

    auto input_name_ptr  = session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    const char* input_name  = input_name_ptr.get();
    const char* output_name = output_name_ptr.get();

    std::cout << "입력 이름: " << input_name  << "\n";
    std::cout << "출력 이름: " << output_name << "\n";

    // 5. 입력 텐서 준비 (batch=1, channels=3, H=224, W=224)
    std::vector<float> input_data(1 * 3 * 224 * 224, 0.0f);  // 더미 데이터
    std::array<int64_t, 4> input_shape{1, 3, 224, 224};

    
    // CPU 메모리 정보
    auto memory_info = Ort::MemoryInfo::CreateCpu(
        OrtAllocatorType::OrtArenaAllocator,
        OrtMemType::OrtMemTypeDefault
    );

    // 입력 텐서 생성 — 복사 없이 기존 벡터 메모리 참조
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        input_data.data(),
        input_data.size(),
        input_shape.data(),
        input_shape.size()
    );
    assert(input_tensor.IsTensor());
    

    // 6. 추론 실행
    
    const char* input_names[]  = {input_name};
    const char* output_names[] = {output_name};

    auto output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,            // 입력 텐서 개수
        output_names,
        1             // 출력 텐서 개수
    );
    

    // 7. 결과 읽기
    auto& output_tensor = output_tensors[0];
    auto output_shape   = output_tensor.GetTensorTypeAndShapeInfo().GetShape();
    float* output_data  = output_tensor.GetTensorMutableData<float>();

    std::cout << "출력 shape: [";
    for (size_t i = 0; i < output_shape.size(); ++i) {
        std::cout << output_shape[i];
        if (i + 1 < output_shape.size()) std::cout << ", ";
    }
    std::cout << "]\n";

    // 최대값 인덱스 (argmax)
    int64_t num_classes = output_shape.back();
    int predicted = std::max_element(output_data, output_data + num_classes)
                    - output_data;
    std::cout << "예측 클래스: " << predicted << "\n";

    return 0;
}
