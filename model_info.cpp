// 입력 개수와 이름·형식 출력
size_t num_inputs = session.GetInputCount();
for (size_t i = 0; i < num_inputs; ++i) {
    auto name = session.GetInputNameAllocated(i, allocator);
    auto type_info = session.GetInputTypeInfo(i);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();

    
    std::cout << "입력[" << i << "]: "
              << name.get() << " — shape: [";
    for (auto dim : tensor_info.GetShape()) {
        std::cout << dim << " ";  // -1은 동적 차원
    }
    std::cout << "]\n";
    
}
