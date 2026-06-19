cmake_minimum_required(VERSION 3.18)
project(onnx_inference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


# ONNX Runtime 경로 설정
set(ORT_DIR "${CMAKE_SOURCE_DIR}/onnxruntime")

add_executable(inference main.cpp)

target_include_directories(inference PRIVATE
    "${ORT_DIR}/include"
)

target_link_libraries(inference PRIVATE
    "${ORT_DIR}/lib/libonnxruntime.so"  # Linux
    # "${ORT_DIR}/lib/onnxruntime.dll"  # Windows (런타임 복사 필요)
    # "${ORT_DIR}/lib/libonnxruntime.dylib"  # macOS
)


# 빌드 디렉토리로 공유 라이브러리 복사 (Linux/macOS)
add_custom_command(TARGET inference POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ORT_DIR}/lib/libonnxruntime.so"
        $<TARGET_FILE_DIR:inference>
)
