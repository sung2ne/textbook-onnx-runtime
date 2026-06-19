
optimized_fp16.convert_float_to_float16(
    keep_io_types=True,        # 입출력 FP32 유지
    min_positive_val=1e-7,     # 언더플로 방지
    max_finite_val=1e4,        # 오버플로 방지
)
