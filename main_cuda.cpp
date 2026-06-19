
OrtCUDAProviderOptions cuda_options;
cuda_options.device_id = 0;
cuda_options.arena_extend_strategy = 0;
cuda_options.gpu_mem_limit = SIZE_MAX;  // 제한 없음
cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;

session_options.AppendExecutionProvider_CUDA(cuda_options);


// 세션 생성은 동일
Ort::Session session(env, model_path, session_options);
