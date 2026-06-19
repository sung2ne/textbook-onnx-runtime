
var options = new SessionOptions();
options.IntraOpNumThreads = Environment.ProcessorCount;
options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

// 최적화된 모델을 파일로 저장 (재사용 시 유용)
options.OptimizedModelFilePath = "model_optimized.onnx";

using var session = new InferenceSession("model.onnx", options);
