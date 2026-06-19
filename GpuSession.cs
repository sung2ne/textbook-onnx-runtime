
var options = new SessionOptions();
options.AppendExecutionProvider_CUDA(deviceId: 0);
using var session = new InferenceSession("model.onnx", options);
