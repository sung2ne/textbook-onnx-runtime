using Microsoft.ML.OnnxRuntime;

var builder = WebApplication.CreateBuilder(args);


// 싱글턴으로 세션 등록
builder.Services.AddSingleton(provider =>
{
    var options = new SessionOptions();
    options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
    return new InferenceSession("model.onnx", options);
});


builder.Services.AddControllers();

var app = builder.Build();
app.MapControllers();
app.Run();
