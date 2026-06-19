using Microsoft.AspNetCore.Mvc;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

[ApiController]
[Route("api/[controller]")]
public class InferenceController : ControllerBase
{
    private readonly InferenceSession _session;

    // 생성자 주입 — ASP.NET Core가 싱글턴 세션을 자동으로 전달
    public InferenceController(InferenceSession session)
    {
        _session = session;
    }

    [HttpPost("predict")]
    public IActionResult Predict([FromBody] float[] inputData)
    {
        
        var inputTensor = new DenseTensor<float>(inputData, new[] { 1, 3, 224, 224 });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_session.InputNames[0], inputTensor)
        };

        using var results = _session.Run(inputs);
        var output = results.First().AsTensor<float>().ToArray();
        

        return Ok(new { prediction = output.ToList() });
    }
}
