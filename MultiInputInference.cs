
var inputs = new List<NamedOnnxValue>
{
    NamedOnnxValue.CreateFromTensor("image",   imageTensor),
    NamedOnnxValue.CreateFromTensor("caption", captionTensor),
};

using var results = _session.Run(inputs);

// 출력 이름으로 선택
var embeddings = results
    .First(r => r.Name == "image_embedding")
    .AsTensor<float>()
    .ToArray();
