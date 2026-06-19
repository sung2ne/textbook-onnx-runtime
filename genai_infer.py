import onnxruntime_genai as og

# Phi-3 mini ONNX 모델 (Microsoft 제공)
model = og.Model("models/phi-3-mini-onnx")
tokenizer = og.Tokenizer(model)
tokenizer_stream = tokenizer.create_stream()

prompt = "ONNX Runtime이란 무엇인가요?"
input_tokens = tokenizer.encode(prompt)

params = og.GeneratorParams(model)
params.set_search_options(max_length=256, temperature=0.7)

generator = og.Generator(model, params)
generator.append_tokens(input_tokens)   # input_ids 직접 할당 방식은 deprecated

while not generator.is_done():
    generator.generate_next_token()
    new_token = generator.get_next_tokens()[0]
    print(tokenizer_stream.decode(new_token), end="", flush=True)

print()
