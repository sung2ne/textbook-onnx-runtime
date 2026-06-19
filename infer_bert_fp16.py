import numpy as np
from transformers import BertTokenizer
from onnxruntime import InferenceSession

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
sess = InferenceSession(
    "bert_optimized_fp16.onnx",
    providers=["CUDAExecutionProvider"],  # GPU 사용
)

inputs = tokenizer(
    "FP16 추론 테스트", return_tensors="np",
    padding="max_length", max_length=128, truncation=True
)

# FP16 변환: input_ids와 attention_mask는 int64 그대로
feed = {
    "input_ids":      inputs["input_ids"].astype(np.int64),
    "attention_mask": inputs["attention_mask"].astype(np.int64),
}
outputs = sess.run(None, feed)

last_hidden = outputs[0]  # (1, 128, 768), FP16
print("출력 dtype:", last_hidden.dtype)
print("출력 shape:", last_hidden.shape)
