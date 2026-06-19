from pathlib import Path
import torch
from transformers import BertModel, BertTokenizer

model_name = "bert-base-uncased"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)
model.eval()

# 더미 입력 (배치 1, 시퀀스 길이 128)
dummy_input = tokenizer(
    "Hello, ONNX Runtime!", return_tensors="pt",
    padding="max_length", max_length=128, truncation=True
)

torch.onnx.export(
    model,
    (dummy_input["input_ids"], dummy_input["attention_mask"]),
    "bert.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["last_hidden_state", "pooler_output"],
    dynamic_axes={
        "input_ids":      {0: "batch", 1: "seq_len"},
        "attention_mask": {0: "batch", 1: "seq_len"},
    },
    opset_version=17,
)
print("BERT ONNX 내보내기 완료")
