"""
Export the SBERT model (all-mpnet-base-v2) to ONNX and quantise its weights to int8, so the server
runs it with ONNX Runtime instead of PyTorch. Same model and pipeline, about a quarter of the memory,
which lets the whole app fit free hosting with 512 MB RAM.

Run from the backend folder (needs requirements-train.txt, which includes PyTorch), before train.py:
    python export_onnx.py
Outputs in models/sbert/:
    model.onnx            int8 model used by app/ml.py (not committed: larger than GitHub's 100 MB limit)
    model.onnx.part0/1    the same file split in two, which is what gets committed and deployed
    tokenizer.json        the SBERT tokenizer
"""
import os

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

from app.ml import BERT_NAME, PART_SIZE, SBERT_DIR, SBERT_ONNX, TOKENIZER_PATH

FP32 = os.path.join(SBERT_DIR, "model_fp32.onnx")


def export_fp32():
    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME, token=False)
    model = AutoModel.from_pretrained(BERT_NAME, token=False).eval()
    tokenizer.backend_tokenizer.save(TOKENIZER_PATH)
    sample = tokenizer(["export example sentence"], return_tensors="pt")
    torch.onnx.export(
        model, (sample["input_ids"], sample["attention_mask"]), FP32,
        input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
        dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"},
                      "last_hidden_state": {0: "batch", 1: "tokens"}},
        opset_version=17, dynamo=False,
    )


def quantise():
    # per_channel: one scale per output channel, so precision is kept where it matters.
    # reduce_range: 7-bit weights, which avoids integer overflow on CPUs without VNNI instructions,
    # so the model gives the same numbers on a laptop and on a cloud server.
    # The feed-forward output layers of Transformer blocks 6-11 stay float32: they carry the largest
    # values, and keeping them raises similarity to the original embeddings from 0.84 to 0.98
    # (measured on 300 training texts) for only ~42 MB more memory.
    keep_float = [f"/encoder/layer.{i}/output/dense/MatMul" for i in range(6, 12)]
    quantize_dynamic(FP32, SBERT_ONNX, weight_type=QuantType.QInt8, per_channel=True, reduce_range=True,
                     op_types_to_quantize=["MatMul", "Gather"], nodes_to_exclude=keep_float)


def split():
    with open(SBERT_ONNX, "rb") as f:
        data = f.read()
    for i in range(0, len(data), PART_SIZE):
        with open(f"{SBERT_ONNX}.part{i // PART_SIZE}", "wb") as out:
            out.write(data[i:i + PART_SIZE])


def main():
    os.makedirs(SBERT_DIR, exist_ok=True)
    export_fp32()
    quantise()
    os.remove(FP32)
    split()
    print(f"[INFO] Saved {SBERT_ONNX} ({os.path.getsize(SBERT_ONNX) / 1e6:.0f} MB) and its parts")


if __name__ == "__main__":
    main()
