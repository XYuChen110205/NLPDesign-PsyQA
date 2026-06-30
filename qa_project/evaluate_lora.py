"""
LoRA 模型评估 — 同样的 BLEU / ROUGE-L / Token Match 指标，与自建 Transformer 公平对比
"""

import json
import torch
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import jieba

LORA_PATH = "./model_output/lora_qwen"
BASE_MODEL = "Qwen/Qwen2.5-1.5B"
DATA_PATH = "./data/PsyDTCorpus.json"


def bleu_n(ref_tokens, cand_tokens, n):
    ref_ngrams = Counter(zip(*[ref_tokens[i:] for i in range(n)]))
    cand_ngrams = Counter(zip(*[cand_tokens[i:] for i in range(n)]))
    matches = sum(min(cand_ngrams[g], ref_ngrams.get(g, 0)) for g in cand_ngrams)
    total = sum(cand_ngrams.values())
    return matches, total


def compute_bleu(ref_tokens, cand_tokens, max_n=4):
    ref_len = len(ref_tokens)
    cand_len = len(cand_tokens)
    precisions = []
    for n in range(1, max_n + 1):
        matches, total = bleu_n(ref_tokens, cand_tokens, n)
        precisions.append(matches / total if total > 0 else 0.0)
    bp = min(1.0, cand_len / ref_len) if ref_len > 0 else 0.0
    if any(p == 0 for p in precisions):
        return 0.0
    log_avg = sum(p * 0.25 for p in precisions)
    return bp * log_avg


def lcs_length(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def compute_rouge_l(ref_tokens, cand_tokens):
    lcs = lcs_length(ref_tokens, cand_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(cand_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall + 1e-8)


def generate_answer(model, tokenizer, question, device, max_new_tokens=120):
    prompt = f"以下是一个心理咨询对话，请根据用户的问题给出专业的回答。\n用户：{question}\n助手："
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, LORA_PATH)
    model.eval()

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    test_samples = []
    for dialogue in raw:
        msgs = dialogue["messages"]
        for i in range(len(msgs) - 1):
            if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                test_samples.append((msgs[i]["content"], msgs[i + 1]["content"]))
                if len(test_samples) >= 500:
                    break
        if len(test_samples) >= 500:
            break

    print(f"Evaluating on {len(test_samples)} samples...")

    total_bleu = 0
    total_rouge = 0
    token_match_correct = 0
    token_match_total = 0

    for q, ref in test_samples[:200]:
        pred = generate_answer(model, tokenizer, q, device)
        ref_tokens = jieba.lcut(ref)
        pred_tokens = jieba.lcut(pred)
        total_bleu += compute_bleu(ref_tokens, pred_tokens)
        total_rouge += compute_rouge_l(ref_tokens, pred_tokens)
        token_match_correct += len(set(pred_tokens) & set(ref_tokens))
        token_match_total += len(set(ref_tokens))

    n = min(len(test_samples), 200)
    print()
    print("=" * 50)
    print("  LoRA 模型评估结果")
    print("=" * 50)
    print(f"  {'BLEU':<20} {total_bleu / n * 100:.2f}")
    print(f"  {'ROUGE-L':<20} {total_rouge / n * 100:.2f}")
    print(f"  {'Token Match':<20} {token_match_correct / max(token_match_total, 1) * 100:.2f}%")


if __name__ == "__main__":
    main()
