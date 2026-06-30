"""
生成质量诊断 — 自动分析模型生成的常见问题

分析维度：
- 重复率 (bigram/trigram 重复)
- 多样性 (distinct-1/2)
- 平均长度 / 长度方差
- OOV 比例
- 解码策略对比 (greedy vs beam)
"""

import torch
import pickle
import jieba
from collections import Counter
from datasets import get_loader
from models import Transformer
from generate import batch_generate, batch_beam_generate
from configs import config


def distinct_score(tokens_list, n=1):
    """distinct-n: 唯一 n-gram 数 / 总 n-gram 数"""
    all_ngrams = []
    for tokens in tokens_list:
        all_ngrams.extend(zip(*[tokens[i:] for i in range(n)]))
    return len(set(all_ngrams)) / max(len(all_ngrams), 1)


def repeat_rate(tokens):
    """重复率：出现超过1次的 bigram 占比"""
    if len(tokens) < 3:
        return 0.0
    bigrams = list(zip(tokens[:-1], tokens[1:]))
    counter = Counter(bigrams)
    repeated = sum(c for g, c in counter.items() if c > 1)
    return repeated / max(len(bigrams), 1)


def oov_rate(ws, tokens):
    """OOV 率：词表中未出现的词占比"""
    if not tokens:
        return 0.0
    return sum(1 for w in tokens if w not in ws.word2id) / len(tokens)


def decode_text(ws, ids):
    exclude = {ws.PAD, ws.EOS, ws.SOS}
    words = [ws.id2word.get(int(j), "") for j in ids if int(j) not in exclude]
    return "".join(words)


def diagnose():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = pickle.load(open("ws.dat", "rb"))

    # 加载两个模型对比
    models_info = []
    for name, path in [("epoch20", "model_output/model_epoch20.pt"), ("best", "model_output/model_best.pt")]:
        model = Transformer(len(ws.word2id)).to(device)
        try:
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            models_info.append((name, model))
        except Exception as e:
            print(f"  Skip {name}: {e}")

    _, test_loader = get_loader()
    max_batches = 20
    all_preds = {name: {"greedy": [], "beam": []} for name, _ in models_info}
    all_refs = []
    all_srcs = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx >= max_batches:
                break
            src = batch["source"].to(device)
            tgt = batch["target"]

            for name, model in models_info:
                preds_g = batch_generate(model, ws, src, config["tgt_seq_len"])
                preds_b = batch_beam_generate(model, ws, src, config["tgt_seq_len"])
                all_preds[name]["greedy"].extend(preds_g)
                all_preds[name]["beam"].extend(preds_b)

            for i in range(src.size(0)):
                ref_text = decode_text(ws, tgt[i].tolist())
                src_text = decode_text(ws, src[i].tolist())
                if ref_text:
                    all_refs.append(ref_text)
                    all_srcs.append(src_text)

    print("=" * 60)
    print("  生成质量诊断报告")
    print("=" * 60)
    print(f"  样本数: {len(all_refs)}")
    print()

    for name, _ in models_info:
        for decode_strategy in ["greedy", "beam"]:
            preds = all_preds[name][decode_strategy]
            pred_tokens_list = [jieba.lcut(p) for p in preds]
            ref_tokens_list = [jieba.lcut(r) for r in all_refs]

            avg_len = sum(len(t) for t in pred_tokens_list) / max(len(pred_tokens_list), 1)
            avg_ref_len = sum(len(t) for t in ref_tokens_list) / max(len(ref_tokens_list), 1)
            avg_repeat = sum(repeat_rate(t) for t in pred_tokens_list) / max(len(pred_tokens_list), 1)
            avg_oov = sum(oov_rate(ws, t) for t in pred_tokens_list) / max(len(pred_tokens_list), 1)
            d1 = distinct_score(pred_tokens_list, 1)
            d2 = distinct_score(pred_tokens_list, 2)

            print(f"  [{name}] Decode: {decode_strategy}")
            print(f"    Avg Length:     {avg_len:.1f} (ref: {avg_ref_len:.1f})")
            print(f"    Repeat Rate:    {avg_repeat:.3f}")
            print(f"    OOV Rate:       {avg_oov:.3f}")
            print(f"    Distinct-1:     {d1:.3f}")
            print(f"    Distinct-2:     {d2:.3f}")
            print()

    print("=" * 60)
    print("  Bad Case 示例")
    print("=" * 60)
    for i, (src, ref, pred) in enumerate(zip(all_srcs, all_refs, all_preds[models_info[0][0]]["greedy"])):
        if i >= 5:
            break
        repeat = repeat_rate(jieba.lcut(pred))
        if repeat > 0.3 or len(jieba.lcut(pred)) < 5:
            print(f"\n  [{i + 1}] Q:    {src[:50]}...")
            print(f"       Ref:  {ref[:60]}...")
            print(f"       Gen:  {pred[:60]}...")
            print(f"       RepeatRate: {repeat:.2f}")
    print()


if __name__ == "__main__":
    diagnose()
