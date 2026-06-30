import torch
import torch.nn as nn
import pickle
import jieba
from collections import Counter
from datasets import get_loader
from models import Transformer, make_pad_mask, make_causal_mask
from generate import batch_generate, batch_beam_generate
from configs import config


def bleu_n(reference_tokens, candidate_tokens, n):
    ref_ngrams = Counter(zip(*[reference_tokens[i:] for i in range(n)]))
    cand_ngrams = Counter(zip(*[candidate_tokens[i:] for i in range(n)]))
    matches = sum(min(cand_ngrams[g], ref_ngrams.get(g, 0)) for g in cand_ngrams)
    total = sum(cand_ngrams.values())
    return matches, total


def compute_bleu(ref_tokens, cand_tokens, max_n=4):
    ref_len = len(ref_tokens)
    cand_len = len(cand_tokens)
    precisions = []
    for n in range(1, max_n + 1):
        matches, total = bleu_n(ref_tokens, cand_tokens, n)
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(matches / total)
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


def compute_perplexity(model, criterion, loader, device):
    total_loss = 0
    total_tokens = 0
    for batch in loader:
        src = batch["source"].to(device)
        tgt = batch["target"].to(device)
        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        src_mask = make_pad_mask(src).to(device)
        tgt_pad = make_pad_mask(tgt_in).to(device)
        tgt_causal = make_causal_mask(tgt_in.size(1)).to(device)
        tgt_self_mask = tgt_pad | tgt_causal
        logits = model(src, tgt_in, src_mask, tgt_self_mask, src_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total_loss += loss.item() * tgt_out.numel()
        total_tokens += tgt_out.numel()
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    return avg_loss, torch.exp(torch.tensor(avg_loss)).item()


def analyze_response(ref_text, pred_text):
    ref_tokens = jieba.lcut(ref_text)
    pred_tokens = jieba.lcut(pred_text)

    bigrams = list(zip(pred_tokens[:-1], pred_tokens[1:]))
    repeat_ratio = len([b for b in bigrams if bigrams.count(b) > 1]) / max(len(bigrams), 1)

    if repeat_ratio > 0.3 or len(pred_tokens) < 3:
        return "❌ Repetition"
    if len(pred_tokens) <= len(ref_tokens) * 0.3:
        return "❌ Incomplete"
    if all(w in ["的", "了", "吗", "呢", "吧", "嗯", "啊", "哦", "哈"] for w in pred_tokens[:3]):
        return "⚠️ Generic"
    return "✅ Good"


def decode_text(ws, ids, exclude_ids=None):
    if exclude_ids is None:
        exclude_ids = {ws.PAD, ws.EOS, ws.SOS}
    words = [ws.id2word.get(int(j), "") for j in ids if int(j) not in exclude_ids]
    return "".join(words)


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = pickle.load(open("ws.dat", "rb"))
    model = Transformer(len(ws.word2id)).to(device)
    model.load_state_dict(
        torch.load("model_output/model_best.pt", map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Loaded model (model_best.pt), device={device}")

    _, test_loader = get_loader()

    criterion = nn.CrossEntropyLoss(ignore_index=config["pad_idx"])
    ppl_loss, perplexity = compute_perplexity(model, criterion, test_loader, device)
    print(f"Test Perplexity: {perplexity:.2f} (Loss: {ppl_loss:.4f})\n")

    max_batches = 30
    samples = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx >= max_batches:
                break
            src = batch["source"].to(device)
            tgt = batch["target"]

            preds_greedy = batch_generate(model, ws, src, config["tgt_seq_len"])
            preds_beam = batch_beam_generate(model, ws, src, config["tgt_seq_len"])

            for i in range(src.size(0)):
                src_text = decode_text(ws, src[i].tolist())
                tgt_text = decode_text(ws, tgt[i].tolist())
                if src_text and tgt_text:
                    samples.append((src_text, tgt_text, preds_greedy[i], preds_beam[i]))

    print(f"Evaluated on {len(samples)} samples\n")

    total_greedy_bleu = 0
    total_beam_bleu = 0
    total_greedy_rouge = 0
    total_beam_rouge = 0
    token_match_correct = 0
    token_match_total = 0
    greedy_lens = []
    beam_lens = []
    ref_lens = []
    categories = {"✅ Good": 0, "⚠️ Generic": 0, "❌ Repetition": 0, "❌ Incomplete": 0}

    for src_text, tgt_text, pred_g, pred_b in samples:
        ref_tokens = jieba.lcut(tgt_text)

        cat = analyze_response(tgt_text, pred_g)
        categories[cat] = categories.get(cat, 0) + 1

        pred_tokens_g = jieba.lcut(pred_g)
        pred_tokens_b = jieba.lcut(pred_b)

        total_greedy_bleu += compute_bleu(ref_tokens, pred_tokens_g)
        total_beam_bleu += compute_bleu(ref_tokens, pred_tokens_b)
        total_greedy_rouge += compute_rouge_l(ref_tokens, pred_tokens_g)
        total_beam_rouge += compute_rouge_l(ref_tokens, pred_tokens_b)

        token_match_correct += len(set(pred_tokens_g) & set(ref_tokens))
        token_match_total += len(set(ref_tokens))
        greedy_lens.append(len(pred_tokens_g))
        beam_lens.append(len(pred_tokens_b))
        ref_lens.append(len(ref_tokens))

    n = len(samples)
    results = {
        "Perplexity": f"{perplexity:.2f}",
        "Token Match": f"{token_match_correct / max(token_match_total, 1) * 100:.2f}%",
        "BLEU (greedy)": f"{total_greedy_bleu / n * 100:.2f}",
        "BLEU (beam-5)": f"{total_beam_bleu / n * 100:.2f}",
        "ROUGE-L (greedy)": f"{total_greedy_rouge / n * 100:.2f}",
        "ROUGE-L (beam-5)": f"{total_beam_rouge / n * 100:.2f}",
        "Avg len (greedy)": f"{sum(greedy_lens) / n:.1f}",
        "Avg len (beam-5)": f"{sum(beam_lens) / n:.1f}",
        "Avg len (ref)": f"{sum(ref_lens) / n:.1f}",
    }

    print("=" * 50)
    print("  评估指标总表")
    print("=" * 50)
    for k, v in results.items():
        print(f"  {k:<20} {v}")
    print()
    print("=" * 50)
    print("  生成质量分布 (Greedy)")
    print("=" * 50)
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"  {cat:<16} {count:>4} ({count / n * 100:.1f}%)")
    print()
    print("=" * 50)
    print("  贪婪解码 vs Beam Search 对比")
    print("=" * 50)
    print(f"  {'Metric':<20} {'Greedy':<10} {'Beam-5':<10}")
    print(f"  {'-'*40}")
    print(f"  {'BLEU':<20} {total_greedy_bleu / n * 100:<10.2f} {total_beam_bleu / n * 100:<10.2f}")
    print(f"  {'ROUGE-L':<20} {total_greedy_rouge / n * 100:<10.2f} {total_beam_rouge / n * 100:<10.2f}")
    print(f"  {'Avg Length':<20} {sum(greedy_lens) / n:<10.1f} {sum(beam_lens) / n:<10.1f}")
    print()

    print("=" * 70)
    print("  样本展示 (Q / Ref / Greedy / Beam-5)")
    print("=" * 70)
    for i, (q, ref, pred_g, pred_b) in enumerate(samples[:10]):
        cat = analyze_response(ref, pred_g)
        print(f"\n  [{i + 1}] {cat}")
        print(f"  Q:    {q[:60]}{'...' if len(q) > 60 else ''}")
        print(f"  Ref:  {ref[:80]}{'...' if len(ref) > 80 else ''}")
        print(f"  Greedy: {pred_g[:80]}{'...' if len(pred_g) > 80 else ''}")
        print(f"  Beam:   {pred_b[:80]}{'...' if len(pred_b) > 80 else ''}")


if __name__ == "__main__":
    evaluate()
