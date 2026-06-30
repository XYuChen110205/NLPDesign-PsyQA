import torch
import torch.nn.functional as F
import pickle
import jieba
from models import Transformer, make_pad_mask, make_causal_mask
from configs import config


def load_model(model_path="model_output/model_best.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = pickle.load(open("ws.dat", "rb"))
    model = Transformer(len(ws.word2id)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, ws, device


def greedy_decode(model, ws, src_ids, max_len):
    device = next(model.parameters()).device
    src = src_ids.unsqueeze(0).to(device)
    src_mask = make_pad_mask(src).to(device)

    with torch.no_grad():
        src = model.pe(model.embedding(src))
        enc_out = model.encoder(src, src_mask)

        ys = torch.full((1, 1), ws.SOS, dtype=torch.long).to(device)
        for _ in range(max_len):
            tgt_pad = make_pad_mask(ys).to(device)
            tgt_causal = make_causal_mask(ys.size(1)).to(device)
            tgt_self_mask = tgt_pad | tgt_causal

            tgt = model.pe(model.embedding(ys))
            dec_out = model.decoder(tgt, enc_out, tgt_self_mask, src_mask)
            logits = model.project(dec_out)
            next_id = logits[:, -1, :].argmax(-1, keepdim=True)
            ys = torch.cat([ys, next_id], dim=1)
            if next_id.item() == ws.EOS:
                break

    ids = ys.squeeze(0).tolist()[1:]
    if ws.EOS in ids:
        ids = ids[:ids.index(ws.EOS)]
    return "".join(ws.id2word.get(i, "") for i in ids if i in ws.id2word)


@torch.no_grad()
def batch_generate(model, ws, src_batch, max_len):
    device = next(model.parameters()).device
    src = src_batch.to(device)
    src_mask = make_pad_mask(src).to(device)

    src = model.pe(model.embedding(src))
    enc_out = model.encoder(src, src_mask)

    batch_size = src.size(0)
    ys = torch.full((batch_size, 1), ws.SOS, dtype=torch.long).to(device)
    eos_flags = [False] * batch_size

    for _ in range(max_len):
        if all(eos_flags):
            break
        tgt_pad = make_pad_mask(ys).to(device)
        tgt_causal = make_causal_mask(ys.size(1)).to(device)
        tgt_self_mask = tgt_pad | tgt_causal

        tgt = model.pe(model.embedding(ys))
        dec_out = model.decoder(tgt, enc_out, tgt_self_mask, src_mask)
        logits = model.project(dec_out)
        next_id = logits[:, -1, :].argmax(-1, keepdim=True)
        ys = torch.cat([ys, next_id], dim=1)

        for i in range(batch_size):
            if not eos_flags[i] and next_id[i].item() == ws.EOS:
                eos_flags[i] = True

    results = []
    for i in range(batch_size):
        ids = ys[i].tolist()[1:]
        if ws.EOS in ids:
            ids = ids[:ids.index(ws.EOS)]
        results.append("".join(ws.id2word.get(j, "") for j in ids if j in ws.id2word))
    return results


@torch.no_grad()
def beam_decode(model, ws, src_ids, max_len, beam_size=5, len_penalty=0.6):
    device = next(model.parameters()).device
    src = src_ids.unsqueeze(0).to(device)
    src_mask = make_pad_mask(src).to(device)
    src = model.pe(model.embedding(src))
    enc_out = model.encoder(src, src_mask)

    sos = torch.full((1, 1), ws.SOS, dtype=torch.long).to(device)
    tgt_pad = make_pad_mask(sos).to(device)
    tgt_causal = make_causal_mask(1).to(device)
    tgt_self_mask = tgt_pad | tgt_causal

    tgt = model.pe(model.embedding(sos))
    dec_out = model.decoder(tgt, enc_out, tgt_self_mask, src_mask)
    logits = model.project(dec_out)[:, -1, :]
    log_probs = F.log_softmax(logits, dim=-1)

    topk_log_probs, topk_tokens = log_probs.topk(beam_size, dim=-1)
    candidates = [
        ([ws.SOS, token.item()], topk_log_probs[0, i].item())
        for i, token in enumerate(topk_tokens[0])
    ]
    finished = []

    for _ in range(max_len):
        if not candidates:
            break

        new_candidates = []
        for seq, score in candidates:
            if seq[-1] == ws.EOS:
                finished.append((seq, score))
                continue

            ys = torch.tensor([seq], dtype=torch.long).to(device)
            tgt_pad = make_pad_mask(ys).to(device)
            tgt_causal = make_causal_mask(ys.size(1)).to(device)
            tgt_self_mask = tgt_pad | tgt_causal

            tgt = model.pe(model.embedding(ys))
            dec_out = model.decoder(tgt, enc_out, tgt_self_mask, src_mask)
            logits = model.project(dec_out)[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)

            topk_log_probs, topk_tokens = log_probs.topk(beam_size, dim=-1)
            for i in range(beam_size):
                new_seq = seq + [topk_tokens[0, i].item()]
                new_score = score + topk_log_probs[0, i].item()
                new_candidates.append((new_seq, new_score))

        new_candidates.sort(key=lambda x: x[1], reverse=True)
        candidates = new_candidates[:beam_size]

    for seq, score in candidates:
        if seq[-1] != ws.EOS:
            finished.append((seq, score))

    if not finished:
        return ""

    finished.sort(
        key=lambda x: x[1] / ((len(x[0]) - 1) ** len_penalty),
        reverse=True
    )
    best_seq = finished[0][0][1:]
    if ws.EOS in best_seq:
        best_seq = best_seq[:best_seq.index(ws.EOS)]
    return "".join(ws.id2word.get(i, "") for i in best_seq if i in ws.id2word)


@torch.no_grad()
def batch_beam_generate(model, ws, src_batch, max_len, beam_size=5, len_penalty=0.6):
    results = []
    for i in range(src_batch.size(0)):
        result = beam_decode(model, ws, src_batch[i], max_len, beam_size, len_penalty)
        results.append(result)
    return results


def chat():
    model, ws, device = load_model()
    print(f"Device: {device} | Vocab: {len(ws.word2id)}")
    print("输入问题（输入 q 退出）：")
    while True:
        text = input("\n>>> ")
        if text.strip().lower() == "q":
            break
        words = jieba.lcut(text)
        ids, _ = ws.transform(words, config["src_seq_len"])
        src_ids = torch.tensor(ids, dtype=torch.long)
        answer = beam_decode(model, ws, src_ids, config["tgt_seq_len"])
        print("AI:", answer)


if __name__ == "__main__":
    model, ws, device = load_model()
    test_questions = [
        "我感觉最近自己情绪特别不稳定",
        "我最近总是失眠，怎么办",
        "和同事相处不来，很烦恼",
    ]
    for q in test_questions:
        words = jieba.lcut(q)
        ids, _ = ws.transform(words, config["src_seq_len"])
        src_ids = torch.tensor(ids, dtype=torch.long)
        greedy_answer = greedy_decode(model, ws, src_ids, config["tgt_seq_len"])
        beam_answer = beam_decode(model, ws, src_ids, config["tgt_seq_len"])
        print(f"Q: {q}")
        print(f"  Greedy: {greedy_answer}")
        print(f"  Beam-5: {beam_answer}\n")
