"""
Attention 可视化 — 将编码器自注意力的权重绘制为热力图

用法：python visualize_attention.py
产出：model_output/attention_heatmap_*.png
"""

import torch
import pickle
import jieba
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False
import numpy as np

from models import Transformer, make_pad_mask
from configs import config
from generate import load_model


def register_attention_hooks(model):
    """注册 hook 到每个 EncoderBlock 的 MultiHeadAttention"""
    activations = {}

    def hook_fn(name):
        def fn(module, inputs, output):
            # weight 在 attention 方法中被 softmax 计算但未返回
            # 我们直接取 attention 中的 score 进行 softmax
            # 通过 hook 捕获 MultiHeadAttention 的 forward 输入
            pass
        return fn

    # 更直接的做法：在 forward 后手动重新计算
    return activations


def compute_attention_weights(model, src_ids):
    """手动提取编码器最后一层的注意力权重"""
    device = next(model.parameters()).device
    src = src_ids.unsqueeze(0).to(device)
    src_mask = make_pad_mask(src).to(device)

    with torch.no_grad():
        x = model.pe(model.embedding(src))

        for block_idx, block in enumerate(model.encoder.blocks):
            # 自注意力
            residual = x
            norm_x = block.rc1.norm(x)
            Q = block.mha.Wq(norm_x)
            K = block.mha.Wk(norm_x)
            V = block.mha.Wv(norm_x)
            bs = norm_x.size(0)
            Q = Q.reshape(bs, norm_x.size(1), block.mha.h, block.mha.d_k).transpose(1, 2)
            K = K.reshape(bs, norm_x.size(1), block.mha.h, block.mha.d_k).transpose(1, 2)
            V = V.reshape(bs, norm_x.size(1), block.mha.h, block.mha.d_k).transpose(1, 2)

            score = Q @ K.transpose(2, 3) / math.sqrt(block.mha.d_k)
            if src_mask is not None:
                score = score.masked_fill_(src_mask, -1e9)
            weight = torch.softmax(score, dim=-1)

            if block_idx == len(model.encoder.blocks) - 1:
                last_attn = weight[0].cpu().numpy()  # (h, seq_len, seq_len)

            out = block.mha.attn_dropout(weight) @ V
            out = out.transpose(1, 2).reshape(bs, -1, block.mha.h * block.mha.d_k)
            out = block.mha.Wo(out)
            x = block.rc1(residual, lambda _: out)
            x = block.rc2(x, lambda x: block.ff(x))

    return last_attn  # (n_heads, src_len, src_len)


def plot_attention_heatmap(attn_matrix, tokens, head_idx, save_path):
    """绘制单个注意力头的热力图"""
    n_heads, src_len, _ = attn_matrix.shape
    attn = attn_matrix[head_idx, :len(tokens), :len(tokens)]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(attn, cmap="Blues", aspect="auto")

    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels(tokens, fontsize=8)

    for i in range(len(tokens)):
        for j in range(len(tokens)):
            val = attn[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6, color=color)

    ax.set_xlabel("Key positions")
    ax.set_ylabel("Query positions")
    ax.set_title(f"Encoder Self-Attention (Head {head_idx + 1})")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_all_heads(attn_matrix, tokens, save_path):
    """将所有注意力头画在同一张图上"""
    n_heads, src_len, _ = attn_matrix.shape
    n_cols = 2
    n_rows = (n_heads + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 5 * n_rows))
    axes = axes.flatten()

    for h in range(n_heads):
        ax = axes[h]
        attn = attn_matrix[h, :len(tokens), :len(tokens)]
        im = ax.imshow(attn, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, fontsize=7, rotation=45, ha="right")
        ax.set_yticklabels(tokens, fontsize=7)
        ax.set_title(f"Head {h + 1}")

    for h in range(n_heads, len(axes)):
        axes[h].axis("off")

    plt.suptitle("Encoder Self-Attention (All Heads)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


import math


def main():
    model, ws, device = load_model("model_output/model_best.pt")
    print(f"Model loaded, device={device}, vocab_size={len(ws.word2id)}")

    test_questions = [
        "我感觉最近压力很大，总是失眠",
        "我最近心情很不好，总觉得很烦躁",
        "和同事的关系处理不好，很烦恼",
    ]

    for q_idx, question in enumerate(test_questions):
        words = jieba.lcut(question)
        ids, _ = ws.transform(words, config["src_seq_len"])
        src_ids = torch.tensor(ids, dtype=torch.long)

        attn_matrix = compute_attention_weights(model, src_ids)

        valid_tokens = [w for w in words if w in ws.word2id]
        if not valid_tokens:
            valid_tokens = words[:10]

        src_len = attn_matrix.shape[-1]
        n_heads = attn_matrix.shape[0]
        display_tokens = valid_tokens[:min(src_len, len(valid_tokens))]
        # pad token indices are 0 (PAD), so skip those positions
        actual_len = min(src_len, len(display_tokens))

        plot_all_heads(
            attn_matrix[:, :actual_len, :actual_len],
            display_tokens[:actual_len],
            f"model_output/attention_q{q_idx + 1}.png"
        )

    print("All attention heatmaps saved to model_output/")


if __name__ == "__main__":
    main()
