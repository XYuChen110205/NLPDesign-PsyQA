import torch
import torch.nn as nn
import math
from configs import config


class InputEmbedding(nn.Module):
    def __init__(self, vob_size, d_model=None):
        super().__init__()
        self.d_model = d_model or config["d_model"]
        self.embedding = nn.Embedding(vob_size, self.d_model, padding_idx=config["pad_idx"])
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, x):
        return self.dropout(self.embedding(x) / math.sqrt(self.d_model))


class PositionalEmbedding(nn.Module):
    def __init__(self, seq_max_len=1024, d_model=None):
        super().__init__()
        d_model = d_model or config["d_model"]
        pe = torch.zeros(seq_max_len, d_model)
        div = torch.exp(torch.arange(0, d_model, 2) * (-1) * math.log(10000) / d_model)
        pos = torch.arange(0, seq_max_len).unsqueeze(1)
        pe[:, 0:d_model:2] = torch.sin(pos * div)
        pe[:, 1:d_model:2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].requires_grad_(False)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=None, h=None, d_k=None):
        super().__init__()
        self.d_model = d_model or config["d_model"]
        self.h = h or config["n_heads"]
        self.d_k = d_k or (self.d_model // self.h)
        self.Wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.Wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.Wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.Wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.attn_dropout = nn.Dropout(config["dropout"])

    def attention(self, Q, K, V, mask=None):
        score = Q @ K.transpose(2, 3) / math.sqrt(self.d_k)
        if mask is not None:
            score = score.masked_fill_(mask, -1e9)
        weight = self.attn_dropout(torch.softmax(score, dim=-1))
        output = weight @ V
        return output

    def forward(self, q, k, v, mask=None):
        Q = self.Wq(q)
        K = self.Wk(k)
        V = self.Wv(v)
        bs = q.size(0)
        Q = Q.reshape(bs, q.size(1), self.h, self.d_k).transpose(1, 2)
        K = K.reshape(bs, k.size(1), self.h, self.d_k).transpose(1, 2)
        V = V.reshape(bs, v.size(1), self.h, self.d_k).transpose(1, 2)
        output = self.attention(Q, K, V, mask)
        output = output.transpose(1, 2).reshape(bs, -1, self.h * self.d_k)
        output = self.Wo(output)
        return output


class LayerNormalization(nn.Module):
    def __init__(self, d_model=None, epsilon=1e-6):
        super().__init__()
        d_model = d_model or config["d_model"]
        self.epsilon = epsilon
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = torch.mean(x, dim=-1, keepdim=True)
        std = torch.std(x, dim=-1, keepdim=True)
        return self.gamma * ((x - mean) / (std + self.epsilon)) + self.beta


class FeedForward(nn.Module):
    def __init__(self, d_model=None, d_ff=None):
        super().__init__()
        d_model = d_model or config["d_model"]
        d_ff = d_ff or config["d_ff"]
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, x):
        return self.lin2(self.dropout(torch.relu(self.lin1(x))))


class ResidualConnection(nn.Module):
    def __init__(self, d_model=None):
        super().__init__()
        self.norm = LayerNormalization(d_model)

    def forward(self, x, sublayer):
        return self.norm(x + sublayer(x))


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = MultiHeadAttention()
        self.ff = FeedForward()
        self.rc1 = ResidualConnection()
        self.rc2 = ResidualConnection()

    def forward(self, x, mask):
        x = self.rc1(x, lambda x: self.mha(x, x, x, mask))
        return self.rc2(x, lambda x: self.ff(x))


class Encoder(nn.Module):
    def __init__(self, n=None):
        super().__init__()
        n = n or config["n_layers"]
        self.blocks = nn.ModuleList([EncoderBlock() for _ in range(n)])

    def forward(self, x, mask):
        for block in self.blocks:
            x = block(x, mask)
        return x


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mha = MultiHeadAttention()
        self.crossmha = MultiHeadAttention()
        self.ff = FeedForward()
        self.rc1 = ResidualConnection()
        self.rc2 = ResidualConnection()
        self.rc3 = ResidualConnection()

    def forward(self, y, encoder_output, self_mask, cross_mask):
        y = self.rc1(y, lambda y: self.mha(y, y, y, self_mask))
        y = self.rc2(y, lambda y: self.crossmha(y, encoder_output, encoder_output, cross_mask))
        return self.rc3(y, lambda y: self.ff(y))


class Decoder(nn.Module):
    def __init__(self, n=None):
        super().__init__()
        n = n or config["n_layers"]
        self.blocks = nn.ModuleList([DecoderBlock() for _ in range(n)])

    def forward(self, y, encoder_output, self_mask, cross_mask):
        for block in self.blocks:
            y = block(y, encoder_output, self_mask, cross_mask)
        return y


class Transformer(nn.Module):
    def __init__(self, vob_size=None):
        super().__init__()
        vob = vob_size or config["max_features"] + 4
        self.embedding = InputEmbedding(vob)
        self.pe = PositionalEmbedding()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.project = nn.Linear(config["d_model"], vob)

    def forward(self, src, tgt, src_mask, tgt_self_mask, tgt_cross_mask):
        src = self.pe(self.embedding(src))
        tgt = self.pe(self.embedding(tgt))
        enc_out = self.encoder(src, src_mask)
        dec_out = self.decoder(tgt, enc_out, tgt_self_mask, tgt_cross_mask)
        return self.project(dec_out)


def make_pad_mask(x, pad_idx=config["pad_idx"]):
    return (x == pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len):
    mask = torch.triu(torch.ones(1, 1, seq_len, seq_len), diagonal=1)
    return mask.bool()


if __name__ == '__main__':
    model = Transformer()
    src = torch.randint(4, 1000, (2, 10))
    tgt = torch.randint(4, 1000, (2, 10))
    src_mask = make_pad_mask(src)
    tgt_in = tgt[:, :-1]
    tgt_pad = make_pad_mask(tgt_in)
    tgt_causal = make_causal_mask(tgt_in.size(1))
    tgt_self_mask = tgt_pad | tgt_causal
    out = model(src, tgt_in, src_mask, tgt_self_mask, src_mask)
    print("Output shape:", out.shape)
