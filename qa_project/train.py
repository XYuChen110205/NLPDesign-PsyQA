import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
from tqdm import tqdm
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import QADataset
from models import Transformer, make_pad_mask, make_causal_mask
from configs import config
from scheduler import WarmupScheduler


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.1, ignore_index=0):
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        vocab_size = logits.size(-1)
        confidence = 1.0 - self.smoothing
        smooth_value = self.smoothing / (vocab_size - 2)
        one_hot = torch.full_like(logits, smooth_value)
        one_hot.scatter_(-1, target.unsqueeze(-1), confidence)
        mask = (target == self.ignore_index).unsqueeze(-1)
        one_hot = one_hot.masked_fill(mask, 0)
        log_probs = torch.log_softmax(logits, dim=-1)
        loss = -(one_hot * log_probs).sum(dim=-1)
        mask = mask.squeeze(-1)
        loss = loss.masked_fill(mask, 0)
        return loss.sum() / (mask.logical_not().sum() + 1e-8)


def train():
    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_dataset = QADataset()
    vob_size = len(full_dataset.ws.word2id)

    val_size = int(len(full_dataset) * config["val_split"])
    train_size = len(full_dataset) - val_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"], shuffle=False)

    model = Transformer(vob_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = WarmupScheduler(optimizer, config["d_model"], config["warmup_steps"])
    criterion = LabelSmoothingLoss(
        smoothing=config["label_smoothing"],
        ignore_index=config["pad_idx"]
    )

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    patience_counter = 0
    os.makedirs("model_output", exist_ok=True)

    global_step = 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        epoch_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            src = batch["source"].to(device)
            tgt = batch["target"].to(device)

            tgt_in = tgt[:, :-1]
            tgt_out = tgt[:, 1:]

            src_mask = make_pad_mask(src).to(device)
            tgt_pad = make_pad_mask(tgt_in).to(device)
            tgt_causal = make_causal_mask(tgt_in.size(1)).to(device)
            tgt_self_mask = tgt_pad | tgt_causal

            logits = model(src, tgt_in, src_mask, tgt_self_mask, src_mask)
            loss = criterion(logits.reshape(-1, vob_size), tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                src = batch["source"].to(device)
                tgt = batch["target"].to(device)
                tgt_in = tgt[:, :-1]
                tgt_out = tgt[:, 1:]

                src_mask = make_pad_mask(src).to(device)
                tgt_pad = make_pad_mask(tgt_in).to(device)
                tgt_causal = make_causal_mask(tgt_in.size(1)).to(device)
                tgt_self_mask = tgt_pad | tgt_causal

                logits = model(src, tgt_in, src_mask, tgt_self_mask, src_mask)
                loss = criterion(logits.reshape(-1, vob_size), tgt_out.reshape(-1))
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        lr = scheduler.get_lr()
        print(f"Epoch {epoch} - Train: {avg_loss:.4f} | Val: {avg_val_loss:.4f} | LR: {lr:.2e}")

        torch.save(model.state_dict(), f"./model_output/model_epoch{epoch}.pt")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "./model_output/model_best.pt")
            print(f"  >> Best model saved (val_loss={avg_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Training completed. Best val loss: {best_val_loss:.4f}")

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
    plt.plot(range(1, len(val_losses) + 1), val_losses, label="Val Loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Curve")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss", marker="o")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Log Loss")
    plt.title("Training Curve (Log Scale)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("./model_output/training_curve.png")
    print("Training curve saved to ./model_output/training_curve.png")


if __name__ == "__main__":
    train()
