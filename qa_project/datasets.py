import json
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import jieba
from word2seq import get_ws
from configs import config

class QADataset(Dataset):
    def __init__(self, ws=None):
        super().__init__()
        if ws is None:
            ws = get_ws()
        self.ws = ws
        self.sources = []
        self.targets = []
        data = json.load(open(config["data_path"], "r", encoding="utf-8"))
        for d in data:
            msgs = d["messages"]
            for i in range(len(msgs) - 1):
                if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                    src_words = jieba.lcut(msgs[i]["content"])
                    tgt_words = jieba.lcut(msgs[i + 1]["content"])
                    self.sources.append(src_words)
                    self.targets.append(tgt_words)
        print(f"总问答对: {len(self.sources)}")

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, index):
        src, src_len = self.ws.transform(self.sources[index], config["src_seq_len"])
        tgt, tgt_len = self.ws.transform(self.targets[index], config["tgt_seq_len"])
        return {
            "source": torch.tensor(src, dtype=torch.long),
            "source_len": src_len,
            "target": torch.tensor(tgt, dtype=torch.long),
            "target_len": tgt_len,
        }


def get_loader():
    ds = QADataset()
    train_len = int(len(ds) * 0.8)
    test_len = len(ds) - train_len
    train_ds, test_ds = random_split(ds, [train_len, test_len])
    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=config["batch_size"], shuffle=False
    )
    return train_loader, test_loader


if __name__ == '__main__':
    train_loader, test_loader = get_loader()
    for data in train_loader:
        print("source shape:", data["source"].shape)
        print("target shape:", data["target"].shape)
        break
