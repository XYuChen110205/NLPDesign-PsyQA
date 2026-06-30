import json
import jieba
import pickle
from configs import config

class Word2seq:
    def __init__(self):
        self.PAD = 0
        self.UNK = 1
        self.EOS = 2
        self.SOS = 3
        self.id2word = {0: "[pad]", 1: "[unk]", 2: "[eos]", 3: "[sos]"}
        self.word2id = {"[pad]": 0, "[unk]": 1, "[eos]": 2, "[sos]": 3}
        self.counter = {}

    def fit(self, sentence):
        for word in sentence:
            self.counter[word] = self.counter.get(word, 0) + 1

    def build_vob(self, min_count=0, max_count=None, max_features=None):
        temp = [item for item in self.counter.items() if item[1] >= min_count]
        if max_count is not None:
            temp = [item for item in temp if item[1] <= max_count]
        temp = sorted(temp, key=lambda x: x[1], reverse=True)
        if max_features:
            temp = temp[:max_features]
        for item in temp:
            index = len(self.word2id)
            self.word2id[item[0]] = index
            self.id2word[index] = item[0]

    def transform(self, sentence, seq_len=50):
        indices = [self.word2id.get(word, self.UNK) for word in sentence]
        l = len(indices)
        if l >= seq_len:
            indices = indices[:seq_len - 1] + [self.EOS]
            l = len(indices)
        else:
            indices = indices + [self.EOS] + [self.PAD] * (seq_len - 1 - l)
            l = l + 1
        return indices, l


def get_ws():
    ws = Word2seq()
    data = json.load(open(config["data_path"], "r", encoding="utf-8"))
    for d in data:
        msgs = d["messages"]
        for i in range(len(msgs) - 1):
            if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                for role in ("user", "assistant"):
                    text = msgs[i]["content"] if role == "user" else msgs[i + 1]["content"]
                    words = jieba.lcut(text)
                    ws.fit(words)
    ws.build_vob(min_count=config["min_count"], max_features=config["max_features"])
    print(f"词表大小: {len(ws.word2id)}")
    pickle.dump(ws, open("ws.dat", "wb"))
    return ws


if __name__ == '__main__':
    get_ws()
