"""O'qitilgan CNN va BiLSTM bilan yangi matn toifasini aniqlash.

  ../../.venv/bin/python predict.py "maqola matni ..."
  from predict import Predictor; Predictor().predict(text)
"""
import json
import sys
from pathlib import Path

import torch

from prep import MAX_LEN, UNK, clean
from train import BiLSTM, TextCNN

ROOT = Path(__file__).resolve().parent.parent


class Predictor:
    def __init__(self, device=None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        meta = json.loads((ROOT / "data" / "meta.json").read_text())
        self.labels = meta["labels"]
        vocab = json.loads((ROOT / "data" / "vocab.json").read_text())
        self.idx = {w: i for i, w in enumerate(vocab)}
        self.models = {}
        for name, cls in (("cnn", TextCNN), ("bilstm", BiLSTM)):
            m = cls(len(vocab), len(self.labels)).to(self.dev)
            m.load_state_dict(torch.load(ROOT / "natijalar" / f"{name}.pt", map_location=self.dev))
            self.models[name] = m.eval()

    @torch.no_grad()
    def predict(self, text: str, top=3):
        ids = [self.idx.get(w, UNK) for w in clean(text).split()[:MAX_LEN]] or [UNK]
        x = torch.tensor([ids], device=self.dev)
        l = torch.tensor([len(ids)])
        out = {}
        for name, m in self.models.items():
            p = torch.softmax(m(x, l).float(), 1)[0].cpu()
            v, i = p.topk(top)
            out[name] = [(self.labels[j], round(float(s), 3)) for s, j in zip(v, i)]
        return out


if __name__ == "__main__":
    print(json.dumps(Predictor().predict(" ".join(sys.argv[1:])), ensure_ascii=False, indent=1))
