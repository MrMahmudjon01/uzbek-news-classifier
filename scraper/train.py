"""1D-CNN va BiLSTM ni o'qitish va solishtirish (GPU).

  ../../.venv/bin/python train.py            # ikkalasi
  ../../.venv/bin/python train.py --model cnn

Natijalar: uzbek_news/natijalar/  (model .pt, metrics.json, confusion_*.png, comparison.md)
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "natijalar"
SEED = 42


# ----------------------------------------------------------------- modellar
class TextCNN(nn.Module):
    """So'zlar ustida 3, 4, 5 so'zlik oynalar ("gol urdi", "dollar kursi") -> global max-pool."""

    def __init__(self, vocab, n_cls, emb=128, filters=128, kernels=(3, 4, 5), drop=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb, filters, k) for k in kernels)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(filters * len(kernels), n_cls)

    def forward(self, x, lengths=None):
        e = self.emb(x).transpose(1, 2)                      # B, E, T
        h = [torch.relu(c(e)).amax(dim=2) for c in self.convs]
        return self.fc(self.drop(torch.cat(h, 1)))


class BiLSTM(nn.Module):
    """Matnni chapdan o'ngga va o'ngdan chapga o'qiydi; oxirgi holatlar + max-pool."""

    def __init__(self, vocab, n_cls, emb=128, hidden=128, layers=1, drop=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(hidden * 4, n_cls)

    def forward(self, x, lengths):
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, _) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, padding_value=-1e4)
        last = torch.cat([h[-2], h[-1]], 1)                  # oldinga + orqaga yakuniy holat
        pooled = out.amax(dim=1)
        return self.fc(self.drop(torch.cat([last, pooled], 1)))


# ----------------------------------------------------------------- yordamchi
def loaders(d, bs):
    def mk(part, shuffle):
        ds = TensorDataset(torch.from_numpy(d[f"X_{part}"]).long(),
                           torch.from_numpy(d[f"len_{part}"]).long(),
                           torch.from_numpy(d[f"y_{part}"]).long())
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0, pin_memory=True)
    return mk("train", True), mk("val", False), mk("test", False)


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    ps, t0 = [], time.time()
    for x, l, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            ps.append(model(x.to(dev, non_blocking=True), l.to(dev)).float().argmax(1).cpu())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(ps).numpy(), time.time() - t0


def run(name, d, meta, args, dev):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    labels, n_cls, V = meta["labels"], len(meta["labels"]), meta["vocab_size"]
    model = (TextCNN(V, n_cls) if name == "cnn" else BiLSTM(V, n_cls)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    n_emb = model.emb.weight.numel()
    tr, va, te = loaders(d, args.bs)

    # toifalar notekis -> og'irlik (kam toifaga ko'proq)
    counts = np.bincount(d["y_train"], minlength=n_cls)
    w = torch.tensor(counts.sum() / (n_cls * counts), dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    print(f"\n=== {name.upper()}  parametrlar: {n_params:,} (embedding: {n_emb:,})")
    hist, best_f1, best_ep, bad = [], -1, 0, 0
    t_train = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, l, y in tr:
            x, l, y = x.to(dev, non_blocking=True), l.to(dev), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = lossf(model(x, l), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.time() - t0
        t_train += ep_time
        vp, _ = predict(model, va, dev)
        vf1 = f1_score(d["y_val"], vp, average="macro")
        vacc = accuracy_score(d["y_val"], vp)
        hist.append({"epoch": ep, "loss": tot / n, "val_acc": vacc, "val_f1": vf1, "sec": ep_time})
        print(f"  epoch {ep:2d}  loss {tot / n:.4f}  val_acc {vacc:.4f}  val_F1 {vf1:.4f}  {ep_time:.1f}s", flush=True)
        if vf1 > best_f1:
            best_f1, best_ep, bad = vf1, ep, 0
            torch.save(model.state_dict(), OUT / f"{name}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  erta to'xtatish: {args.patience} epoch yaxshilanmadi")
                break

    model.load_state_dict(torch.load(OUT / f"{name}.pt", map_location=dev))
    tp, t_inf = predict(model, te, dev)
    yt = d["y_test"]
    acc = accuracy_score(yt, tp)
    f1m = f1_score(yt, tp, average="macro")
    rep = classification_report(yt, tp, target_names=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(yt, tp)

    # uzun va qisqa matnlar bo'yicha (BiLSTM uzun matnda yaxshiroqmi?)
    nw = d["nwords_test"]
    med = int(np.median(nw))
    by_len = {f"qisqa (<= {med} so'z)": float(f1_score(yt[nw <= med], tp[nw <= med], average="macro")),
              f"uzun (> {med} so'z)": float(f1_score(yt[nw > med], tp[nw > med], average="macro"))}

    plt.figure(figsize=(9, 7.5))
    cmn = cm / cm.sum(1, keepdims=True)
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=False)
    plt.xlabel("Bashorat")
    plt.ylabel("Haqiqiy toifa")
    plt.title(f"{name.upper()} — xatoliklar matritsasi (test)  acc={acc:.3f}  F1={f1m:.3f}")
    plt.tight_layout()
    plt.savefig(OUT / f"confusion_{name}.png", dpi=130)
    plt.close()

    # eng ko'p adashtirilgan juftliklar
    off = [(labels[i], labels[j], int(cm[i, j])) for i in range(n_cls) for j in range(n_cls) if i != j]
    off.sort(key=lambda x: -x[2])

    res = {
        "model": name, "params": n_params, "params_embedding": n_emb,
        "test_acc": acc, "test_macro_f1": f1m, "best_epoch": best_ep, "epochs_run": len(hist),
        "train_time_sec": t_train, "sec_per_epoch": t_train / len(hist),
        "test_inference_sec": t_inf, "test_samples": int(len(yt)),
        "per_class_f1": {l: rep[l]["f1-score"] for l in labels},
        "f1_by_length": by_len, "top_confusions": off[:8], "history": hist,
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
    }
    (OUT / f"metrics_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"  TEST: acc {acc:.4f}  macro-F1 {f1m:.4f}  o'qish {t_train:.0f}s  inferens {t_inf:.2f}s")
    return res


def compare(results, meta):
    labels = meta["labels"]
    L = ["# CNN va BiLSTM solishtirish", "",
         f"Ma'lumot: train {meta['sizes']['train']}, val {meta['sizes']['val']}, test {meta['sizes']['test']} maqola, "
         f"{len(labels)} toifa, lug'at {meta['vocab_size']}, max {meta['max_len']} so'z.", "",
         "| Ko'rsatkich | " + " | ".join(r["model"].upper() for r in results) + " |",
         "|---|" + "---|" * len(results)]
    rows = [("Test aniqligi", lambda r: f"{r['test_acc']:.4f}"),
            ("Test macro-F1", lambda r: f"{r['test_macro_f1']:.4f}"),
            ("Parametrlar", lambda r: f"{r['params']:,}"),
            ("  shundan embedding", lambda r: f"{r['params_embedding']:,}"),
            ("O'qish vaqti (jami)", lambda r: f"{r['train_time_sec']:.0f} s"),
            ("Bir epoch", lambda r: f"{r['sec_per_epoch']:.1f} s"),
            ("Epochlar (eng yaxshi)", lambda r: f"{r['epochs_run']} ({r['best_epoch']})"),
            ("Test inferens", lambda r: f"{r['test_inference_sec']:.2f} s")]
    for k in results[0]["f1_by_length"]:
        rows.append((f"F1, {k}", lambda r, k=k: f"{r['f1_by_length'][k]:.4f}"))
    for name, f in rows:
        L.append(f"| {name} | " + " | ".join(f(r) for r in results) + " |")
    L += ["", "## Toifalar bo'yicha F1", "", "| Toifa | " + " | ".join(r["model"].upper() for r in results) + " |",
          "|---|" + "---|" * len(results)]
    for l in labels:
        L.append(f"| {l} | " + " | ".join(f"{r['per_class_f1'][l]:.3f}" for r in results) + " |")
    L += ["", "## Eng ko'p adashtirilgan juftliklar (haqiqiy -> bashorat: soni)", ""]
    for r in results:
        L.append(f"- **{r['model'].upper()}**: " + "; ".join(f"{a} -> {b}: {n}" for a, b, n in r["top_confusions"][:6]))
    (OUT / "comparison.md").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "bilstm", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Qurilma:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU")
    d = dict(np.load(DATA / "dataset.npz"))
    meta = json.loads((DATA / "meta.json").read_text())
    names = ["cnn", "bilstm"] if a.model == "both" else [a.model]
    results = [run(n, d, meta, a, dev) for n in names]
    if len(results) == 2:
        compare(results, meta)


if __name__ == "__main__":
    main()
