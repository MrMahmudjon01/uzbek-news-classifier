"""Bazadan o'qitish uchun ma'lumot tayyorlash.

Tozalash: kirill -> lotin, yangi lotin harflari (ş ç ğ ö) -> sh ch g' o', kichik harf,
tinish belgilari va raqamlarni olib tashlash, takroriy maqolalarni chiqarish.
Tokenizatsiya: so'zlar bo'yicha, lug'at faqat TRAIN qismidan quriladi (ma'lumot sizib ketmasin).
Bo'linish: 80/10/10, toifalar bo'yicha stratifikatsiya, seed=42.

Natija: uzbek_news/data/dataset.npz, vocab.json, meta.json
"""
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sites import LABELS
from translit import to_latin

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "baza" / "news.db"
OUT = ROOT / "data"
MAX_LEN = 400        # so'z; maqolalarning ~75% shu uzunlikka sig'adi (meta.json da tekshiriladi)
MAX_VOCAB = 60_000
MIN_FREQ = 3
PAD, UNK = 0, 1

# saytlar matn oxiriga qo'shadigan imzo/reklama iboralari - model sayt nomini "yodlab" olmasin
_SITE_NOISE = re.compile(
    r"\b(kun\.uz|kun uz|daryo\.uz|daryo|gazeta\.uz|xabar\.uz|zamin\.uz|aniq\.uz|qalampir\.uz|qalampir|"
    r"telegram|instagram|facebook|youtube|kanalimiz|obuna bo'ling|reklama)\b")
_NONLETTER = re.compile(r"[^a-z'\s]+")
_APOS_EDGE = re.compile(r"(?<![a-z])'|'(?![a-z])")


def clean(text: str) -> str:
    s = to_latin(text or "").lower()
    s = s.replace("’", "'").replace("‘", "'")
    s = _NONLETTER.sub(" ", s)          # tinish belgilari, raqamlar, emoji
    s = _APOS_EDGE.sub(" ", s)          # so'z ichidagi o' g' ' qoladi, qolgan apostroflar ketadi
    s = _SITE_NOISE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    cols = {r[1] for r in con.execute("PRAGMA table_info(articles)")}
    lab_expr = "COALESCE(label_checked, label)" if "label_checked" in cols else "label"
    note = "AND COALESCE(review_note,'') NOT IN ('remove')" if "review_note" in cols else ""
    df = pd.read_sql(f"SELECT url, site, {lab_expr} AS label, title, text FROM articles "
                     f"WHERE label IS NOT NULL {note}", con)
    df = df[df["label"] != "remove"]
    print(f"Bazadan: {len(df)} maqola")

    df["clean"] = (df["title"].fillna("") + " . " + df["text"].fillna("")).map(clean)
    df = df.drop(columns=["text"])
    n0 = len(df)
    df["key"] = df["clean"].str[:300]
    nlab = df.groupby("key")["label"].transform("nunique")
    df = df[nlab == 1]                      # bir xil matn turli toifada -> chiqariladi
    df = df.drop_duplicates("key").drop(columns="key")
    print(f"Takroriylar olib tashlandi: {n0 - len(df)}  ->  {len(df)}  ({time.time() - t0:.0f}s)")

    labels = [l for l in LABELS if l in set(df["label"])]
    df["y"] = df["label"].map({l: i for i, l in enumerate(labels)})
    tr, rest = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=42)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["y"], random_state=42)

    cnt = Counter(w for doc in tr["clean"] for w in doc.split())
    vocab = ["<pad>", "<unk>"] + [w for w, c in cnt.most_common(MAX_VOCAB - 2) if c >= MIN_FREQ]
    idx = {w: i for i, w in enumerate(vocab)}

    def encode(docs):
        X = np.zeros((len(docs), MAX_LEN), dtype=np.int32)
        L = np.zeros(len(docs), dtype=np.int32)
        for i, d in enumerate(docs):
            ids = [idx.get(w, UNK) for w in d.split()[:MAX_LEN]]
            X[i, :len(ids)] = ids
            L[i] = max(1, len(ids))
        return X, L

    parts = {}
    for name, part in (("train", tr), ("val", va), ("test", te)):
        X, L = encode(part["clean"].tolist())
        parts[f"X_{name}"], parts[f"len_{name}"], parts[f"y_{name}"] = X, L, part["y"].values.astype(np.int64)
        # to'liq so'z soni (kesilishdan oldin) - "uzun matnlarda kim yaxshi" tahlili uchun
        parts[f"nwords_{name}"] = part["clean"].str.count(" ").values.astype(np.int32) + 1
        parts[f"site_{name}"] = part["site"].values.astype("U12")
    np.savez_compressed(OUT / "dataset.npz", **parts)

    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    nw = df["clean"].str.count(" ") + 1
    unk_rate = float((parts["X_test"] == UNK).sum() / (parts["X_test"] > 0).sum())
    meta = {
        "labels": labels, "max_len": MAX_LEN, "vocab_size": len(vocab),
        "sizes": {k: int(len(v)) for k, v in (("train", tr), ("val", va), ("test", te))},
        "class_counts_train": {labels[k]: int(v) for k, v in tr["y"].value_counts().sort_index().items()},
        "words_per_article": {"median": int(nw.median()), "p75": int(nw.quantile(.75)), "p90": int(nw.quantile(.9))},
        "share_fit_max_len": float((nw <= MAX_LEN).mean()),
        "test_unk_rate": round(unk_rate, 4),
        "label_column": lab_expr,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"Tayyor: {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
