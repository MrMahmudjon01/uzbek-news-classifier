"""Belgilar sifatini tekshirish (CNN/BiLSTM o'qitish EMAS).

1) Takroriy maqolalar: bir xil matn turli saytlarda / turli belgilar bilan.
2) Yordamchi model (TF-IDF + Logistic Regression) 5-fold cross-validation bilan har bir
   maqola uchun "ko'rmagan holda" bashorat beradi. Model ishonch bilan boshqa toifa degan
   maqolalar = shubhali (qo'lda ko'rib chiqiladi).
3) Har toifadan tasodifiy 50 ta maqola - qo'lda nazorat uchun.

Natijalar bazaga yoziladi: qa_suspects, qa_sample jadvallari; articles ga label_checked,
review_note ustunlari qo'shiladi (asl label o'zgarmaydi).
"""
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from translit import to_latin

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "baza" / "news.db"
OUT = ROOT / "qa"
P_PRED, P_LABEL = 0.80, 0.10  # shubhali: model >=80% boshqa toifa, o'z belgisiga <=10%
P_RELABEL = 0.90              # qo'lda tekshiruv: >=0.90 da model ~90% to'g'ri -> toifa almashtiriladi;
                              # 0.80-0.90 da ~60% -> noaniq, o'qitishdan chiqariladi

_NONWORD = re.compile(r"[^a-z'\s]+")


def norm(s: str) -> str:
    s = to_latin(s or "").lower()
    s = _NONWORD.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    cols = {r[1] for r in con.execute("PRAGMA table_info(articles)")}
    for c, typ in (("label_checked", "TEXT"), ("review_note", "TEXT")):
        if c not in cols:
            con.execute(f"ALTER TABLE articles ADD COLUMN {c} {typ}")
    con.commit()

    df = pd.read_sql("SELECT url, site, site_cat, label, label_source, title, text FROM articles WHERE label IS NOT NULL", con)
    print(f"Belgili maqolalar: {len(df)}")
    df["doc"] = (df["title"].fillna("") + " . " + df["text"].fillna("").str[:3000]).map(norm)

    # --- 1) takroriylar
    df["key"] = df["doc"].str[:400]
    dup = df[df.duplicated("key", keep=False)]
    conflict = dup.groupby("key")["label"].nunique()
    n_conf_groups = int((conflict > 1).sum())
    print(f"Takroriy matnlar: {len(dup)} ta maqola ({dup['key'].nunique()} guruh); "
          f"turli belgili guruhlar: {n_conf_groups}")
    # bir xil matn turli toifada -> hammasini chiqaramiz; bir xil toifada -> birinchisi qoladi
    bad_keys = set(conflict[conflict > 1].index)
    df = df[~df["key"].isin(bad_keys)].drop_duplicates("key", keep="first").reset_index(drop=True)
    con.execute("UPDATE articles SET review_note=NULL, label_checked=NULL")
    con.executemany("UPDATE articles SET review_note='duplicate' WHERE url=?",
                    [(u,) for u in dup.loc[~dup["url"].isin(df["url"]) & ~dup["key"].isin(bad_keys), "url"]])
    con.executemany("UPDATE articles SET review_note='duplicate_conflict' WHERE url=?",
                    [(u,) for u in dup.loc[dup["key"].isin(bad_keys), "url"]])

    # --- 2) yordamchi model, cross-validation
    labels = sorted(df["label"].unique())
    y = df["label"].map({l: i for i, l in enumerate(labels)}).values
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, max_features=300_000, sublinear_tf=True)
    X = vec.fit_transform(df["doc"])
    print(f"TF-IDF: {X.shape}, {time.time() - t0:.0f}s")
    clf = LogisticRegression(C=4.0, max_iter=300, solver="saga")
    proba = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba", n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    pred = proba.argmax(1)
    df["pred"] = [labels[i] for i in pred]
    df["p_pred"] = proba.max(1)
    df["p_label"] = proba[np.arange(len(y)), y]
    acc = (pred == y).mean()
    print(f"Yordamchi model CV aniqligi: {acc:.3f}  ({time.time() - t0:.0f}s)")

    sus = df[(df["pred"] != df["label"]) & (df["p_pred"] >= P_PRED) & (df["p_label"] <= P_LABEL)].copy()
    sus = sus.sort_values("p_pred", ascending=False)
    print(f"Shubhali: {len(sus)} ta ({len(sus) / len(df):.1%})")
    print("\nShubhali juftliklar (belgi -> model):")
    print(sus.groupby(["label", "pred"]).size().sort_values(ascending=False).head(25).to_string())
    print("\nShubhalilar sayt bo'yicha (ulushi):")
    print((sus["site"].value_counts() / df["site"].value_counts()).dropna().sort_values(ascending=False).round(3).to_string())

    keep = ["url", "site", "site_cat", "label", "label_source", "pred", "p_pred", "p_label", "title"]
    sus["snippet"] = sus["text"].str[:300]
    sus[keep + ["snippet"]].to_sql("qa_suspects", con, if_exists="replace", index=False)

    # --- belgilarni tuzatish (asl label o'zgarmaydi)
    relab = sus[sus["p_pred"] >= P_RELABEL]
    drop = sus[sus["p_pred"] < P_RELABEL]
    con.executemany("UPDATE articles SET label_checked=?, review_note='relabel_model' WHERE url=?",
                    list(zip(relab["pred"], relab["url"])))
    con.executemany("UPDATE articles SET label_checked='remove', review_note='uncertain' WHERE url=?",
                    [(u,) for u in drop["url"]])
    con.execute("UPDATE articles SET label_checked='remove' WHERE review_note IN ('duplicate','duplicate_conflict')")
    print(f"Toifasi almashtirildi: {len(relab)}, noaniq (chiqarildi): {len(drop)}")

    # --- 3) tasodifiy nazorat namunasi
    samp = df.groupby("label").sample(n=50, random_state=1).copy()
    samp["snippet"] = samp["text"].str[:300]
    samp[keep + ["snippet"]].to_sql("qa_sample", con, if_exists="replace", index=False)

    # o'qish uchun ixcham fayllar
    def dump(frame, path):
        with open(path, "w") as f:
            for i, r in enumerate(frame.itertuples()):
                f.write(f"{i}\t{r.site}\t{r.label}->{r.pred}({r.p_pred:.2f})\t{to_latin(r.title)[:110]}\t"
                        f"{to_latin(r.snippet)[:220]}\n".replace("\r", " "))
    dump(sus, OUT / "suspects.tsv")
    dump(samp, OUT / "sample.tsv")
    con.commit()
    print(f"\nFayllar: {OUT}/suspects.tsv, {OUT}/sample.tsv   Jami: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
