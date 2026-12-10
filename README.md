# O'zbekcha yangiliklarni toifalash: 1D-CNN va BiLSTM

O'zbek tilidagi yangilik maqolalarini 10 ta toifaga ajratish va ikki arxitekturani solishtirish.

**Toifalar:** sport, siyosat, iqtisod, texnologiya, madaniyat, jahon, salomatlik, avto, jamiyat, talim

**Ma'lumot:** 7 ta o'zbek yangilik saytidan yig'ilgan 68 678 ta maqola (train 54 942 / val 6 868 / test 6 868).
Lotin (shu jumladan 2026 yilgi yangi harflar) va kirill yozuvlari bir xil lotinga keltiriladi (`translit.py`).
Xom baza mualliflik huquqi va hajmi sababli repoga kiritilmagan.

## Natijalar

| Ko'rsatkich | CNN | BiLSTM |
|---|---|---|
| Test aniqligi | 0.8618 | 0.8646 |
| Test macro-F1 | 0.8533 | 0.8580 |
| Parametrlar | 7.88 M | 7.95 M |
| O'qitish vaqti | 209 s | 592 s |

Batafsil: [`natijalar/comparison.md`](natijalar/comparison.md), chalkashlik matritsalari: `natijalar/confusion_*.png`.

## Tuzilma

- `scraper/crawl.py`, `sites.py`, `extract.py`: maqolalarni yig'ish
- `scraper/qa.py`: yorliqlarni tekshirish
- `scraper/prep.py`: tozalash, tokenizatsiya, lug'at
- `scraper/train.py`: CNN va BiLSTMni o'qitish
- `scraper/predict.py`: yangi matnni toifalash
- `natijalar/`: o'qitilgan modellar (`cnn.pt`, `bilstm.pt`) va metrikalar
- `data/vocab.json`, `data/meta.json`: lug'at va toifalar

## Ishlatish

```bash
pip install -r requirements.txt
cd scraper
python predict.py "maqola matni ..."
```
