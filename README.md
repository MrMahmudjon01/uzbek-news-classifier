# O'zbekcha yangiliklarni toifalash: 1D-CNN va BiLSTM

Bu loyihada o'zbek tilidagi yangilik maqolalari avtomatik ravishda **10 ta mavzuga** ajratiladi
va ikki xil chuqur o'rganish arxitekturasi solishtiriladi: **1D konvolyutsion tarmoq (TextCNN)**
va **ikki yo'nalishli LSTM (BiLSTM)**.

Loyiha to'liq jarayonni o'z ichiga oladi: saytlardan ma'lumot yig'ish, yorliqlar sifatini tekshirish,
matnni tozalash, ikkala modelni o'qitish, ularni baholash va yangi matnni toifalash.

```
saytlar ──► crawl.py ──► SQLite baza ──► qa.py ──► prep.py ──► train.py ──► predict.py
            (yig'ish)                   (tekshiruv)  (tozalash)  (CNN, BiLSTM)  (bashorat)
```

---

## 1. Masala

Kirish: maqola matni. Chiqish: maqola qaysi toifaga tegishli ekani.

| # | Toifa | Train'dagi maqolalar |
|---|---|---|
| 0 | sport | 7 917 |
| 1 | siyosat | 5 547 |
| 2 | iqtisod | 4 878 |
| 3 | texnologiya | 4 557 |
| 4 | madaniyat | 5 586 |
| 5 | jahon | 9 294 |
| 6 | salomatlik | 3 157 |
| 7 | avto | 4 390 |
| 8 | jamiyat | 6 982 |
| 9 | talim | 2 634 |

Toifalar teng taqsimlanmagan: eng katta toifa (jahon) eng kichigidan (talim) 3.5 marta katta.
Shu sababli o'qitishda vaznli yo'qotish funksiyasi ishlatilgan, asosiy metrika esa **macro-F1**.

---

## 2. Ma'lumot yig'ish (`scraper/crawl.py`, `sites.py`, `extract.py`)

Maqolalar 7 ta o'zbek yangilik saytidan yig'ilgan:
**kun.uz, gazeta.uz, xabar.uz, zamin.uz, daryo.uz, aniq.uz, qalampir.uz**.

Yig'ish ikki bosqichda boradi:
1. **list**: har bir saytning bo'lim sahifalari varaqlanadi va maqola havolalari to'planadi.
   kun.uz uchun sahifa raqami emas, `?next=<vaqt>` kursori ishlatiladi.
2. **articles**: har bir maqola yuklab olinadi, undan sarlavha, matn, sana va bo'lim nomi ajratiladi.

Muhim qarorlar:
- **Toifa maqola sahifasining o'zidan olinadi** (`article:section` meta tegi, `articleSection`,
  breadcrumb yoki URL yo'li), ro'yxat sahifasidan emas. Sababi: ro'yxat sahifalarining yon panelida
  boshqa bo'limlarning havolalari ham bo'ladi va ular noto'g'ri yorliq olib keladi.
- Har bir saytning bo'lim nomlari umumiy 10 toifaga xaritalangan (`sites.py`: masalan
  `iqtisodiyot`, `biznes`, `moliya` → `iqtisod`).
- **Keng toifalar** (`jahon`, `jamiyat`): saytlar ularni qo'shimcha teg sifatida ham qo'yadi.
  Agar maqolada aniqroq mavzu (sport, texnologiya...) bo'lsa, o'sha mavzu ustun turadi.
- Yig'ish asinxron (`aiohttp`) va parallel ishlaydi: bir vaqtda bir nechta kanal ochiladi,
  bitta saytga esa cheklangan miqdorda so'rov yuboriladi. HTML tahlili alohida jarayonlarda bajariladi.
  Qayta ishga tushirilsa, bazada bor maqolalar qayta yuklanmaydi.

```bash
python crawl.py                                    # ikkala bosqich
python crawl.py --stage list --sites kun.uz,daryo.uz
python crawl.py --workers 16 --per-host 4 --per-label 8000
```

Natija `baza/news.db` (SQLite) fayliga yoziladi.

---

## 3. Yorliqlar sifatini tekshirish (`scraper/qa.py`)

Saytlardagi bo'lim har doim ham maqola mazmuniga mos kelmaydi, shuning uchun o'qitishdan **oldin**
yorliqlar tekshirildi:

1. **Takroriy maqolalar**: bir xil matn turli saytlarda yoki turli yorliq bilan uchrasa, aniqlanadi.
2. **Yordamchi model**: TF-IDF + Logistic Regression 5-fold cross-validation bilan har bir maqola
   uchun uni "ko'rmagan holda" bashorat beradi. Model boshqa toifani ishonch bilan aytgan maqolalar
   shubhali deb belgilanadi va qo'lda ko'rib chiqiladi.
3. **Tasodifiy namuna**: har toifadan 50 tadan maqola qo'lda nazorat qilinadi.

Natijada **749 ta maqolaning yorlig'i to'g'rilandi** va **611 tasi olib tashlandi**.
Asl yorliq bazada o'zgarmay qoladi, tuzatilgani `label_checked` ustuniga yoziladi.
aniq.uz maqolalari qayta yuklandi, chunki ular matni o'rniga yon panel matni olingan edi.

---

## 4. Matnni tayyorlash (`scraper/prep.py`, `translit.py`)

O'zbek tilida bir vaqtda bir nechta yozuv ishlatiladi, shuning uchun hamma narsa bitta ko'rinishga keltiriladi:

- **Kirill → lotin** (`translit.py`, rasmiy imlo bo'yicha; masalan, "е" so'z boshida va unlidan keyin "ye").
  gazeta.uz, aniq.uz, xabar.uz maqolalarining ko'pi kirillda.
- **Yangi lotin harflari** (ş ç ğ ö, kun.uz va qalampir.uz ishlatadi) → `sh ch g' o'`.
- Kichik harfga o'tkazish; raqam va tinish belgilarini olib tashlash (apostrof so'z ichida saqlanadi).
- **Sayt nomlari va imzolarni olib tashlash** (`kun.uz`, `telegram`, `obuna bo'ling`...).
  Aks holda model mazmunni emas, qaysi saytdanligini "yodlab" olishi mumkin.
- Takroriy maqolalar chiqariladi.

Tokenizatsiya so'zlar bo'yicha. **Lug'at faqat train qismidan quriladi**, shunda test ma'lumoti
o'qitishga sizib kirmaydi.

| Parametr | Qiymat |
|---|---|
| Bo'linish | 80 / 10 / 10, toifalar bo'yicha stratifikatsiya, `seed=42` |
| Hajm | train 54 942, val 6 868, test 6 868 (jami 68 678) |
| Lug'at | 60 000 so'z (kamida 3 marta uchragan) + `PAD`, `UNK` |
| Maksimal uzunlik | 400 so'z (maqolalarning 87.7% i to'liq sig'adi) |
| Maqola uzunligi | mediana 174, 75-persentil 279, 90-persentil 450 so'z |
| Testdagi noma'lum so'zlar | 4.6% |

Natija: `data/dataset.npz` (repoda yo'q), `data/vocab.json`, `data/meta.json`.

---

## 5. Modellar (`scraper/train.py`)

Ikkala model ham **128 o'lchamli embedding** qatlamidan boshlanadi va noldan o'qitiladi.

### TextCNN
```
Embedding(60000, 128)
 ├─ Conv1d(k=3, 128 filtr) → ReLU → global max-pool
 ├─ Conv1d(k=4, 128 filtr) → ReLU → global max-pool
 └─ Conv1d(k=5, 128 filtr) → ReLU → global max-pool
concat (384) → Dropout(0.5) → Linear(10)
```
Har bir filtr 3, 4 yoki 5 so'zdan iborat iboralarni topadi, max-pool esa ularning matnning
istalgan joyida uchraganini aniqlaydi.

### BiLSTM
```
Embedding(60000, 128) → Dropout(0.5)
→ BiLSTM(128 yashirin, 1 qatlam), packed sequence (padding hisobga olinmaydi)
→ [oldinga va orqaga yakuniy holat (256)  +  vaqt bo'yicha max-pool (256)]
→ Dropout(0.5) → Linear(10)
```
LSTM matnni ketma-ket ikki tomondan o'qiydi va so'zlar tartibini hisobga oladi.

### O'qitish sozlamalari
| | |
|---|---|
| Yo'qotish | toifa vaznli CrossEntropy (`w_c = N / (K · n_c)`) |
| Optimizator | AdamW, lr = 1e-3, weight decay = 1e-4 |
| Batch | 64 |
| Epochlar | 12 gacha, val macro-F1 bo'yicha erta to'xtatish (patience = 3) |
| Boshqalar | gradient clipping 5.0, mixed precision (fp16) |
| Saqlash | val macro-F1 eng yaxshi bo'lgan epochdagi og'irliklar |
| Uskuna | NVIDIA RTX 2050 |

```bash
python train.py --model both          # yoki cnn / bilstm
python train.py --model bilstm --epochs 20 --patience 4
```

---

## 6. Natijalar

| Ko'rsatkich | CNN | BiLSTM |
|---|---|---|
| **Test aniqligi** | 0.8618 | **0.8646** |
| **Test macro-F1** | 0.8533 | **0.8580** |
| Parametrlar | 7 880 842 | 7 949 322 |
| shundan embedding | 7 680 000 | 7 680 000 |
| O'qitish vaqti (jami) | **209 s** | 592 s |
| Bir epoch | **19.0 s** | 49.3 s |
| Epochlar (eng yaxshisi) | 11 (8) | 12 (12) |
| Testda bashorat (6 868 maqola) | **0.48 s** | 0.85 s |
| F1, qisqa maqolalar (≤ 174 so'z) | 0.8531 | 0.8607 |
| F1, uzun maqolalar (> 174 so'z) | 0.8494 | 0.8512 |

### Toifalar bo'yicha F1
| Toifa | CNN | BiLSTM |
|---|---|---|
| sport | 0.981 | 0.981 |
| madaniyat | 0.909 | 0.912 |
| avto | 0.877 | 0.900 |
| jahon | 0.882 | 0.879 |
| salomatlik | 0.876 | 0.875 |
| siyosat | 0.861 | 0.863 |
| talim | 0.788 | 0.832 |
| texnologiya | 0.800 | 0.821 |
| iqtisod | 0.806 | 0.786 |
| jamiyat | 0.753 | 0.731 |

Chalkashlik matritsalari:

| CNN | BiLSTM |
|---|---|
| ![CNN](natijalar/confusion_cnn.png) | ![BiLSTM](natijalar/confusion_bilstm.png) |

### Xulosalar
- **Aniqlik deyarli bir xil.** BiLSTM macro-F1 bo'yicha bor-yo'g'i 0.5 punkt yuqori, lekin
  **CNN 2.8 marta tezroq o'qiladi** va bashoratni 1.8 marta tezroq beradi.
  Real foydalanish uchun CNN qulayroq.
- Parametrlarning **~97% i embedding qatlamida**. Modellar orasidagi farq aslida embeddingdan keyingi
  kichik qism: CNN da ~200 ming, BiLSTM da ~270 ming parametr.
- **BiLSTM hali to'liq o'qitilmagan**: eng yaxshi natija oxirgi, 12-epochda olindi.
  Ko'proq epoch bilan natija oshishi mumkin. CNN esa 8-epochda eng yaxshi natijaga chiqdi.
- **Eng oson toifa sport** (F1 0.98): lug'ati juda o'ziga xos. Madaniyat va avto ham yaxshi ajratiladi.
- **Eng qiyin toifa jamiyat**: u boshqa toifalar bilan mazmunan kesishadi. Eng ko'p adashishlar:
  - jamiyat → iqtisod (CNN 52, BiLSTM 108)
  - jahon → texnologiya (53 / 63): xorijdagi texnologiya yangiliklari
  - jamiyat → siyosat (48 / 49)

  Bu xatolarning bir qismi modelning emas, saytlardagi yorliqlarning noaniqligidan kelib chiqadi:
  bitta maqola haqiqatan ham ikki toifaga tegishli bo'lishi mumkin.
- Maqola uzunligi natijaga deyarli ta'sir qilmaydi. BiLSTM qisqa matnlarda biroz yaxshiroq.

---

## 7. Yangi matnni toifalash (`scraper/predict.py`)

```bash
cd scraper
python predict.py "O'zbekiston terma jamoasi Osiyo kubogida navbatdagi g'alabani qo'lga kiritdi"
```
Natija: har bir model uchun eng ehtimolli 3 ta toifa va ularning ehtimoli:
```json
{"cnn":    [["sport", 1.0], ["madaniyat", 0.0], ["talim", 0.0]],
 "bilstm": [["sport", 1.0], ["iqtisod", 0.0], ["madaniyat", 0.0]]}
```

Python ichidan:
```python
from predict import Predictor
p = Predictor()            # GPU bo'lsa GPU, aks holda CPU
p.predict("maqola matni ...", top=3)
```
Matn kirill yoki lotinda bo'lishi mumkin, tozalash avtomatik bajariladi.

---

## 8. O'rnatish

```bash
git clone https://github.com/MrMahmudjon01/uzbek-news-classifier.git
cd uzbek-news-classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
GPU bilan o'qitish uchun CUDA'li PyTorch kerak. Bashorat CPU da ham ishlaydi.

## 9. Repo tuzilmasi

```
uzbek-news-classifier/
├── scraper/
│   ├── sites.py       # saytlar, bo'limlar → toifalar xaritasi
│   ├── crawl.py       # parallel yig'ish (list → articles)
│   ├── extract.py     # sahifadan sarlavha, matn, sana, bo'limni ajratish
│   ├── translit.py    # kirill → lotin
│   ├── qa.py          # yorliqlar sifatini tekshirish
│   ├── prep.py        # tozalash, lug'at, train/val/test
│   ├── train.py       # TextCNN va BiLSTM, o'qitish va baholash
│   └── predict.py     # yangi matnni toifalash
├── data/
│   ├── meta.json      # toifalar, hajmlar, statistika
│   └── vocab.json     # lug'at (60 000 so'z)
├── natijalar/
│   ├── cnn.pt, bilstm.pt          # o'qitilgan modellar
│   ├── metrics_*.json             # barcha metrikalar va epochlar tarixi
│   ├── confusion_*.png            # chalkashlik matritsalari
│   └── comparison.md              # solishtirish jadvali
└── requirements.txt
```

**Repoga kiritilmagan:** `baza/news.db` (≈350 MB, saytlardan yig'ilgan matnlar), `data/dataset.npz`
va loglar. Ular hajmi va maqolalarning mualliflik huquqi sababli repoda yo'q.
Bazani `crawl.py` bilan qayta yig'ish, keyin `qa.py` → `prep.py` → `train.py` ni ishga tushirish mumkin.

## 10. Keyingi qadamlar
- BiLSTM ni ko'proq epoch bilan o'qitish
- Oldindan o'qitilgan embeddinglar (fastText uz) yoki transformer (XLM-R, BERTbek) bilan solishtirish
- jamiyat toifasini aniqlashtirish yoki ko'p yorliqli (multi-label) qo'yilishga o'tish
