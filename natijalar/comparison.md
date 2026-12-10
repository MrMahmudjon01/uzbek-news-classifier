# CNN va BiLSTM solishtirish

Ma'lumot: train 54942, val 6868, test 6868 maqola, 10 toifa, lug'at 60000, max 400 so'z.

| Ko'rsatkich | CNN | BILSTM |
|---|---|---|
| Test aniqligi | 0.8618 | 0.8646 |
| Test macro-F1 | 0.8533 | 0.8580 |
| Parametrlar | 7,880,842 | 7,949,322 |
|   shundan embedding | 7,680,000 | 7,680,000 |
| O'qish vaqti (jami) | 209 s | 592 s |
| Bir epoch | 19.0 s | 49.3 s |
| Epochlar (eng yaxshi) | 11 (8) | 12 (12) |
| Test inferens | 0.48 s | 0.85 s |
| F1, qisqa (<= 174 so'z) | 0.8531 | 0.8607 |
| F1, uzun (> 174 so'z) | 0.8494 | 0.8512 |

## Toifalar bo'yicha F1

| Toifa | CNN | BILSTM |
|---|---|---|
| sport | 0.981 | 0.981 |
| siyosat | 0.861 | 0.863 |
| iqtisod | 0.806 | 0.786 |
| texnologiya | 0.800 | 0.821 |
| madaniyat | 0.909 | 0.912 |
| jahon | 0.882 | 0.879 |
| salomatlik | 0.876 | 0.875 |
| avto | 0.877 | 0.900 |
| jamiyat | 0.753 | 0.731 |
| talim | 0.788 | 0.832 |

## Eng ko'p adashtirilgan juftliklar (haqiqiy -> bashorat: soni)

- **CNN**: jahon -> texnologiya: 53; jamiyat -> iqtisod: 52; jamiyat -> siyosat: 48; iqtisod -> jamiyat: 38; jahon -> iqtisod: 32; siyosat -> jamiyat: 29
- **BILSTM**: jamiyat -> iqtisod: 108; jahon -> texnologiya: 63; jamiyat -> siyosat: 49; jamiyat -> jahon: 41; siyosat -> iqtisod: 37; jamiyat -> salomatlik: 31
