"""Manba saytlar va toifalar xaritasi.

Har bir sayt uchun:
  categories : {sayt_bo'limi: bizning_toifa}
  list_url   : bo'lim ro'yxati sahifasi (page raqami bilan); kun.uz uchun "cursor"
  article_re : maqola havolasini taniydigan regex
  label_from : toifa qayerdan olinadi
      "meta"    -> maqola sahifasidagi article:section / articleSection / breadcrumb
      "url"     -> maqola URL yo'lidagi bo'lim nomi (xabar.uz/sport/...)
      "listing" -> ro'yxat sahifasidan (yon panel havolalari chastota bilan tozalanadi)
"""

LABELS = ["sport", "siyosat", "iqtisod", "texnologiya", "madaniyat",
          "jahon", "salomatlik", "avto", "jamiyat", "talim"]

# Keng toifalar: saytlar ularni qo'shimcha teg sifatida ham yozadi (masalan, texnologiya
# maqolasiga "Dunyo"). Aniq mavzu (sport, texnologiya...) topilsa, u ustun turadi.
BROAD_LABELS = {"jahon", "jamiyat"}

SITES = {
    "kun.uz": {
        "base": "https://kun.uz",
        "pagination": "cursor",  # ?next=<ISO vaqt> havolasi orqali
        "list_url": "https://kun.uz/news/category/{cat}",
        "categories": {
            "sport": "sport",
            "iqtisodiyot": "iqtisod",
            "biznes": "iqtisod",
            "moliya": "iqtisod",
            "texnologiya": "texnologiya",
            "jahon": "jahon",
            "soglom-hayot": "salomatlik",
            "avto": "avto",
            "jamiyat": "jamiyat",
            "talim": "talim",
        },
        "article_re": r"/news/20\d\d/\d\d/\d\d/[a-z0-9\-]+",
        "label_from": "meta",
    },
    "gazeta.uz": {
        "base": "https://www.gazeta.uz",
        "pagination": "page",
        "list_url": "https://www.gazeta.uz/uz/{cat}/?page={page}",
        "categories": {
            "sport": "sport",
            "politics": "siyosat",
            "economy": "iqtisod",
            "culture": "madaniyat",
            "world": "jahon",
            "society": "jamiyat",
        },
        "article_re": r"/uz/20\d\d/\d\d/\d\d/[a-z0-9\-]+/",
        "label_from": "meta",
    },
    "xabar.uz": {
        "base": "https://xabar.uz",
        "pagination": "load",  # ?load=N birinchi N ta maqolani bitta sahifada beradi
        "list_url": "https://xabar.uz/{cat}?load={load}",
        "categories": {
            "sport": "sport",
            "siyosat": "siyosat",
            "iqtisodiyot": "iqtisod",
            "biznes": "iqtisod",
            "texnologiya": "texnologiya",
            "madaniyat": "madaniyat",
            "xorij": "jahon",
            "avtomobil": "avto",
            "jamiyat": "jamiyat",
            "talim": "talim",
        },
        "article_re": r"https://xabar\.uz/(?:sport|siyosat|iqtisodiyot|biznes|texnologiya|madaniyat|xorij|avtomobil|jamiyat|talim)/[a-z0-9\-]+",
        "label_from": "url",
        "body_selector": ".post__body",
        "url_cat_re": r"xabar\.uz/([a-z\-]+)/",
    },
    "zamin.uz": {
        "base": "https://zamin.uz",
        "pagination": "page",
        "list_url": "https://zamin.uz/{cat}/page/{page}/",
        "categories": {
            "sport": "sport",
            "iqtisodiyot": "iqtisod",
            "texnologiya": "texnologiya",
            "madaniyat": "madaniyat",
            "dunyo": "jahon",
            "tibbiyot": "salomatlik",
            "avto": "avto",
            "jamiyat": "jamiyat",
        },
        "article_re": r"https://zamin\.uz/(?:sport|iqtisodiyot|texnologiya|madaniyat|dunyo|tibbiyot|avto|jamiyat)/\d+-[a-z0-9\-]+\.html",
        "label_from": "url",
        "url_cat_re": r"zamin\.uz/([a-z\-]+)/\d+",
    },
    "daryo.uz": {
        "base": "https://daryo.uz",
        "pagination": "page",
        "list_url": "https://daryo.uz/category/{cat}/page/{page}/",
        "categories": {
            "sport": "sport",
            "iqtisodiyot": "iqtisod",
            "texnologiyalar": "texnologiya",
            "madaniyat": "madaniyat",
            "dunyo": "jahon",
            "salomatlik": "salomatlik",
            "avto": "avto",
            "talim": "talim",
        },
        "article_re": r"/20\d\d/\d\d/\d\d/[a-z0-9\-]+/",
        "label_from": "meta",
    },
    "aniq.uz": {
        "base": "https://aniq.uz",
        "pagination": "page",
        "list_url": "https://aniq.uz/{cat}?page={page}",
        "categories": {
            "sport": "sport",
            "siyosat": "siyosat",
            "iktisod": "iqtisod",
            "biznes": "iqtisod",
            "fan-va-texnika": "texnologiya",
            "xorij": "jahon",
            "salomatlik": "salomatlik",
            "avto": "avto",
            "talim": "talim",
        },
        "article_re": r"https://aniq\.uz/yangiliklar/[a-z0-9\-]+",
        "label_from": "meta",
        "body_selector": ".news-item-detail .news-item_text",
        # aniq.uz deyarli hamma maqolaga "Siyosat" tegini qo'shadi: boshqa toifa bo'lsa, o'shani olamiz
        "weak_labels": ["siyosat"],
    },
    "qalampir.uz": {
        "base": "https://qalampir.uz",
        # bo'lim sahifasidagi "Ko'proq yuklash" tugmasi ishlatadigan AJAX manzil (faqat shu bo'lim)
        "pagination": "offset",
        "list_url": "https://qalampir.uz/uz/post/category-ajax?id={cid}&limit=30&offset={offset}",
        "offset0": 4, "offset_step": 30,
        "cat_ids": {"sport": 12, "texnologiya": 8, "madaniyat-sanat": 4,
                    "olam": 3, "salomatlik": 9, "jamiyat": 2},
        "categories": {
            "sport": "sport",
            "texnologiya": "texnologiya",
            "madaniyat-sanat": "madaniyat",
            "olam": "jahon",
            "salomatlik": "salomatlik",
            "jamiyat": "jamiyat",
        },
        "article_re": r"/uz/news/[^\"'/?#\s]+-\d+",
        "label_from": "listing",
    },
}

# Maqola sahifasidagi bo'lim nomi (meta/breadcrumb, lotin yoki kirill) -> bizning toifa.
# Kalitlar kichik harfda, lotinga o'girilgan holda solishtiriladi (normalize_section).
SECTION_MAP = {
    "sport": "sport",
    "ufc": "sport",
    "futbol": "sport",
    "siyosat": "siyosat",
    "politics": "siyosat",
    "iqtisodiyot": "iqtisod",
    "iqtisod": "iqtisod",
    "economy": "iqtisod",
    "biznes": "iqtisod",
    "moliya": "iqtisod",
    "texnologiya": "texnologiya",
    "texnologiyalar": "texnologiya",
    "fan va texnika": "texnologiya",
    "fan-texnika": "texnologiya",
    "fan-texnologiya": "texnologiya",
    "fan va texnologiya": "texnologiya",
    "hi-tech": "texnologiya",
    "madaniyat": "madaniyat",
    "madaniyat va san'at": "madaniyat",
    "madaniyat-san'at": "madaniyat",
    "culture": "madaniyat",
    "shou-biznes": "madaniyat",
    "kino": "madaniyat",
    "musiqa": "madaniyat",
    "adabiyot": "madaniyat",
    "jahon": "jahon", "dunyo": "jahon", "xorij": "jahon", "olam": "jahon", "world": "jahon",
    "salomatlik": "salomatlik", "sog'lom hayot": "salomatlik", "tibbiyot": "salomatlik",
    "health": "salomatlik",
    "avto": "avto", "avtomobil": "avto", "auto": "avto",
    "jamiyat": "jamiyat", "society": "jamiyat",
    "ta'lim": "talim", "talim": "talim", "education": "talim",
}

# Mavzu emas, joy yoki format bildiradigan teglar: toifani aniqlashda e'tiborga olinmaydi
NEUTRAL_SECTIONS = {
    "o'zbekiston", "hodisalar", "bilasizmi", "yangiliklar",
    "toshkent", "markaziy osiyo", "aniq.uz", "bosh sahifa", "bo'sh sahifa",
}
