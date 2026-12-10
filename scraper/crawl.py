"""O'zbek yangiliklarini parallel yig'ish.

Ikki bosqich:
  1) list     - bo'lim sahifalarini varaqlab maqola havolalarini yig'ish
  2) articles - maqolalarni yuklab, matn + toifani bazaga yozish

Ishga tushirish (loyiha papkasidan):
  ../../.venv/bin/python crawl.py                 # ikkala bosqich
  ../../.venv/bin/python crawl.py --stage list
  ../../.venv/bin/python crawl.py --workers 8 --pause 0.001 --per-label 4000

Qayta ishga tushirilsa, bazada bor narsani qayta yuklamaydi (davom ettiradi).
"""
import argparse
import asyncio
import logging
import math
import random
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urljoin, urlparse

import aiohttp
from tqdm import tqdm

from extract import extract, map_section, normalize_section
from sites import BROAD_LABELS, LABELS, NEUTRAL_SECTIONS, SITES
from translit import cyrillic_ratio

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "baza" / "news.db"
LOG_PATH = ROOT / "logs" / "crawl.log"

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
MIN_CHARS = 200          # bundan qisqa matn tashlanadi
SIDEBAR_PAGES = 4        # shuncha ro'yxat sahifasida uchragan havola = yon panel
MAX_PAGES = 800

log = logging.getLogger("crawl")
POOL = None  # HTML tahlili uchun jarayonlar (main() da yaratiladi)


# ----------------------------------------------------------------- baza
SCHEMA = """
CREATE TABLE IF NOT EXISTS link_seen (
    url TEXT, site TEXT, site_cat TEXT, page INTEGER,
    PRIMARY KEY (url, site_cat, page)
);
CREATE INDEX IF NOT EXISTS ix_seen_site ON link_seen(site, site_cat);
CREATE TABLE IF NOT EXISTS list_progress (
    site TEXT, site_cat TEXT, pages INTEGER, done INTEGER,
    PRIMARY KEY (site, site_cat)
);
CREATE TABLE IF NOT EXISTS articles (
    url TEXT PRIMARY KEY,
    site TEXT, site_cat TEXT,
    label TEXT,                -- sport/siyosat/iqtisod/texnologiya/madaniyat yoki NULL
    label_source TEXT,         -- meta/url/listing/ambiguous/unmapped/short/error
    sections TEXT,             -- saytning o'z bo'lim nomlari
    title TEXT, text TEXT, published TEXT,
    n_chars INTEGER, cyr_ratio REAL,
    http_status INTEGER, fetched_at REAL
);
CREATE INDEX IF NOT EXISTS ix_art_label ON articles(label);
"""


def db_connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


# ----------------------------------------------------------------- HTTP
class Fetcher:
    def __init__(self, workers: int, pause: float, per_host: int):
        self.sem = asyncio.Semaphore(workers)
        self.host_sem = defaultdict(lambda: asyncio.Semaphore(per_host))
        self.pause = pause
        self.workers = workers
        self.per_host = per_host
        self.session = None
        self.stats = Counter()

    async def __aenter__(self):
        timeout = aiohttp.ClientTimeout(total=40, connect=15)
        conn = aiohttp.TCPConnector(limit=self.workers, ttl_dns_cache=600)
        self.session = aiohttp.ClientSession(
            timeout=timeout, connector=conn,
            headers={"User-Agent": UA, "Accept-Language": "uz,ru;q=0.8,en;q=0.5"},
        )
        return self

    async def __aexit__(self, *a):
        await self.session.close()

    async def get(self, url: str, tries: int = 4):
        """(status, html) qaytaradi; 429/5xx/timeout bo'lsa kutib qayta urinadi."""
        host = urlparse(url).netloc
        for attempt in range(tries):
            async with self.host_sem[host], self.sem:
                try:
                    async with self.session.get(url, allow_redirects=True) as r:
                        status = r.status
                        html = await r.text(errors="ignore") if status == 200 else ""
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    status, html = -1, ""
                    log.debug("xato %s %s", url, e)
                await asyncio.sleep(self.pause)
            self.stats[status] += 1
            if status == 200 or status in (403, 404, 410):
                return status, html
            # 429 / 5xx / tarmoq xatosi -> eksponensial kutish
            await asyncio.sleep(min(30, 2 ** attempt) + random.random())
        return status, ""


# ----------------------------------------------------------------- 1) ro'yxatlar
def site_cat_targets(per_label: int, oversample: float):
    """Har bir (sayt, bo'lim) uchun nechta havola kerakligini hisoblaydi."""
    n_src = Counter(lab for s in SITES.values() for lab in s["categories"].values())
    out = {}
    for site, cfg in SITES.items():
        for cat, lab in cfg["categories"].items():
            out[(site, cat)] = math.ceil(per_label / n_src[lab] * oversample)
    return out


def find_links(site: str, html: str):
    cfg = SITES[site]
    found = set()
    for m in re.finditer(cfg["article_re"], html):
        u = urljoin(cfg["base"], m.group(0))
        found.add(u.split("#")[0])
    return found


def list_url(cfg, cat: str, page: int) -> str:
    if cfg["pagination"] == "offset":
        off = cfg["offset0"] + cfg["offset_step"] * (page - 1)
        return cfg["list_url"].format(cid=cfg["cat_ids"][cat], offset=off)
    return cfg["list_url"].format(cat=cat, page=page)


async def crawl_category(f: Fetcher, con, site: str, cat: str, target: int, pbar):
    cfg = SITES[site]
    row = con.execute("SELECT pages, done FROM list_progress WHERE site=? AND site_cat=?", (site, cat)).fetchone()
    n_have = con.execute("SELECT COUNT(DISTINCT url) FROM link_seen WHERE site=? AND site_cat=?", (site, cat)).fetchone()[0]
    if row and row[1] and (n_have >= target or row[0] >= MAX_PAGES or row[1] == 2):
        pbar.update(1)
        return
    seen = {r[0] for r in con.execute("SELECT url FROM link_seen WHERE site_cat=? AND site=?", (cat, site))}
    page = row[0] if row else 0

    def save(urls, pg):
        con.executemany("INSERT OR IGNORE INTO link_seen VALUES (?,?,?,?)", [(u, site, cat, pg) for u in urls])

    if cfg["pagination"] == "cursor":
        url = cfg["list_url"].format(cat=cat)
        resume_from, page = page, 0
        while page < MAX_PAGES and len(seen) < target:
            status, html = await f.get(url)
            if status != 200:
                break
            page += 1
            links = find_links(site, html)
            save(links, page)
            new = links - seen
            seen |= links
            m = re.search(r'href="(/news/category/%s\?next=[^"]+)"' % re.escape(cat), html)
            if not m or (not new and page > resume_from):
                break
            url = urljoin(cfg["base"], m.group(1).replace("&amp;", "&"))
            con.execute("INSERT OR REPLACE INTO list_progress VALUES (?,?,?,0)", (site, cat, page))
            con.commit()
    elif cfg["pagination"] == "load":
        status, html = await f.get(cfg["list_url"].format(cat=cat, load=target))
        if status == 200:
            links = find_links(site, html)
            save(links, 1)
            seen |= links
            page = 1
    else:
        batch = max(2, f.workers // 2)
        empty_batches = 0
        while page < MAX_PAGES and len(seen) < target:
            pages = list(range(page + 1, page + 1 + batch))
            res = await asyncio.gather(*(f.get(list_url(cfg, cat, p)) for p in pages))
            new_total = 0
            ok = 0
            for p, (status, html) in zip(pages, res):
                if status != 200:
                    continue
                ok += 1
                links = find_links(site, html)
                save(links, p)
                new_total += len(links - seen)
                seen |= links
            page = pages[-1]
            con.execute("INSERT OR REPLACE INTO list_progress VALUES (?,?,?,0)", (site, cat, page))
            con.commit()
            if ok == 0 or new_total == 0:
                empty_batches += 1
                if empty_batches >= 2 or ok == 0:
                    break
            else:
                empty_batches = 0

    # done=2: bo'lim oxiriga yetdi (yangi havola chiqmadi), qayta urinish shart emas
    done = 2 if len(seen) < target else 1
    con.execute("INSERT OR REPLACE INTO list_progress VALUES (?,?,?,?)", (site, cat, page, done))
    con.commit()
    log.info("ro'yxat %s/%s: %d sahifa, %d havola", site, cat, page, len(seen))
    pbar.set_postfix_str(f"{site}/{cat}: {len(seen)}")
    pbar.update(1)


async def stage_list(f: Fetcher, con, per_label: int, sites):
    targets = site_cat_targets(per_label, oversample=2.0)
    jobs = [(s, c, t) for (s, c), t in targets.items() if s in sites]
    with tqdm(total=len(jobs), desc="1/2 bo'lim sahifalari", unit="bo'lim") as pbar:
        await asyncio.gather(*(crawl_category(f, con, s, c, t, pbar) for s, c, t in jobs))


# ----------------------------------------------------------------- 2) maqolalar
def select_candidates(con, per_label: int, sites):
    """Yon panel havolalarini chiqarib, har bir bo'limdan kerakli sonda havola tanlaydi."""
    targets = site_cat_targets(per_label, oversample=1.3)
    page_cnt = Counter()
    cats_of = defaultdict(set)
    for url, site, cat, page in con.execute("SELECT url, site, site_cat, page FROM link_seen"):
        page_cnt[url] += 1
        cats_of[url].add(cat)
    done = {r[0] for r in con.execute("SELECT url FROM articles")}
    picked = {}
    for (site, cat), t in targets.items():
        if site not in sites:
            continue
        rows = con.execute(
            "SELECT url, MIN(page) p FROM link_seen WHERE site=? AND site_cat=? GROUP BY url ORDER BY p",
            (site, cat),
        ).fetchall()
        n = 0
        for url, _ in rows:
            if page_cnt[url] >= SIDEBAR_PAGES:
                continue
            if SITES[site]["label_from"] == "listing" and len(cats_of[url]) > 1:
                continue
            n += 1
            if url not in done and url not in picked:
                picked[url] = (site, cat)
            if n >= t:
                break
    return picked


def decide_label(site: str, cat: str, url: str, sections):
    cfg = SITES[site]
    src = cfg["label_from"]
    if src == "url":
        m = re.search(cfg["url_cat_re"], url)
        lab = cfg["categories"].get(m.group(1)) if m else None
        return (lab, "url") if lab else (None, "unmapped")
    if src == "listing":
        return cfg["categories"][cat], "listing"
    sections = [s for s in sections if normalize_section(s) not in NEUTRAL_SECTIONS]
    labs = {map_section(s) for s in sections} - {None}
    if len(labs) > 1:
        labs -= set(cfg.get("weak_labels", []))   # aniq.uz: "Siyosat" boshqa tegga yo'l beradi
    listing_lab = cfg["categories"][cat]
    weak = BROAD_LABELS | set(cfg.get("weak_labels", []))
    topical = labs - weak
    if len(topical) == 1:
        return topical.pop(), "meta"
    if len(topical) > 1:
        return (listing_lab, "meta") if listing_lab in topical else (None, "ambiguous")
    # aniq mavzu yo'q: faqat keng teglar (Dunyo, Jamiyat...) bor
    if labs and listing_lab not in weak:
        return listing_lab, "listing_topic"
    if len(labs) == 1:
        return labs.pop(), "meta"
    if listing_lab in labs:
        return listing_lab, "meta"
    if not sections:
        # sahifada bo'lim belgisi umuman yo'q -> ro'yxat sahifasi bo'limi (yon panel allaqachon chiqarilgan)
        return listing_lab, "listing_fallback"
    return None, ("ambiguous" if len(labs) > 1 else "unmapped")


async def fetch_article(f: Fetcher, url: str, site: str, cat: str):
    status, html = await f.get(url)
    if status != 200 or not html:
        return (url, site, cat, None, "error", "", "", "", "", 0, 0.0, status, time.time())
    try:
        loop = asyncio.get_running_loop()
        d = await loop.run_in_executor(POOL, extract, html, SITES[site].get("body_selector"))
    except Exception as e:  # noqa: BLE001 - bitta buzuq sahifa butun yig'ishni to'xtatmasin
        log.warning("extract xato %s: %s", url, e)
        return (url, site, cat, None, "error", "", "", "", "", 0, 0.0, status, time.time())
    label, src = decide_label(site, cat, url, d["sections"])
    text = d["text"]
    if len(text) < MIN_CHARS:
        label, src = None, "short"
    return (url, site, cat, label, src, " | ".join(d["sections"]), d["title"], text,
            d["published"], len(text), round(cyrillic_ratio(text), 3), status, time.time())


async def stage_articles(f: Fetcher, con, per_label: int, sites):
    picked = select_candidates(con, per_label, sites)
    log.info("yuklanadigan maqolalar: %d", len(picked))
    if not picked:
        print("Yangi maqola yo'q (hammasi bazada).")
        return
    # Har bir sayt o'z navbati va o'z ishchilariga ega: bitta saytga bir vaqtda ko'pi bilan
    # per_host ta so'rov ketadi, bir sayt sekinlashsa boshqalari kutib qolmaydi.
    by_site = defaultdict(list)
    for url, (site, cat) in picked.items():
        by_site[site].append((url, site, cat))
    total = len(picked)
    buf = []
    labels = Counter()
    pbar = tqdm(total=total, desc="2/2 maqolalar", unit="maq")

    async def site_worker(queue):
        while queue:
            url, site, cat = queue.pop()
            row = await fetch_article(f, url, site, cat)
            buf.append(row)
            labels[row[3] or row[4]] += 1
            pbar.update(1)
            if len(buf) >= 200:
                flush()

    def flush():
        con.executemany(
            "INSERT OR REPLACE INTO articles (url, site, site_cat, label, label_source, sections, title, text, "
            "published, n_chars, cyr_ratio, http_status, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", buf)
        con.commit()
        buf.clear()
        pbar.set_postfix_str(" ".join(f"{k}:{v}" for k, v in labels.most_common()))

    log.info("saytlar bo'yicha: %s", {s: len(v) for s, v in by_site.items()})
    tasks = []
    for site, items in by_site.items():
        random.shuffle(items)
        tasks += [site_worker(items) for _ in range(f.per_host)]
    await asyncio.gather(*tasks)
    flush()
    pbar.close()


def relabel(con):
    """Bazadagi maqolalarni saqlangan bo'lim nomlari bo'yicha joriy qoidalar bilan qayta belgilash."""
    rows = con.execute("SELECT url, site, site_cat, sections, n_chars FROM articles WHERE label_source != 'error'").fetchall()
    upd = []
    for url, site, cat, secs, n in rows:
        lab, src = decide_label(site, cat, url, [x for x in (secs or "").split(" | ") if x])
        if (n or 0) < MIN_CHARS:
            lab, src = None, "short"
        upd.append((lab, src, url))
    con.executemany("UPDATE articles SET label=?, label_source=? WHERE url=?", upd)
    con.commit()
    print(f"Qayta belgilandi: {len(upd)} ta")


# ----------------------------------------------------------------- hisobot
def report(con):
    print("\n=== Bazadagi belgilangan maqolalar (sayt x toifa) ===")
    rows = con.execute("SELECT site, label, COUNT(*) FROM articles WHERE label IS NOT NULL GROUP BY site, label").fetchall()
    sites = sorted({r[0] for r in rows})
    tab = {(s, l): n for s, l, n in rows}
    print(f"{'sayt':<13}" + "".join(f"{l:>13}" for l in LABELS) + f"{'jami':>9}")
    for s in sites:
        print(f"{s:<13}" + "".join(f"{tab.get((s, l), 0):>13}" for l in LABELS) + f"{sum(tab.get((s, l), 0) for l in LABELS):>9}")
    tot = [sum(tab.get((s, l), 0) for s in sites) for l in LABELS]
    print(f"{'JAMI':<13}" + "".join(f"{n:>13}" for n in tot) + f"{sum(tot):>9}")
    print("\nTashlanganlar:", dict(con.execute(
        "SELECT label_source, COUNT(*) FROM articles WHERE label IS NULL GROUP BY label_source").fetchall()))
    print("Baza:", DB_PATH)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["list", "articles", "all", "report", "relabel"], default="all")
    ap.add_argument("--workers", type=int, default=8, help="parallel kanallar soni")
    ap.add_argument("--pause", type=float, default=0.001, help="har so'rovdan keyingi pauza, soniya")
    ap.add_argument("--per-host", type=int, default=3, help="bitta saytga bir vaqtda maksimal so'rov")
    ap.add_argument("--per-label", type=int, default=4000, help="har bir toifa uchun maqsad soni")
    ap.add_argument("--parse-procs", type=int, default=4, help="HTML tahlili uchun jarayonlar")
    ap.add_argument("--sites", default="all", help="vergul bilan: kun.uz,daryo.uz,...")
    a = ap.parse_args()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOG_PATH, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    sites = set(SITES) if a.sites == "all" else set(a.sites.split(","))
    con = db_connect()
    if a.stage == "report":
        report(con)
        return
    if a.stage == "relabel":
        relabel(con)
        report(con)
        return
    global POOL
    POOL = ProcessPoolExecutor(a.parse_procs)
    t0 = time.time()
    async with Fetcher(a.workers, a.pause, a.per_host) as f:
        if a.stage in ("list", "all"):
            await stage_list(f, con, a.per_label, sites)
        if a.stage in ("articles", "all"):
            await stage_articles(f, con, a.per_label, sites)
        log.info("HTTP holatlari: %s", dict(f.stats))
        print("HTTP holatlari:", dict(f.stats))
    print(f"Vaqt: {(time.time() - t0) / 60:.1f} daqiqa")
    report(con)


if __name__ == "__main__":
    asyncio.run(main())
