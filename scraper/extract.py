"""Maqola sahifasidan sarlavha, matn, sana va bo'lim nomini ajratish."""
import json
import re

from bs4 import BeautifulSoup

from sites import SECTION_MAP
from translit import to_latin

_WS = re.compile(r"\s+")
_SIDEBAR_LINE = re.compile(r"\[\d+\]\s*$")
# Next.js (kun.uz) sahifalaridagi escape qilingan JSON ichidan
_ESC_BODY = re.compile(r'articleBody\\?"\s*:\s*\\?"(.*?)(?<!\\)\\?"\s*,\s*\\?"', re.S)


def _clean(s: str) -> str:
    return _WS.sub(" ", s or "").strip()


def normalize_section(name: str) -> str:
    s = to_latin(_clean(name)).lower().strip(" ?!.")
    return s


def map_section(name: str):
    return SECTION_MAP.get(normalize_section(name))


def _walk_jsonld(obj, acc):
    if isinstance(obj, dict):
        t = obj.get("@type")
        types = t if isinstance(t, list) else [t]
        if any(x in ("NewsArticle", "Article", "BlogPosting", "ReportageNewsArticle") for x in types):
            acc.append(obj)
        for v in obj.values():
            _walk_jsonld(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _walk_jsonld(v, acc)


def _densest_paragraphs(soup) -> str:
    """Eng ko'p <p> matni jamlangan konteyner (oddiy readability)."""
    scores = {}
    for p in soup.find_all("p"):
        t = _clean(p.get_text(" "))
        if len(t) < 40:
            continue
        parent = p.parent
        scores.setdefault(id(parent), [parent, 0])
        scores[id(parent)][1] += len(t)
    if not scores:
        return ""
    best = max(scores.values(), key=lambda x: x[1])[0]
    return "\n".join(
        t for t in (_clean(p.get_text(" ")) for p in best.find_all("p")) if len(t) >= 20
    )


def extract(html: str, body_selector: str | None = None) -> dict:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        if tag.get("type") != "application/ld+json":
            tag.decompose()

    # --- JSON-LD
    arts = []
    for sc in soup.find_all("script", type="application/ld+json"):
        try:
            _walk_jsonld(json.loads(sc.string or ""), arts)
        except (ValueError, TypeError):
            pass
    art = arts[0] if arts else {}

    def meta(prop):
        m = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        return _clean(m.get("content")) if m and m.get("content") else ""

    title = _clean(art.get("headline", "")) or meta("og:title") or (
        _clean(soup.h1.get_text(" ")) if soup.h1 else ""
    )
    published = art.get("datePublished") or meta("article:published_time")

    # --- bo'lim nomlari (bir nechta bo'lishi mumkin)
    sections = [_clean(m.get("content")) for m in soup.find_all("meta", attrs={"property": "article:section"}) if m.get("content")]
    sec = art.get("articleSection")
    if isinstance(sec, list):
        sections += [_clean(x) for x in sec]
    elif sec:
        sections.append(_clean(sec))
    bc = soup.find(attrs={"itemtype": re.compile("BreadcrumbList")})
    if bc:
        sections += [_clean(n.get_text(" ")) for n in bc.find_all(attrs={"itemprop": "name"})]
    if not sections:
        m = re.search(r'articleSection\\?"\s*:\s*\\?"([^"\\]+)', html)
        if m:
            sections.append(m.group(1))

    # --- matn
    body = ""
    if body_selector:
        node = soup.select_one(body_selector)
        if node:
            ps = [_clean(p.get_text(" ")) for p in node.find_all("p")]
            body = "\n".join(p for p in ps if p) or _clean(node.get_text(" "))
    selector_ok = len(body) >= 80   # sayt uchun aniq blok topildi -> umumiy usullarga o'tilmaydi
    if not selector_ok and len(body) < 200:
        body = _clean(art.get("articleBody", "")) or body
    if not selector_ok and len(body) < 200:
        node = soup.find(attrs={"itemprop": "articleBody"})
        if node:
            ps = [_clean(p.get_text(" ")) for p in node.find_all("p")]
            body = "\n".join(p for p in ps if p) or _clean(node.get_text(" "))
    if not selector_ok and len(body) < 200:
        d = _densest_paragraphs(soup)
        if len(d) > len(body):
            body = d
    if not selector_ok and len(body) < 200:
        m = _ESC_BODY.search(html)
        if m:
            try:
                body = _clean(json.loads('"' + m.group(1).replace('\\"', '"').replace('"', '\\"') + '"'))
            except ValueError:
                pass

    # yon paneldagi "Sarlavha [izohlar soni]" qatorlari maqola matni emas
    body = "\n".join(l for l in body.split("\n") if not _SIDEBAR_LINE.search(l)).strip()
    return {
        "title": title,
        "text": body,
        "published": published if isinstance(published, str) else "",
        "sections": list(dict.fromkeys(s for s in sections if s)),
    }
