"""Select passages supporting a specific time, role or valuation on a public page."""
import re
import unicodedata
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


def reference_url(info):
    if not info or not info.variants:
        return ""
    if info.relation == "officeholder":
        title = info.variants[0].title().replace(" Of ", " of ")
    elif info.relation == "obituaries":
        title = info.variants[-1]
    else:
        return ""
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="_")


def _obituaries(info, page):
    period = info.variants[-1].removeprefix("Deaths in ")
    month, year = period.split()
    role = info.entities[0]
    profession = r"\b(?:actor|actress)\b" if role == "actor" else rf"\b{re.escape(role)}\b"
    if (urlsplit(page.url).hostname == "en.wikipedia.org"
            and (info.variants[-1].casefold() in page.text[:600].casefold()
                 or info.variants[-1].casefold() == page.title.casefold())):
        entries = []
        for section in page.sections:
            day = section.heading.strip()
            if not re.fullmatch(r"(?:[1-9]|[12]\d|3[01])", day):
                continue
            for line in section.text.splitlines():
                if (line.startswith("- ") and re.search(profession, line.split("(", 1)[0], re.I)
                        and not re.search(r"(?:announced|body found|disclosed|reported)\b", line, re.I)):
                    entry = re.sub(r"\[\d+\]", "", line[2:]).strip()
                    entries.append(f"{day} {period}: {entry[:210]}")
        if entries:
            return "\n".join(entries[:14])
    date = rf"\b(?:{month}\s+\d{{1,2}},?\s+{year}|\d{{1,2}}\s+{month}\s+{year}|{month} {year})\b"
    for sentence in re.split(r"(?<=[.!?])\s+|\n", page.text):
        if (re.search(profession, sentence, re.I) and re.search(date, sentence, re.I)
                and re.search(r"\b(?:died|passed away|dies)\b", sentence, re.I) and len(sentence) <= 650):
            return sentence
    return ""


def _valuation(info, page):
    surname = fold(info.player.split()[-1])
    name = rf"(?<!\w){re.escape(surname)}(?!\w)"
    money = r"(?:[€$£]\s*\d|\d[\d.,]*\s*(?:million|millones|euros|€|m\b))"
    metric = (r"\b(?:transfer fee|release clause|market value|valued at|valuation|worth|"
              r"transfermarkt|valor de mercado|tasado en|clausula|traspaso)\b")
    if page.published_at and (datetime.now(timezone.utc).date() - page.published_at.date()).days > 180:
        return ""
    for section in [page.title, *(s.text for s in page.sections), page.text]:
        for sentence in re.split(r"(?<=[.!?])\s+|\n", section):
            text = fold(sentence)
            if (len(text) > 550 or not re.search(money, text) or not re.search(name, text)
                    or not re.search(metric, text)
                    or re.search(r"\b(?:combined|total|together|joint|collectively|conjunto|suman|pasan de)\b", text)):
                continue
            return sentence
    return ""


def supporting_passage(info, page):
    if info.relation == "obituaries":
        return _obituaries(info, page)
    if info.relation == "valuation":
        return _valuation(info, page)
    if info.relation == "officeholder":
        office = info.variants[0].casefold()
        for sentence in re.split(r"(?<=[.!?])\s+|\n", page.text):
            if len(sentence) > 800 or re.search(r"\b(?:former|previous|first ever|ex-|candidate)\b", sentence, re.I):
                continue
            if re.search(rf"\b(?:current|incumbent|serving as|serves as|is (?:the )?)\s*{re.escape(office)}\b"
                         rf"|\b{re.escape(office)}\s+is\s+(?-i:[A-Z][\w’'-]+ [A-Z])", sentence, re.I):
                return sentence
    return ""
