"""Select passages supporting a specific time, role or valuation on a public page."""
import re
import unicodedata
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit

from services.crawler import detect_market_query


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


def reference_url(info):
    if not info or not info.variants:
        return ""
    if info.relation == "officeholder":
        title = info.variants[0].title().replace(" Of ", " of ")
    elif info.relation == "obituaries":
        title = info.variants[-1]
    elif info.relation == "capitalization":
        market = detect_market_query(info.variants[0])
        if market and market["kind"] == "stock" and re.fullmatch(r"[A-Z]{1,5}", market["symbol"]):
            return f"https://stockanalysis.com/stocks/{market['symbol'].lower()}/market-cap/"
        return ""
    else:
        return ""
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="_")


_CELEBRITY = re.compile(
    r"\b(?:actor|actress|singer|songwriter|musician|rapper|guitarist|drummer|vocalist|composer|"
    r"comedian|filmmaker|film director|television (?:presenter|host)|tv (?:star|host)|"
    r"entertainer|celebrity|supermodel|athlete|footballer|basketball player|cricketer|"
    r"tennis player|wrestler|olympi(?:an|c champion)|novelist|author)\b", re.I,
)
_UNCONFIRMED = re.compile(
    r"\b(?:hoax|rumou?rs?|falsely|mistakenly|unconfirmed|denied|did not die|"
    r"announced|body found|disclosed|reported(?:ly)?|feared dead|false reports?|"
    r"(?:false|fake) news|not true|claims? (?:that|of))\b", re.I,
)


def _obituaries(info, page):
    period = info.variants[-1].removeprefix("Deaths in ")
    month, year = period.split()
    role = info.entities[0]
    profession = _CELEBRITY if role == "celebrity" else re.compile(
        r"\b(?:actor|actress)\b" if role == "actor" else rf"\b{re.escape(role)}\b", re.I,
    )
    today = datetime.now().astimezone().date()
    month_start = datetime.strptime(period, "%B %Y").date()

    def valid_day(day):
        try:
            return month_start.replace(day=int(day)) <= today
        except ValueError:
            return False

    entries = []
    general = role == "notable people"
    if (urlsplit(page.url).hostname == "en.wikipedia.org"
            and (info.variants[-1].casefold() in page.text[:600].casefold()
                 or info.variants[-1].casefold() == page.title.casefold())):
        for section in page.sections:
            day = re.sub(r"\s*\[edit\]$", "", section.heading, flags=re.I).strip()
            if not re.fullmatch(r"\d{1,2}", day) or not valid_day(day):
                continue
            for line in section.text.splitlines():
                entry = re.sub(r"\[\d+\]", "", line.removeprefix("- ")).strip()
                if (line.startswith("- ") and "," in entry and (general or profession.search(entry.split("(", 1)[0]))
                        and not _UNCONFIRMED.search(entry)):
                    entries.append(f"{day} {period}: {entry[:210]}")
        if entries:
            return "\n".join(dict.fromkeys(entries[:14]))

    # Tie each date to the death itself. A publication or funeral date is insufficient.
    month_pattern = rf"(?:{month}|{month[:3]}\.?)"
    date = re.compile(
        rf"\b(?:died|passed away|dies)(?:\s+on)?\s+(?:{month_pattern}\s+(\d{{1,2}})|"
        rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+{month_pattern})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", re.I,
    )
    body = "\n".join(section.text for section in page.sections) if page.sections else page.text
    for sentence in re.split(r"(?<=[!?])\s+|(?<=\.)\s+(?!\d)|\n", body):
        if len(sentence) > 650 or _UNCONFIRMED.search(sentence):
            continue
        match = date.search(sentence)
        if not match or not valid_day(match[1] or match[2]):
            continue
        subject = sentence[:match.start()]
        # A role alone is not a person. Don't attach a relative's death to the celebrity.
        if ((not general and not profession.search(subject)) or re.search(r"['’]s (?:father|mother|child|wife|husband|son|daughter)\b", subject, re.I)
                or not any(word.istitle() and word.lower() not in {"a", "an", "the", "famous", "another"}
                           for word in re.findall(r"\b[^\W\d_]+\b", profession.sub("", subject)))):
            continue
        if general and len(re.findall(r"\b[A-Z][^\W\d_]+", subject)) < 2:
            continue
        if match[3] != year:
            if match[3] or not page.published_at or page.published_at.strftime("%B %Y") != period:
                continue
            sentence = f"{period}: {sentence}"
        entries.append(sentence.strip())
    return "\n".join(dict.fromkeys(entries[:10]))


def valuation_lead(text):
    """A roundup may mention the player only inside the article."""
    return bool(re.search(r"\b(?:market[ -]value|transfer value|player valuation|valore? de mercado|"
                          r"valor(?:es)? de (?:los )?jugadores|marktwert)\b", fold(text)))


def _valuation(info, page):
    surname = fold(info.player.split()[-1])
    name = rf"(?<!\w){re.escape(surname)}(?!\w)"
    money = r"(?:[€$£]\s*\d|\d[\d.,]*\s*(?:million|millones|euros|€|m\b))"
    metric = (r"\b(?:market[ -]value|transfer value|valued at|valuation|worth|"
              r"valor de mercado|tasado en|marktwert|estimated transfer value)\b")
    if page.published_at and not 0 <= (datetime.now(timezone.utc).date() - page.published_at.date()).days <= 180:
        return ""
    market = valuation_lead(page.title + " " + page.text[:1000])
    contract = r"\b(?:release clause|transfer fee|clausula|traspaso|asking price)\b"
    for section in [page.text, *(s.text for s in page.sections), page.title]:
        for sentence in re.split(r"(?<=[.!?])\s+|\n", section):
            text = fold(sentence)
            if (len(text) > 550 or not re.search(money, text) or not re.search(name, text)
                    or re.search(r"\b(?:combined|total|together|joint|collectively|conjunto|suman|pasan de|"
                                 r"net worth|patrimonio|salary|wages|salario)\b", text)):
                continue
            if re.search(contract, text):
                if re.search(contract, info.variants[0], re.I):
                    return sentence
                continue
            if re.search(metric, text) or (market and re.search(
                    r"\b(?:value|bracket|rose to|risen to|valued|millones de euros)\b", text)):
                return sentence
    for table in page.tables:
        lines = table.splitlines()
        if not lines or not valuation_lead(lines[0]):
            continue
        for row in lines[1:]:
            if len(row) <= 400 and re.search(name, fold(row)) and re.search(money, fold(row)):
                return lines[0][:180] + "\n" + row
    return ""


_MARKET_VALUE = re.compile(
    r"\bmarket\s+cap(?:itali[sz]ation)?\b(?:\s*\([^()]{1,24}\))?(?: or net worth)?"
    r"[\s:|=,–-]*(?:(?:is|of|at|stands at|reached|was|has reached|approximately|about|around)\s+){0,3}"
    r"(?:US\$|USD|[$£€₹¥])?\s*\d[\d.,]*\s*(?:trillion|billion|million|crore|tn|bn|[tbm]|USD|EUR|GBP|INR)\b", re.I,
)


def _capitalization(info, page):
    """Keep a company's value tied to its name and metric, even on quote pages."""
    today = datetime.now(timezone.utc).date()
    if page.published_at and not 0 <= (today - page.published_at.date()).days <= 14:
        return ""
    name = re.compile(rf"(?<!\w){re.escape(info.entities[0])}(?!\w)", re.I)
    named = name.search(page.title)
    for paragraph in (page.text, *page.tables, page.title):
        for value in _MARKET_VALUE.finditer(paragraph):
            before = re.split(r"[.!?]\s+|\n", paragraph[:value.start()][-140:])[-1]
            if (not name.search(before) and not (named and len(before.strip(" |")) < 3)):
                continue
            snippet = (before + value[0]).strip()
            if re.search(r"\b(?:forecast|target|projected|could|expected|net worth|combined|would|by 20\d\d)\b", before, re.I):
                continue
            date = re.match(r" as of ([A-Za-z]+ \d{1,2}, \d{4})", paragraph[value.end():])
            if date:
                try:
                    if not 0 <= (today - datetime.strptime(date[1], "%B %d, %Y").date()).days <= 14:
                        continue
                    snippet += date[0]
                except ValueError:
                    continue
            if any(int(year) < today.year - int(today.month == 1) for year in re.findall(r"\b(20\d{2})\b", before)):
                continue
            return snippet
    return ""


def supporting_passage(info, page):
    if info.relation == "capitalization":
        return _capitalization(info, page)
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
