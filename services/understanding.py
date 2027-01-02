"""Understand already screened public queries. No message metadata or page text enters rewrites."""
import re
from calendar import month_name
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from difflib import get_close_matches
from urllib.parse import urlsplit

from services.crawler import detect_market_query, detect_sports_league, detect_sports_team, wants_fixture


_COUNTRY_SLDS = frozenset({
    "co", "ac", "com", "net", "org", "gov", "edu",
    "nic", "res", "mil", "gouv", "gob", "govt", "go", "or", "ne",
    "sch", "nhs", "asn", "mod", "lg", "ad", "gv", "me",
})


def publisher(url):
    """Collapse sibling hosts, including common second level country domains."""
    try:
        parsed = urlsplit(url)
        _ = parsed.port
        host = (parsed.hostname or "").rstrip(".").lower()
    except ValueError:
        return ""
    if not host:
        return ""
    parts = host.split(".")
    if len(parts) == 4 and all(part.isdigit() for part in parts):
        return host
    if len(parts) > 2 and len(parts[-1]) == 2 and parts[-2] in _COUNTRY_SLDS:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


@dataclass(frozen=True)
class WebPlan:
    subject: str
    aspect: str
    query: str
    alternate: str
    conceptual: bool = False
    properties: tuple[str, ...] = ()
    news_today: bool = False


@dataclass(frozen=True)
class QueryProfile:
    task: str
    domain: str
    topic: str
    entities: tuple[str, ...]
    current: bool
    location: str
    answer: str
    metric: str = ""
    season: int | None = None
    player: str = ""
    variants: tuple[str, ...] = ()
    relation: str = ""
    questions: tuple[str, ...] = ()
    plan: WebPlan | None = None


_LEADERS = re.compile(
    r"\b(?:top\s*(?:goal\s*)?scorers?|goalscorers?|golden boot|leading\s+(?:goal\s*)?scorer|"
    r"most\s+(?:league\s+)?(?:goals?|assists?)|(?:scored|scores?)\s+(?:the\s+)?most|"
    r"scoring leaders?|top (?:goal )?assists?|assist leaders?)\b", re.I,
)
_LAST = re.compile(r"^(?:and |so )?(?:what(?:'s| is|s) )?(?:the )?(?:latest|any updates?|what happened next)(?: on (?:it|that))?\W*$", re.I)
_COMPARE = re.compile(r"^(?:compare|contrast)\s+(?:their|them|these|both)(?:\s+(.*?))?\W*$", re.I)
_PAIR = re.compile(r"\s+(?:vs\.?|versus|and|or|against|with)\s+", re.I)
_CORRECTIONS = ("laliga", "barcelona", "premier", "standings", "scorers", "fixtures", "champions", "bundesliga")
_LEAGUES = {"esp.1": "La Liga", "eng.1": "Premier League", "ita.1": "Serie A",
            "ger.1": "Bundesliga", "fra.1": "Ligue 1", "usa.1": "MLS"}
# Recognize the type of source a question needs. Unknown subjects use open web discovery.
_SOURCE_TYPES = (
    ("academic", r"peer.reviewed|meta.analysis|research papers?|scientific|clinical trials?|studies|arxiv|pubmed|preprints?|doi|scholarly|dissertations?|thesis|whitepapers?"),
    ("health", r"symptoms?|treatments?|medications?|vaccines?|dosage|side effects?|diagnosis|fda|who guidance|disease|syndrome|medical guidelines?|surgery|antibiotics?|vitamins?"),
    ("legal", r"lawsuits?|court rulings?|supreme court|statutes?|regulations?|gdpr|compliance|sec filings?|legislation|bill passed|legal act|act of (?:parliament|congress)"),
    ("technical", r"documentation|api|sdk|frameworks?|programming|release notes|changelog|cve-\d{4}-\d+|cve|software|library|package|compiler|database|docker|kubernetes|linux|git|sql|regex|traceback|exception|error|\b(?!(?:magnitude|gdp|cpi|inflation|rate|price|cost|tax|interest|yield|margin|growth|drop|gain|rise|fall|percent|ratio|score|rating|grade|gpa|ph|bmi|dose|dosage|mg|ml|kg|km|mph|ghz|mhz|gb|tb|mb|earthquake|quake|deficit|surplus|unemployment|salary|wage|rent|fee|fine|penalty|weight|height|length|width|depth|radius|diameter|temperature|temp|voltage|current|frequency|latency|bandwidth|population|dividend|eps|roi|apr|apy|average|avg|mean|median|chapter|part|section|episode|season|act|scene|verse|figure|table|page|step|level|tier|rank|top|inch|inches|mm|cm|ft|sec|min|hour|day|year)\b)\w+ v?\d+\.\d+(?:\.\d+)?(?![\d.]*%)"),
    ("product", r"specs?|specifications?|buy|retail|cheapest|in stock|prices? (?:of|for) .*\d\w*|[A-Za-z]*\d+[A-Za-z0-9-]*\s+prices?|buying guide|worth buying|under [$£€₹]\d+"),
    ("entertainment", r"box office|trailer|episodes?|cast|anime|manga|ova|light novel|film|movie|tv show|(?<!taylor )(?<!fourier )(?<!power )(?<!laurent )(?<!maclaurin )(?<!harmonic )(?<!geometric )(?<!arithmetic )(?<!infinite )(?<!convergent )(?<!divergent )(?<!time )(?<!alternating )(?<!binomial )(?<!spectral )(?<!balmer )(?<!lyman )series(?! (?:circuit|resistor|capacitor|inductor|expansion|convergence|divergence|representation|solution))|(?<!hurricane )(?<!monsoon )(?<!flu )(?<!allergy )(?<!tax )(?<!holiday )(?<!festive )(?<!hunting )(?<!fishing )(?<!mating )(?<!breeding )(?<!cherry blossom )(?<!blossom )(?<!dry )(?<!wet )(?<!rainy )(?<!winter )(?<!summer )(?<!spring )(?<!fall )(?<!autumn )(?<!this )(?<!next )(?<!last )season|gameplay|video game|steam|ps5|xbox|nintendo|album|soundtrack|concert|tour dates?"),
    ("cooking", r"recipe|recipes|baking|sourdough|ingredients?|cooking|bake|roast|simmer|ferment"),
    ("diy", r"diy|how to fix|repair|woodworking|soldering|plumbing|wiring|troubleshoot|install"),
    ("business", r"earnings|industry|acquisition|merger|quarterly report|revenue|annual reports?|ipo|inflation|gdp|interest rate|fed|rbi|ecb|layoffs|funding|valuation|dividend|bond yield|central bank|recession|tariffs?"),
    ("community", r"reviews?|reddit|forums?|community|public opinion|user experiences?"),
    ("local", r"near|nearby|directions|flights?|hotels?|travel|itinerary|tourism|restaurants?|opening hours|visa|attractions?|things to do"),
    ("historical", r"history|historical|biography|archives?|timeline|dynasty|empire|ancient"),
    ("government", r"legislation|government|election|parliament|treaty|diplomacy|policy"),
    ("education", r"university|curriculum|syllabus|admissions|scholarships?|course material"),
)
_CURRENT = re.compile(r"\b(?:current(?:ly)?|now|latest|recent\w*|new|today|this (?:week|year|season)|live|upcoming|right now|price)\b", re.I)
_FEE = re.compile(r"\b(?:transfer (?:price|fee|value)|release clause|market (?:value|price)|transfermarkt valuation)\b", re.I)
_OFFICE = re.compile(r"\b(prime minister|president|governor|chancellor|mayor) of (?:the )?([\w '’.-]{2,55}?)(?:\s+(?:right now|today|currently|now))?[?!. ]*$", re.I)
_PERIOD = re.compile(r"\b(" + "|".join(month_name[1:]) + r")\s+((?:19|20)\d\d)\b", re.I)
_DEATHS = re.compile(
    r"\b(celeb(?:s|rit(?:y|ies))?|famous (?:people|personalities)|public figures?|actors?|actress(?:es)?|"
    r"singers?|musicians?|artists?|directors?|athletes?|footballers?|writers?|comedians?|rappers?|models?)\b", re.I,
)
_DEATH_EVENT = re.compile(r"\b(?:died|dies|deaths?|passed away|obituar(?:y|ies))\b", re.I)
_RELATIVE_MONTH = re.compile(r"\b(this|current|last|previous) month\b", re.I)
_CORRECT_ROLE = re.compile(r"(?:no[,\s]+)?i (?:mean|meant)\s+(.+?)\s*[.!?]*$", re.I)
_CAP = r"(?:market cap(?:itali[sz]ation)?|net cap|mcap)"
_CAPITALIZATION = re.compile(
    rf"^(?:(?:what(?:['’]?s| is)|how much is|show me|tell me|check|look up|the|current|latest)\s+)*"
    rf"(?:{_CAP}\s+(?:of|for)\s+(.+?)|(.+?)(?:['’]s)?\s+(?:current |latest )?{_CAP})"
    r"(?: right now| today| now)?$", re.I,
)


def _month(text):
    """Interpret a month in a past event, keeping any explicit year."""
    match = re.search(r"\b(?:in (?:the )?(?:month of )?|during |of |last )([a-z]{3,11})\b"
                      r"(?:,?\s+((?:19|20)\d\d))?(?=[?!. ]*$)", text, re.I)
    if not match:
        return ""
    word = match[1].title()
    names = list(month_name)[1:]
    found = [name for name in names if word in (name, name[:3])]
    if not found and len(word) >= 5:
        found = get_close_matches(word, names, n=1, cutoff=0.83)
    if not found:
        return ""
    now = datetime.now().astimezone()
    number = names.index(found[0]) + 1
    year = match[2] or now.year - int(number > now.month or (number == now.month and match[0].lower().startswith("last ")))
    return f"{found[0]} {year}"


def obituary_query(text, prior=""):
    """Resolve the requested calendar month before provider selection and caching."""
    correction = _CORRECT_ROLE.fullmatch(text)
    if correction and _DEATHS.fullmatch(correction[1]) and _DEATH_EVENT.search(prior):
        text = _DEATHS.sub(correction[1], prior, count=1)
    if not _DEATH_EVENT.search(text):
        return ""
    role = _DEATHS.search(text)
    if not role and not re.fullmatch(
            r"(?:(?:list|show|tell me|find)(?: me)? )?(?:(?:who|which (?:notable |famous )?people) "
            r"(?:died|passed away)|(?:notable )?(?:deaths|obituaries)) "
            r"(?:(?:in|during|of) )?(?:the )?(?:month of )?(?:last )?[a-z]+(?: month|,? \d{4})?[?.! ]*", text, re.I):
        return ""
    if not (text.endswith("?") or _DEATHS.match(text)
            or re.search(r"\b(?:which|who|what|any|list|show|find|search|look up|check|names?)\b", text, re.I)):
        return ""
    relative = _RELATIVE_MONTH.search(text)
    if relative:
        month = datetime.now().astimezone().date().replace(day=1)
        if relative[1].lower() in {"last", "previous"}:
            month -= timedelta(days=1)
        text = _RELATIVE_MONTH.sub(f"{month_name[month.month]} {month.year}", text)
    if not _PERIOD.search(text):
        period = _month(text)
        if not period:
            return ""
        return f"{role[0] if role else 'notable people'} who died in {period}"
    if not role:
        return "notable people who died in " + _PERIOD.search(text)[0]
    return re.sub(r"\b(?:celebs?|famous (?:people|personalities)|public figures?)\b", "celebrity", text, flags=re.I)


def fact_focus(text):
    """Return the relation and its subject separately for fact-specific searches."""
    text = text.strip(" .?!")
    if cap := _CAPITALIZATION.fullmatch(text):
        subject = cap[1] or cap[2]
        if (re.fullmatch(r"[\w.'’& -]{1,70}", subject) and len(subject.split()) <= 6
                and not re.search(r"\b(?:its?|their|them|his|her|of|and|compare|vs|what|is|in|was|why|how)\b", subject, re.I)):
            return "capitalization", subject
    if text.lower().startswith("notable people who died in ") and _PERIOD.search(text):
        return "obituaries", "notable people"
    if (office := _OFFICE.search(text)) and not re.search(r"\b(?:former|was|first|previous|next|last|history|election)\b", text, re.I):
        return "officeholder", office[2].strip()
    if (role := _DEATHS.search(text)) and _PERIOD.search(text) and _DEATH_EVENT.search(text):
        if role[1].lower().startswith(("celeb", "public", "famous")):
            return "obituaries", "celebrity"
        return "obituaries", re.sub(r"(?<!s)s$|(?<=ss)es$", "", role[1].lower())
    if _FEE.search(text) and not detect_market_query(text) and not re.search(
            r"\b(?:stocks?|currency|shares?|crypto|bank|wire|money|bitcoin|cap|company|gold|dollars? per|"
            r"kg|per|oil|rice|gas|estate|housing|phones?|cars?|laptop|iphone|samsung|silver|wheat)\b", text, re.I):
        name = re.sub(r"^(?:(?:what['’]?s|what is|how much is|tell me|show me|the|current|latest|player|footballer|football|of|for|"
                      r"transfer (?:price|fee|value)|market (?:value|price)|release clause|transfermarkt valuation)\s+)+", "", text, flags=re.I)
        name = re.sub(r"(?:['’]s)?\s+(?:(?:current|latest) )?" + _FEE.pattern + "$", "", name, flags=re.I)
        if (re.fullmatch(r"[^\W\d_][\w’'.-]*(?: [^\W\d_][\w’'.-]*){0,4}", name)
                and not re.search(r"\b(?:it|him|her|he|them|his|their|what|is|of|for|value|price|transfer)\b", name, re.I)
                and (" " in name or re.search(r"\b(?:transfer|football|player|clause|transfermarkt)\b", text, re.I))):
            return "valuation", name
    return "", ""


def correct_terms(query):
    query = re.sub(r"\bprime min(?:ster|ist(er|re)r)\b", "prime minister", query, flags=re.I)
    if not re.search(r"\b(?:league|liga|football|soccer|goals?|standings?|match|scores?|scor\w+|fixtures?|laliga|epl)\b", query, re.I):
        return query
    def correct(m):
        word = m[0].lower()
        if word in _CORRECTIONS or word in {"scorer", "fixture", "standing"}:
            return m[0]
        match = get_close_matches(word, _CORRECTIONS, n=1, cutoff=0.85)
        return match[0] if match else m[0]
    return re.sub(r"\b[a-zA-Z]{6,13}\b", correct, query)


def entities(text):
    core = re.sub(r"^(?:(?:what(?:'s| is| are)|how do|tell me about|compare|(?:the )?differences? between|(?:the )?spec(?:s|ifications) of|"
                  r"research|contrast|between|explain)\s+)+", "", text.strip(), flags=re.I)
    core = re.sub(r"\s+(?:performance|specs?|specifications?|differences?|comparison|compare|benchmarks?|latest developments)\W*$", "", core, flags=re.I)
    sides = _PAIR.split(core.strip(" .?!"))
    if len(sides) == 2 and all(0 < len(side.split()) <= 6 for side in sides):
        return tuple(sides)
    return ()


def contextual_query(text, prior):
    """Resolve references using a single bounded, user-authored public subject."""
    text = correct_terms(text)
    prior = correct_terms(prior or "")
    if (prior and not detect_sports_league(text) and (competition := detect_sports_league(prior))
            and competition[1] == "soccer" and re.fullmatch(
                r"(?:and )?how many (?:goals|assists) (?:has|did) [\w .’'-]{2,55} (?:score[de]?|make|have|get|record)(?: this season)?\W*",
                text, re.I)):
        return f"{text.strip(' ?!.')} in {competition[0]}"
    if _LEADERS.search(text) and not detect_sports_league(text) and not detect_sports_team(text):
        league = detect_sports_league(prior)
        team = detect_sports_team(prior)
        label = league[0] if league and league[1] == "soccer" else _LEAGUES.get(team[2]) if team else None
        if label and not re.search(r"\b(?:nba|nfl|hockey|world cup|international|all time|ever|career|in history|for \w+|in \w+)\b", text, re.I):
            if team and re.search(r"\b(?:their|the club|their team)\b", text, re.I):
                label = team[0] + " " + label
            return f"{label} " + ("top assists" if "assist" in text.lower() else "top scorers") + " this season"
    if not prior:
        return text
    if _FEE.search(text) and re.search(r"\b(?:him|her|his|their|them)\b", text, re.I):
        topic, name = fact_focus(prior)
        if topic == "valuation":
            return f"{name} {_FEE.search(text)[0]}"
    compare = _COMPARE.fullmatch(text)
    if compare and (pair := entities(prior)):
        return f"compare {pair[0]} vs {pair[1]} {compare[1] or ''}".strip()
    if _LAST.fullmatch(text):
        topic = re.sub(r"^(?:(?:what(?:'s| is)|tell me|about|lookup|research|search for|the|latest|news|on)\s+)+",
                       "", prior, flags=re.I).strip(" .!?")
        if topic and len(topic.split()) <= 12 and not _LAST.fullmatch(topic):
            return f"{topic} latest"
    return text


def needs_context(text):
    return bool(_LAST.fullmatch(text) or _COMPARE.fullmatch(text) or _FEE.search(text) or (
        _LEADERS.search(text) and not detect_sports_league(text) and not detect_sports_team(text)))


def football_stat(query):
    league = detect_sports_league(query)
    if not league or league[1] != "soccer" or re.search(r"\b(?:ever|career|all.time|history|women|u\d\d|team goals)\b", query, re.I):
        return ""
    if _LEADERS.search(query) or (not detect_sports_team(query) and
                                  re.search(r"\b(?:goals|assists)\b", query, re.I) and
                                  re.search(r"\b(?:scored|player|how many|stats?|total)\b|'s ", query, re.I)):
        return "assists" if re.search(r"\bassists?\b", query, re.I) else "goals"
    return ""


def source_type(query):
    return next((kind for kind, cues in _SOURCE_TYPES if re.search(rf"\b(?:{cues})\b", query, re.I)), "")


def profile(query, entity, intent, multiple):
    league = detect_sports_league(query)
    metric = football_stat(query) if intent == "sports" else ""
    current = bool(_CURRENT.search(query) or intent in {"sports", "weather", "market", "news"})
    task = ("comparison" if intent == "comparison" or re.search(r"\b(?:compare|differences? between)\b", query, re.I)
            else "research" if multiple else "discovery" if re.search(r"\b(?:find|discover|best|recommend)\b", query, re.I)
            else "explanation" if re.search(r"\b(?:explain|why|how does)\b", query, re.I) else "lookup")
    domain = intent if intent in {"sports", "weather", "market"} else source_type(query) or intent
    subjects = entities(query) if task == "comparison" and not re.search(r"\bcoverage\b", query, re.I) else ()
    loc_matches = (
        re.findall(
            r"\b(?:near|in|around" + (r"|(?:flights?|travel|directions|trains?|bus(?:es)?)\s+to" if domain in {"weather", "local"} else "") + r")\s+([\w .'-]{2,50}?)(?=[?!.,;:\s]*$|\s+(?:for|on|with|under)\b)",
            query, re.I,
        )
        if domain in {"weather", "local", "product"} else ()
    )
    loc_candidate = loc_matches[-1].strip() if loc_matches else ""
    if re.fullmatch(r"\d+|stock|sale|general|mind|detail|fact|total|english|spanish|french", loc_candidate, re.I):
        loc_candidate = ""
    place = entity if domain == "weather" else loc_candidate
    answer = "table" if task == "comparison" or re.search(r"\b(?:table|standings|list|top \d+)\b", query, re.I) else "briefing" if multiple else "direct"
    topic = metric or ("schedule" if wants_fixture(query) else "standings" if league and re.search(
        r"\b(?:standings?|table|position)\b", query, re.I) else "results" if intent == "sports" and re.search(
        r"\b(?:last|latest|result)\b", query, re.I) else entity)
    season, player = None, ""
    variants = []
    focus, subject = fact_focus(query)
    if focus == "capitalization":
        domain, topic, current = "business", focus, True
        variants = [f"{subject} market cap", f"{subject} market capitalization today",
                    f"{subject} market cap USD latest"]
    elif focus == "valuation":
        domain, topic, player, current = "sports", focus, subject, True
        attribute = _FEE.search(query)[0]
        if attribute.lower() == "market price":
            attribute = "market value"
        variants = [f"{subject} {attribute}", f"{subject} market value",
                    f"{subject} valor de mercado", f"{subject} Transfermarkt"]
    elif focus == "officeholder":
        domain, topic, current = "government", focus, True
        office_match = _OFFICE.search(query.strip(" .?!"))
        role = office_match[1] if office_match else "leader"
        variants = [f"{role} of {subject}", f"{subject} current {role} official government", f"{subject} {role} sworn in"]
    elif focus == "obituaries":
        domain, topic = "biography", focus
        period = _PERIOD.search(query)[0].title()
        variants = [f"{subject} died {period}", f"{period} {subject} obituaries", f"Deaths in {period}"]
        if subject == "celebrity":
            variants[:2] = [f"celebrity deaths {period}", f"actors singers who died in {period}",
                            f"entertainment obituaries {period}"]
        elif subject == "notable people":
            variants[:2] = [f"notable people who died {period} obituaries", f"notable deaths in {period}"]
    elif metric:
        now = datetime.now(timezone.utc)
        year = re.search(r"\b((?:19|20)\d{2})(?:[/–-]\d{2,4})?\b", query)
        season = int(year[1]) if year else now.year - int(now.month < 7 and league[2] != "usa.1")
        if not year and re.search(r"\blast season\b", query, re.I):
            season -= 1
        if not _LEADERS.search(query):
            name = re.sub(r"\b(?:how|many|much|goals?|assists?|has|have|did|does|by|for|in|scored?|this|the|season|"
                          r"current|currently|last|what|are|is|player|stats?|so|far|total|make|get|record|la\s*liga|epl|ucl|\d+)\b|'s\b", " ", query, flags=re.I)
            name = re.sub(re.escape(league[0]), " ", name, flags=re.I)
            player = " ".join(name.strip(" ,./-?").split())[:75]
        scope = f"{league[0]} {season}" if league[2] == "usa.1" else f"{league[0]} {season}/{(season + 1) % 100:02d}"
        variants = [f"{scope} {player or 'player'} {metric} statistics",
                    f"{league[0]} official {metric} rankings {season}",
                    f"{scope} " + ("golden boot standings" if metric == "goals" else "assist leaders")]
    elif task == "comparison" and subjects:
        detail = {
            "product": "specifications",
            "technical": "official documentation",
            "health": "clinical evidence",
            "legal": "key provisions",
            "business": "financial results",
            "academic": "research findings",
            "entertainment": "reviews overview",
            "local": "visitor guide",
            "historical": "timeline overview",
            "cooking": "recipe method",
            "diy": "repair guide",
        }.get(domain, "overview")
        versus_tail = "independent benchmarks" if domain in {"product", "technical"} else "pros cons comparison"
        variants = [f"{s} {detail}" for s in subjects] + [f"{' vs '.join(subjects)} {versus_tail}"]
    elif domain == "technical":
        variants = [f"{entity} official documentation", f"{entity} release notes" if current else f"{entity} examples"]
    elif domain == "academic":
        variants = [f"{entity} original research DOI", f"{entity} systematic review"]
    elif domain == "health":
        variants = [f"{entity} clinical evidence medical guidelines", f"{entity} WHO CDC NIH overview"]
    elif domain == "legal":
        variants = [f"{entity} official statute court ruling", f"{entity} legal analysis summary"]
    elif domain == "product":
        variants = [f"{entity} manufacturer specifications", f"{entity} retail price {place}".strip()]
    elif domain in {"government", "business", "education", "entertainment", "historical", "local", "community", "cooking", "diy"}:
        source = {"government": "official publication", "business": "annual report",
                  "education": "official course catalog", "entertainment": "official announcement",
                  "historical": "archive", "local": "official visitor information", "community": "discussion",
                  "cooking": "recipe instructions", "diy": "step by step guide"}[domain]
        variants = [f"{entity} {source}", f"{entity} independent coverage"]
    elif multiple:
        variants = [f"{entity} primary sources", f"{entity} independent analysis"]
    elif current:
        variants = [f"{entity} latest update"]
    return QueryProfile(task, domain, topic, subjects or ((entity,) if entity else ()), current, place, answer,
                        metric, season, player, tuple(dict.fromkeys(q for q in variants if entity and len(q) <= 230)), focus)
