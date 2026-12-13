from dataclasses import dataclass


@dataclass(frozen=True)
class FeedSource:
    key: str
    title: str
    url: str
    quality: float
    topics: tuple[str, ...]


CURATED_FEEDS = (
    FeedSource(
        key="nasa",
        title="NASA News",
        url="https://www.nasa.gov/news-release/feed/",
        quality=1.0,
        topics=("space", "science", "NASA"),
    ),
    FeedSource(
        key="usgs",
        title="USGS News",
        url="https://www.usgs.gov/news/all/feed",
        quality=1.0,
        topics=("geology", "earth science", "water", "USGS"),
    ),
    FeedSource(
        key="who",
        title="WHO News",
        url="https://www.who.int/rss-feeds/news-english.xml",
        quality=1.0,
        topics=("health", "public health", "WHO"),
    ),
    FeedSource(
        key="un",
        title="UN News",
        url="https://news.un.org/feed/subscribe/en/news/all/rss.xml",
        quality=1.0,
        topics=("international", "official", "United Nations"),
    ),
    FeedSource(
        key="eu",
        title="European Commission News",
        url="https://ec.europa.eu/commission/presscorner/api/rss",
        quality=1.0,
        topics=("Europe", "regional", "official", "European Commission"),
    ),
    FeedSource(
        key="govuk",
        title="UK Government News",
        url="https://www.gov.uk/government/feed",
        quality=1.0,
        topics=("United Kingdom", "official", "policy"),
    ),
    FeedSource(
        key="cdc",
        title="CDC News",
        url="https://tools.cdc.gov/api/v2/resources/media/316422.rss",
        quality=1.0,
        topics=("health", "CDC", "public health"),
    ),
    FeedSource(
        key="nist",
        title="NIST News",
        url="https://www.nist.gov/news-events/news/rss.xml",
        quality=1.0,
        topics=("standards", "technology", "cybersecurity"),
    ),
    FeedSource(
        key="arxiv",
        title="arXiv Computer Science",
        url="https://rss.arxiv.org/rss/cs",
        quality=0.9,
        topics=("research", "computer science", "niche technical"),
    ),
    FeedSource(
        key="bbc",
        title="BBC World News",
        url="https://feeds.bbci.co.uk/news/world/rss.xml",
        quality=0.85,
        topics=("world", "regional", "news"),
    ),
    FeedSource(
        key="bbc-sport",
        title="BBC Sport",
        url="https://feeds.bbci.co.uk/sport/rss.xml",
        quality=0.9,
        topics=("sports", "football", "cricket", "match", "score"),
    ),
    FeedSource(
        key="guardian",
        title="The Guardian World",
        url="https://www.theguardian.com/world/rss",
        quality=0.85,
        topics=("world", "regional", "analysis"),
    ),
    FeedSource(
        key="guardian-sport",
        title="The Guardian Sport",
        url="https://www.theguardian.com/sport/rss",
        quality=0.9,
        topics=("sports", "football", "cricket", "match", "score"),
    ),
    FeedSource(
        key="rfi",
        title="RFI World",
        url="https://www.rfi.fr/en/rss",
        quality=0.85,
        topics=("multilingual", "France", "world"),
    ),
    FeedSource(
        key="el-pais",
        title="EL PAIS",
        url="https://feeds.elpais.com/mrss-s/lista/3742",
        quality=0.85,
        topics=("Spanish", "regional", "multilingual"),
    ),
    FeedSource("npr", "NPR World", "https://feeds.npr.org/1004/rss.xml",
               0.85, ("world", "news")),
    FeedSource("dw", "DW World", "https://rss.dw.com/rdf/rss-en-world",
               0.85, ("world", "news")),
    FeedSource("aljazeera", "Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml",
               0.85, ("world", "news")),
)
