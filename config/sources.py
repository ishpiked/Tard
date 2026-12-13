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
)
