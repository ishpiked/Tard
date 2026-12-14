from dataclasses import dataclass, replace
from urllib.parse import urlsplit

from services.reader import validate_public_url


@dataclass(frozen=True)
class PublisherSource:
    key: str
    name: str
    topics: tuple[str, ...]
    url: str
    feed_url: str | None
    availability: str
    availability_reason: str
    article_reading: str
    feed_hosts: tuple[str, ...]


PUBLISHERS = (
    PublisherSource(
        "bbc",
        "BBC",
        ("general", "world"),
        "https://www.bbc.com/news",
        None,
        "blocked_by_policy",
        "Automated article and AI use requires permission.",
        "not_verified",
        ("bbc.com", "bbc.co.uk"),
    ),
    PublisherSource(
        "reuters",
        "Reuters",
        ("general", "world"),
        "https://www.reuters.com/",
        None,
        "blocked_by_policy",
        "Automated collection requires prior permission.",
        "not_verified",
        ("reuters.com",),
    ),
    PublisherSource(
        "al_jazeera",
        "Al Jazeera",
        ("general", "world"),
        "https://www.aljazeera.com/",
        "https://www.aljazeera.com/xml/rss/all.xml",
        "blocked_by_policy",
        "The verified public RSS feed is not enabled because automated "
        "text mining and AI use require prior permission.",
        "not_verified",
        ("aljazeera.com",),
    ),
    PublisherSource(
        "dw",
        "DW",
        ("general", "world"),
        "https://www.dw.com/",
        None,
        "blocked_by_policy",
        "Automated article use requires prior permission.",
        "not_verified",
        ("dw.com",),
    ),
    PublisherSource(
        "cnn",
        "CNN",
        ("general", "world"),
        "https://www.cnn.com/",
        None,
        "search_only",
        "No permitted official feed has been verified.",
        "not_verified",
        ("cnn.com",),
    ),
    PublisherSource(
        "firstpost",
        "Firstpost",
        ("general", "world"),
        "https://www.firstpost.com/",
        None,
        "search_only",
        "No permitted official feed has been verified.",
        "not_verified",
        ("firstpost.com",),
    ),
    PublisherSource(
        "ign",
        "IGN",
        ("gaming", "anime"),
        "https://www.ign.com/",
        None,
        "blocked_by_policy",
        "Automated retrieval requires written permission.",
        "not_verified",
        ("ign.com",),
    ),
    PublisherSource(
        "anime_news_network",
        "Anime News Network",
        ("anime",),
        "https://www.animenewsnetwork.com/",
        None,
        "search_only",
        "The verified news-feed endpoint is disallowed for this bot.",
        "not_verified",
        ("animenewsnetwork.com",),
    ),
    PublisherSource(
        "billboard",
        "Billboard",
        ("music", "entertainment"),
        "https://www.billboard.com/",
        None,
        "search_only",
        "No permitted official feed has been verified.",
        "not_verified",
        ("billboard.com",),
    ),
    PublisherSource(
        "variety",
        "Variety",
        ("music", "entertainment"),
        "https://variety.com/",
        None,
        "search_only",
        "No permitted official feed has been verified.",
        "not_verified",
        ("variety.com",),
    ),
    PublisherSource(
        "deadline",
        "Deadline",
        ("music", "entertainment"),
        "https://deadline.com/",
        None,
        "search_only",
        "No permitted official feed has been verified.",
        "not_verified",
        ("deadline.com",),
    ),
    PublisherSource(
        "espn",
        "ESPN",
        ("sports",),
        "https://www.espn.com/",
        None,
        "search_only",
        "No permitted official feed has been verified; the unofficial "
        "scoreboard API is not used.",
        "not_verified",
        ("espn.com",),
    ),
)

PUBLISHERS_BY_KEY = {source.key: source for source in PUBLISHERS}


def configured_publishers(feed_urls):
    if not isinstance(feed_urls, dict):
        raise ValueError("NEWS_FEED_URLS must be a JSON object.")
    unknown = set(feed_urls) - set(PUBLISHERS_BY_KEY)
    if unknown:
        raise ValueError(
            "NEWS_FEED_URLS contains unknown publisher keys."
        )

    configured = []
    for source in PUBLISHERS:
        feed_url = feed_urls.get(source.key)
        if feed_url is None:
            configured.append(source)
            continue
        if source.key == "espn":
            raise ValueError(
                "ESPN has no verified permitted feed configured; its "
                "unofficial scoreboard endpoint is not available here."
            )
        parsed = validate_public_url(feed_url)
        hostname = (parsed.hostname or "").lower() if parsed else ""
        if (
            parsed is None
            or parsed.scheme.lower() != "https"
            or parsed.port not in {None, 443}
            or not any(
                hostname == domain
                or hostname.endswith(f".{domain}")
                for domain in source.feed_hosts
            )
        ):
            raise ValueError(
                "Each configured publisher feed must use HTTPS on its "
                "official publisher domain."
            )
        configured.append(replace(
            source,
            feed_url=feed_url,
            availability="configured",
            availability_reason=(
                "Configured by the operator. Automated use must be "
                "authorized by the publisher."
            ),
        ))
    return tuple(configured)


def publisher_for_url(url):
    try:
        hostname = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return None
    return next(
        (
            source
            for source in PUBLISHERS
            if any(
                hostname == domain
                or hostname.endswith(f".{domain}")
                for domain in source.feed_hosts
            )
        ),
        None,
    )


def can_read_article(url):
    source = publisher_for_url(url)
    return source is None or source.article_reading == "permitted"


def publisher_name(url):
    source = publisher_for_url(url)
    return source.name if source is not None else ""
