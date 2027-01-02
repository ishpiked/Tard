"""Async SSRF-safe web crawler, structured extractor, and open fallback sources."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import math
import re
import socket
import time
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from itertools import zip_longest
from urllib.parse import quote, urljoin, urlsplit

import httpx
from protego import Protego

logger = logging.getLogger(__name__)

_USER_AGENT = "TardBot/1.0"
_ACCEPT_HEADER = (
    "text/html,application/xhtml+xml,application/xml;q=0.9,"
    "text/markdown;q=0.8,application/json;q=0.8,text/plain;q=0.7,*/*;q=0.2"
)
_MAX_PAGE_BYTES = 1_500_000
_DOCUMENT_CHARS = 28_000
_MAX_REDIRECTS = 7
_MAX_CONCURRENT_CRAWLS = 8
_MAX_PER_HOST_CONCURRENT = 2
_DNS_TIMEOUT_SECONDS = 3.5
_CACHE_MAX_ENTRIES = 192
_CACHE_TTL_SECONDS = 600.0
_DNS_CACHE_TTL_SECONDS = 60.0
_ALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/markdown",
    "text/x-markdown",
    "text/rst",
    "text/csv",
    "text/tab-separated-values",
    "text/plain",
    "text/yaml",
    "application/yaml",
    "application/json",
    "application/problem+json",
    "application/vnd.api+json",
    "text/json",
    "application/ld+json",
    "application/xml",
    "application/rdf+xml",
    "text/xml",
    "application/rss+xml",
    "application/atom+xml",
    "application/pdf",
)
_SKIP_LINK_PATH = re.compile(
    r"/(?:login|signin|sign-in|log-in|logout|signout|signup|sign-up|register|"
    r"auth|oauth|captcha|challenge|checkpoint|privacy(?:-policy)?|terms(?:-of-(?:use|service))?|"
    r"cookie(?:-policy)?|legal|dmca|careers|jobs|advertise|contact-us|subscribe|"
    r"newsletter|account|settings|cart|checkout|share|intent/tweet)(?:/|$|\?)",
    re.IGNORECASE,
)
_GENERIC_ANCHOR = re.compile(
    r"^(?:read\s+more|learn\s+more|click\s+here|here|more|view\s+all|see\s+all|"
    r"continue(?:\s+reading)?|next|previous|prev|back|home|menu|close|skip|"
    r"share|tweet|like|comment|reply|subscribe|sign\s+(?:in|up)|log\s+(?:in|out))$",
    re.IGNORECASE,
)
_LOGIN_REDIRECT_PATH = re.compile(
    r"/(?:login|signin|sign-in|log-in|auth|oauth|captcha|challenge|checkpoint)(?:/|$|\?)",
    re.IGNORECASE,
)
_SKIP_EXTENSIONS = (
    ".pdf", ".zip", ".gz", ".tar", ".rar", ".7z", ".exe", ".dmg", ".apk",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".mp3", ".mp4",
    ".wav", ".avi", ".mov", ".mkv", ".woff", ".woff2", ".ttf", ".css", ".js",
)
_BLOCK_PAGE_PATTERNS = re.compile(
    r"(?:just a moment\.\.\.|checking your browser before accessing|"
    r"cf-browser-verification|cf_chl_opt|attention required!\s*\|\s*cloudflare|"
    r"verify you are human|please enable javascript and cookies|"
    r"enable javascript to continue|pardon our interruption|"
    r"access to this page has been denied|bot detection)",
    re.IGNORECASE,
)
_BOILERPLATE_TAGS = frozenset({
    "script", "style", "noscript", "svg", "iframe", "canvas", "template",
    "button", "select", "option", "textarea", "input", "nav",
    "dialog", "object", "embed", "applet", "map", "area",
})
_RELAXED_SKIP_TAGS = frozenset({
    "script", "style", "noscript", "svg", "iframe", "canvas", "template",
    "button", "select", "option", "textarea", "input", "nav", "object", "embed",
})
_CHROME_TAGS = frozenset({"header", "footer", "aside"})
_BOILERPLATE_CLASS_ID = re.compile(
    r"(?:^|\s)(?:cookie[-_]?(?:banner|bar|consent|notice|popup|modal|wall|overlay)?|"
    r"consent[-_]?(?:banner|modal|popup|overlay|manager)?|gdpr[-_]?(?:banner|notice|modal)?|"
    r"popup[-_]?(?:overlay|modal|box|container)?|modal[-_]?(?:overlay|backdrop|dialog)?|"
    r"newsletter[-_]?(?:signup|box|form|banner|popup|widget)?|"
    r"social[-_]?share|share[-_]?bar|share[-_]?buttons|breadcrumb(?:s)?|"
    r"sidebar(?:[-_]?(?:widget|ad|promo|nav|menu|links|rail))?|ad[-_]?slot|"
    r"ad[-_]?container|ad[-_]?banner|advert(?:isement)?|promo[-_]?box|"
    r"related[-_]?posts|recommended[-_]?(?:posts|articles)?|"
    r"comment[-_]?list|comments[-_]?section|site[-_]?nav|top[-_]?nav|"
    r"nav[-_]?menu|footer[-_]?nav|skip[-_]?link|sr[-_]?only)(?=\s|$)",
    re.IGNORECASE,
)
_BLOCK_TITLE_PATTERNS = re.compile(
    r"(?:just a moment\.\.\.|attention required!\s*\|\s*cloudflare|"
    r"access denied|pardon our interruption|robot or human|security check)",
    re.IGNORECASE,
)
_META_REFRESH_URL = re.compile(r"^\s*\d+\s*;\s*url\s*=\s*['\"]?([^'\"\s;>]+)", re.IGNORECASE)
_META_CHARSET = re.compile(
    rb"<meta[^>]+charset\s*=\s*['\"]?\s*([A-Za-z0-9._-]+)",
    re.IGNORECASE,
)
_TECH_RSS_FEEDS = (
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/index"),
    ("TechCrunch", "https://techcrunch.com/feed/"),
    ("The Verge", "https://www.theverge.com/rss/index.xml"),
    ("The Register", "https://www.theregister.com/headlines.atom"),
    ("Wired", "https://www.wired.com/feed/rss"),
)
_PUBLISHER_RSS_FEEDS = {
    "world": (
        ("The Guardian", "https://www.theguardian.com/world/rss"),
        ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
        ("NPR", "https://feeds.npr.org/1004/rss.xml"),
        ("DW News", "https://rss.dw.com/rdf/rss-en-all"),
        ("Sky News", "https://feeds.skynews.com/feeds/rss/world.xml"),
        ("PBS News", "https://www.pbs.org/newshour/feeds/rss/world"),
    ),
    "news": (
        ("The Guardian", "https://www.theguardian.com/world/rss"),
        ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
        ("NPR", "https://feeds.npr.org/1001/rss.xml"),
        ("France 24", "https://www.france24.com/en/rss"),
        ("PBS News", "https://www.pbs.org/newshour/feeds/rss/world"),
    ),
    "technology": _TECH_RSS_FEEDS,
    "business": (
        ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
        ("The Guardian Business", "https://www.theguardian.com/uk/business/rss"),
        ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Cointelegraph", "https://cointelegraph.com/rss"),
    ),
    "crypto": (
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Cointelegraph", "https://cointelegraph.com/rss"),
        ("Decrypt", "https://decrypt.co/feed"),
    ),
    "football": (
        ("BBC Football", "https://feeds.bbci.co.uk/sport/football/rss.xml"),
        ("The Guardian Football", "https://www.theguardian.com/football/rss"),
        ("ESPN Soccer", "https://www.espn.com/espn/rss/soccer/news"),
        ("Sky Sports Football", "https://www.skysports.com/rss/12040"),
    ),
    "sport": (
        ("BBC Sport", "https://feeds.bbci.co.uk/sport/rss.xml"),
        ("ESPN", "https://www.espn.com/espn/rss/news"),
        ("The Guardian Sport", "https://www.theguardian.com/uk/sport/rss"),
        ("Sky Sports", "https://www.skysports.com/rss/12040"),
    ),
    "cricket": (
        ("BBC Cricket", "https://feeds.bbci.co.uk/sport/cricket/rss.xml"),
        ("ESPNcricinfo", "https://www.espncricinfo.com/rss/content/story/feeds/0.xml"),
    ),
    "science": (
        ("BBC Science", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
        ("ScienceDaily", "https://www.sciencedaily.com/rss/all.xml"),
        ("Ars Technica Science", "https://feeds.arstechnica.com/arstechnica/science"),
        ("NASA", "https://www.nasa.gov/feed/"),
        ("ESA", "https://www.esa.int/rssfeed/Our_Activities/Space_Science"),
    ),
    "india": (
        ("BBC India", "https://feeds.bbci.co.uk/news/world/asia/india/rss.xml"),
        ("The Hindu", "https://www.thehindu.com/news/national/feeder/default.rss"),
        ("NDTV", "https://feeds.feedburner.com/ndtvnews-top-stories"),
    ),
    "asia": (
        ("BBC Asia", "https://feeds.bbci.co.uk/news/world/asia/rss.xml"),
        ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
    ),
    "uk": (
        ("BBC UK", "https://feeds.bbci.co.uk/news/uk/rss.xml"),
        ("The Guardian UK", "https://www.theguardian.com/uk-news/rss"),
    ),
    "us": (
        ("BBC US", "https://feeds.bbci.co.uk/news/world/us_and_canada/rss.xml"),
        ("NPR US", "https://feeds.npr.org/1003/rss.xml"),
        ("The Guardian US", "https://www.theguardian.com/us-news/rss"),
    ),
}
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_BLOCK_BREAK_TAGS = frozenset({
    "p", "div", "section", "article", "main", "blockquote", "pre",
    "ul", "ol", "li", "dl", "dt", "dd", "table", "tr", "br", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6", "figcaption",
})
_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})
_WORD_RE = re.compile(r"[^\W_]+(?:\.\d+)*")
_NUMBER_RE = re.compile(
    r"(?:[$€£₹¥]\s*\d[\d,.]*(?:\s*(?:k|m|b|million|billion|trillion))?"
    r"|\b\d[\d,.]*\s*(?:%|usd|eur|gbp|inr|c|f|km|mi|gb|tb|mb|ghz|mhz|ms|fps|watts?|w)\b"
    r"|\bv\d+\.\d+(?:\.\d+)?\b"
    r"|\b20\d{2}\b)",
    re.IGNORECASE,
)
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "what", "when", "where", "which", "who", "why", "with",
    "do", "did", "does", "was", "were", "will", "would", "could", "can",
    "has", "have", "been", "its", "there", "about", "please", "tell",
    "me", "give", "show", "you", "any", "some", "get", "if", "more",
})
_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}
_BBC_FEEDS = {
    "world": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "news": "https://feeds.bbci.co.uk/news/rss.xml",
    "technology": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "crypto": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "science": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "india": "https://feeds.bbci.co.uk/news/world/asia/india/rss.xml",
    "asia": "https://feeds.bbci.co.uk/news/world/asia/rss.xml",
    "uk": "https://feeds.bbci.co.uk/news/uk/rss.xml",
    "us": "https://feeds.bbci.co.uk/news/world/us_and_canada/rss.xml",
    "sport": "https://feeds.bbci.co.uk/sport/rss.xml",
    "football": "https://feeds.bbci.co.uk/sport/football/rss.xml",
    "cricket": "https://feeds.bbci.co.uk/sport/cricket/rss.xml",
}
_GNEWS_TOPICS = {
    "world": ("WORLD", "en-US", "US", "US:en"),
    "news": ("WORLD", "en-US", "US", "US:en"),
    "technology": ("TECHNOLOGY", "en-US", "US", "US:en"),
    "business": ("BUSINESS", "en-US", "US", "US:en"),
    "crypto": ("BUSINESS", "en-US", "US", "US:en"),
    "science": ("SCIENCE", "en-US", "US", "US:en"),
    "sport": ("SPORTS", "en-US", "US", "US:en"),
    "football": ("SPORTS", "en-US", "US", "US:en"),
    "cricket": ("SPORTS", "en-IN", "IN", "IN:en"),
    "india": ("NATION", "en-IN", "IN", "IN:en"),
    "uk": ("NATION", "en-GB", "GB", "GB:en"),
    "us": ("NATION", "en-US", "US", "US:en"),
}
_SPORTS_LEAGUES = (
    (re.compile(r"\b(?:la\s*liga|laliga|spanish\s+league)\b", re.I),
     "La Liga", "soccer", "esp.1", "https://www.espn.com/soccer/standings/_/league/esp.1"),
    (re.compile(r"\b(?:premier\s+league|epl|english\s+premier)\b", re.I),
     "Premier League", "soccer", "eng.1", "https://www.espn.com/soccer/standings/_/league/eng.1"),
    (re.compile(r"\bserie\s+a\b", re.I),
     "Serie A", "soccer", "ita.1", "https://www.espn.com/soccer/standings/_/league/ita.1"),
    (re.compile(r"\bbundesliga\b", re.I),
     "Bundesliga", "soccer", "ger.1", "https://www.espn.com/soccer/standings/_/league/ger.1"),
    (re.compile(r"\bligue\s+1\b", re.I),
     "Ligue 1", "soccer", "fra.1", "https://www.espn.com/soccer/standings/_/league/fra.1"),
    (re.compile(r"\b(?:champions\s+league|ucl)\b", re.I),
     "UEFA Champions League", "soccer", "uefa.champions", "https://www.espn.com/soccer/standings/_/league/uefa.champions"),
    (re.compile(r"\bmls\b", re.I),
     "MLS", "soccer", "usa.1", "https://www.espn.com/soccer/standings/_/league/usa.1"),
    (re.compile(r"\bnba\b", re.I),
     "NBA", "basketball", "nba", "https://www.espn.com/nba/standings"),
    (re.compile(r"\bnfl\b", re.I),
     "NFL", "football", "nfl", "https://www.espn.com/nfl/standings"),
    (re.compile(r"\bnhl\b", re.I),
     "NHL", "hockey", "nhl", "https://www.espn.com/nhl/standings"),
    (re.compile(r"\bmlb\b", re.I),
     "MLB", "baseball", "mlb", "https://www.espn.com/mlb/standings"),
)


_MARKET_OVERVIEW_PATTERN = re.compile(
    r"\b(?:crypto\s+market|crypto\s+stats|global\s+crypto|altcoin\s+market|trending\s+crypto|"
    r"trending\s+coins?|stock\s+market|market\s+stats|market\s+overview|markets?\s+today|"
    r"trending\s+stocks?|top\s+movers?|market\s+cap\s+today|how(?:'s|\s+is)\s+the\s+market)\b",
    re.IGNORECASE,
)


def detect_market_overview_query(query: str) -> str | None:
    """Return 'crypto', 'stocks', or 'both' for broad market stats/overview requests."""
    q = (query or "").strip()
    if not q or not _MARKET_OVERVIEW_PATTERN.search(q):
        return None
    is_crypto = bool(re.search(r"\b(?:crypto|coin|coins|altcoin|btc\s+dominance|defi)\b", q, re.I))
    is_stocks = bool(re.search(r"\b(?:stock|stocks|equit(?:y|ies)|wall\s+street|indices|index)\b", q, re.I))
    if is_crypto and not is_stocks:
        return "crypto"
    if is_stocks and not is_crypto:
        return "stocks"
    return "both"


_CRYPTO_TOKENS = {
    "ton": ("the-open-network", "TON", "Toncoin"),
    "toncoin": ("the-open-network", "TON", "Toncoin"),
    "the open network": ("the-open-network", "TON", "Toncoin"),
    "btc": ("bitcoin", "BTC", "Bitcoin"),
    "bitcoin": ("bitcoin", "BTC", "Bitcoin"),
    "eth": ("ethereum", "ETH", "Ethereum"),
    "ethereum": ("ethereum", "ETH", "Ethereum"),
    "sol": ("solana", "SOL", "Solana"),
    "solana": ("solana", "SOL", "Solana"),
    "xrp": ("ripple", "XRP", "XRP"),
    "ripple": ("ripple", "XRP", "XRP"),
    "doge": ("dogecoin", "DOGE", "Dogecoin"),
    "dogecoin": ("dogecoin", "DOGE", "Dogecoin"),
    "bnb": ("binancecoin", "BNB", "BNB"),
    "ada": ("cardano", "ADA", "Cardano"),
    "cardano": ("cardano", "ADA", "Cardano"),
    "avax": ("avalanche-2", "AVAX", "Avalanche"),
    "avalanche": ("avalanche-2", "AVAX", "Avalanche"),
    "dot": ("polkadot", "DOT", "Polkadot"),
    "polkadot": ("polkadot", "DOT", "Polkadot"),
    "link": ("chainlink", "LINK", "Chainlink"),
    "chainlink": ("chainlink", "LINK", "Chainlink"),
    "ltc": ("litecoin", "LTC", "Litecoin"),
    "litecoin": ("litecoin", "LTC", "Litecoin"),
    "sui": ("sui", "SUI", "Sui"),
    "apt": ("aptos", "APT", "Aptos"),
    "aptos": ("aptos", "APT", "Aptos"),
    "arb": ("arbitrum", "ARB", "Arbitrum"),
    "arbitrum": ("arbitrum", "ARB", "Arbitrum"),
    "op": ("optimism", "OP", "Optimism"),
    "shib": ("shiba-inu", "SHIB", "Shiba Inu"),
    "pepe": ("pepe", "PEPE", "Pepe"),
    "uni": ("uniswap", "UNI", "Uniswap"),
    "uniswap": ("uniswap", "UNI", "Uniswap"),
    "near": ("near", "NEAR", "NEAR Protocol"),
    "atom": ("cosmos", "ATOM", "Cosmos"),
    "trx": ("tron", "TRX", "TRON"),
    "tron": ("tron", "TRX", "TRON"),
    "not": ("notcoin", "NOT", "Notcoin"),
    "notcoin": ("notcoin", "NOT", "Notcoin"),
    "matic": ("polygon-ecosystem-token", "POL", "Polygon"),
    "pol": ("polygon-ecosystem-token", "POL", "Polygon"),
    "polygon": ("polygon-ecosystem-token", "POL", "Polygon"),
    "usdt": ("tether", "USDT", "Tether"),
    "usdc": ("usd-coin", "USDC", "USD Coin"),
    "bch": ("bitcoin-cash", "BCH", "Bitcoin Cash"),
    "xlm": ("stellar", "XLM", "Stellar"),
    "hbar": ("hedera-hashgraph", "HBAR", "Hedera"),
    "icp": ("internet-computer", "ICP", "Internet Computer"),
    "aave": ("aave", "AAVE", "Aave"),
    "xmr": ("monero", "XMR", "Monero"),
    "monero": ("monero", "XMR", "Monero"),
    "algo": ("algorand", "ALGO", "Algorand"),
    "fil": ("filecoin", "FIL", "Filecoin"),
    "ondo": ("ondo-finance", "ONDO", "Ondo"),
    "sei": ("sei-network", "SEI", "Sei"),
    "kas": ("kaspa", "KAS", "Kaspa"),
    "render": ("render-token", "RENDER", "Render"),
    "wif": ("dogwifcoin", "WIF", "dogwifhat"),
    "bonk": ("bonk", "BONK", "Bonk"),
    "floki": ("floki", "FLOKI", "Floki"),
    "etc": ("ethereum-classic", "ETC", "Ethereum Classic"),
}
_STOCK_ALIASES = {
    "apple": ("AAPL", "Apple"),
    "aapl": ("AAPL", "Apple"),
    "nvidia": ("NVDA", "NVIDIA"),
    "nvda": ("NVDA", "NVIDIA"),
    "tesla": ("TSLA", "Tesla"),
    "tsla": ("TSLA", "Tesla"),
    "microsoft": ("MSFT", "Microsoft"),
    "msft": ("MSFT", "Microsoft"),
    "google": ("GOOGL", "Alphabet"),
    "alphabet": ("GOOGL", "Alphabet"),
    "googl": ("GOOGL", "Alphabet"),
    "amazon": ("AMZN", "Amazon"),
    "amzn": ("AMZN", "Amazon"),
    "meta": ("META", "Meta"),
    "amd": ("AMD", "AMD"),
    "intel": ("INTC", "Intel"),
    "intc": ("INTC", "Intel"),
    "netflix": ("NFLX", "Netflix"),
    "nflx": ("NFLX", "Netflix"),
    "s&p 500": ("^GSPC", "S&P 500"),
    "s&p500": ("^GSPC", "S&P 500"),
    "sp500": ("^GSPC", "S&P 500"),
    "nasdaq": ("^IXIC", "NASDAQ Composite"),
    "dow jones": ("^DJI", "Dow Jones"),
    "nifty": ("^NSEI", "NIFTY 50"),
    "nifty 50": ("^NSEI", "NIFTY 50"),
    "sensex": ("^BSESN", "BSE Sensex"),
    "gold": ("GC=F", "Gold Futures"),
    "silver": ("SI=F", "Silver Futures"),
    "crude oil": ("CL=F", "WTI Crude Oil"),
    "oil": ("CL=F", "WTI Crude Oil"),
    "brent": ("BZ=F", "Brent Crude Oil"),
}
_FX_CODES = frozenset({
    "usd", "eur", "inr", "gbp", "jpy", "cad", "aud", "chf", "cny", "sgd",
    "hkd", "aed", "sar", "krw", "brl", "mxn", "zar", "rub", "try", "nzd",
})
_FX_NAME_MAP = {
    "dollar": "USD", "dollars": "USD",
    "euro": "EUR", "euros": "EUR",
    "rupee": "INR", "rupees": "INR",
    "pound": "GBP", "pounds": "GBP",
    "yen": "JPY",
}
_FOOTBALL_CLUBS = (
    (re.compile(r"\b(?:rcd\s+)?espanyol\b", re.I), "Espanyol", "soccer", "esp.1"),
    (re.compile(r"\b(?:fc\s+)?(?:barcelona|bar[cç]a)\b", re.I), "Barcelona", "soccer", "esp.1"),
    (re.compile(r"\breal\s+madrid\b", re.I), "Real Madrid", "soccer", "esp.1"),
    (re.compile(r"\batl[eé]tico\s+madrid\b", re.I), "Atletico Madrid", "soccer", "esp.1"),
    (re.compile(r"\bsevilla\b", re.I), "Sevilla", "soccer", "esp.1"),
    (re.compile(r"\breal\s+sociedad\b", re.I), "Real Sociedad", "soccer", "esp.1"),
    (re.compile(r"\bvillarreal\b", re.I), "Villarreal", "soccer", "esp.1"),
    (re.compile(r"\barsenal\b", re.I), "Arsenal", "soccer", "eng.1"),
    (re.compile(r"\bliverpool\b", re.I), "Liverpool", "soccer", "eng.1"),
    (re.compile(r"\b(?:man(?:chester)?\s+city|mcfc)\b", re.I), "Manchester City", "soccer", "eng.1"),
    (re.compile(r"\b(?:man(?:chester)?\s+(?:united|utd)|mufc)\b", re.I), "Manchester United", "soccer", "eng.1"),
    (re.compile(r"\bchelsea\b", re.I), "Chelsea", "soccer", "eng.1"),
    (re.compile(r"\btottenham(?:\s+hotspur)?|spurs\b", re.I), "Tottenham Hotspur", "soccer", "eng.1"),
    (re.compile(r"\bnewcastle(?:\s+united)?\b", re.I), "Newcastle United", "soccer", "eng.1"),
    (re.compile(r"\baston\s+villa\b", re.I), "Aston Villa", "soccer", "eng.1"),
    (re.compile(r"\bbayern(?:\s+munich)?\b", re.I), "Bayern Munich", "soccer", "ger.1"),
    (re.compile(r"\b(?:borussia\s+)?dortmund|bvb\b", re.I), "Borussia Dortmund", "soccer", "ger.1"),
    (re.compile(r"\bbayer\s+leverkusen\b", re.I), "Bayer Leverkusen", "soccer", "ger.1"),
    (re.compile(r"\b(?:psg|paris\s+saint[- ]germain)\b", re.I), "Paris Saint-Germain", "soccer", "fra.1"),
    (re.compile(r"\bjuventus|juve\b", re.I), "Juventus", "soccer", "ita.1"),
    (re.compile(r"\binter\s+milan|internazionale\b", re.I), "Internazionale", "soccer", "ita.1"),
    (re.compile(r"\bac\s+milan\b", re.I), "AC Milan", "soccer", "ita.1"),
    (re.compile(r"\bnapoli\b", re.I), "Napoli", "soccer", "ita.1"),
    (re.compile(r"\binter\s+miami\b", re.I), "Inter Miami", "soccer", "usa.1"),
)
_MARKET_PRICE_HINT = re.compile(
    r"\b(?:price|prices|pricing|worth|cost|costs|market\s*cap|mcap|spot|ticker|"
    r"exchange\s+rate|trading\s+at|trade\s+at|trading\s+value|market\s+stats?|live\s+value|"
    r"value\s+of|how\s+much\s+is|stock|stocks|stock\s+price|share\s+price|crypto|coin|token)\b",
    re.IGNORECASE,
)


def detect_sports_team(query: str) -> tuple[str, str, str] | None:
    """Return (team_name, sport, league_code) for known clubs."""
    q = query or ""
    matches = [(match.start(), name, sport, code) for pattern, name, sport, code in _FOOTBALL_CLUBS
               if (match := pattern.search(q))]
    return min(matches)[1:] if matches else None


RECORD_WIN = re.compile(
    r"\b(?:biggest|largest|record|greatest|widest|highest|heaviest)\s+"
    r"(?:(?:ever|winning|margin|score|goal|league)\s+){0,2}(?:win(?:s)?|victor(?:y|ies)|defeat|margin|scoreline)\b", re.I,
)


def record_teams(query):
    if not RECORD_WIN.search(query or ""):
        return ()
    matches = sorted((match.start(), name) for pattern, name, _, _ in _FOOTBALL_CLUBS
                     if (match := pattern.search(query)))
    return tuple(name for _, name in matches)


def record_passage(text, teams):
    """Require a record claim and a score near both clubs, not just an old result."""
    for match in RECORD_WIN.finditer(text):
        passage = text[max(0, match.start() - 320):match.end() + 300]
        if (re.search(r"\b\d{1,2}\s*[-–:]\s*\d{1,2}\b", passage)
                and all(pattern.search(passage) for pattern, name, _, _ in _FOOTBALL_CLUBS if name in teams)):
            return passage
    return ""


async def fetch_club_records(client, query, deadline):
    teams = record_teams(query)
    remaining = deadline - asyncio.get_running_loop().time()
    if not teams or remaining <= 0.4 or other_squad(query):
        return []
    titles = {
        "Barcelona": "FC Barcelona", "Espanyol": "RCD Espanyol", "Real Madrid": "Real Madrid CF",
        "Atletico Madrid": "Atlético Madrid", "Bayern Munich": "FC Bayern Munich",
        "Dortmund": "Borussia Dortmund", "Internazionale": "Inter Milan",
        "Paris Saint-Germain": "Paris Saint-Germain FC", "AC Milan": "AC Milan",
    }
    title = titles.get(teams[0], teams[0] + " FC")
    url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
    body = await _safe_get_text(client, url, None, min(remaining, 5))
    if not body:
        return []

    def extract():
        for paragraph in re.findall(r"<p\b[^>]*>(.*?)</p>", body, re.S | re.I):
            plain = _clean_ws(unescape(re.sub(r"<[^>]+>", "", paragraph)))
            passage = record_passage(plain, teams)
            if passage:
                return [FallbackHit(title=title + " match records", url=url,
                                    content=passage, source="club_history")]
        return []

    return await asyncio.to_thread(extract)


def wants_fixture(query: str) -> bool:
    """Recognize schedule and opponent questions, including conversational follow ups."""
    return bool(re.search(
        r"\b(?:fixtures?|schedules?|next\s+(?:match|game|opponent)|upcoming\s+(?:matches|games?)|"
        r"(?:play(?:ing)?|face|facing)\s+(?:against|next)|who\b.{0,60}\b(?:play(?:ing)?|face|facing))\b",
        query, re.I,
    ) or (detect_sports_league(query) and re.search(r"\bnext\b", query, re.I)))


_OTHER_SQUAD = re.compile(r"\b(?:u[\s-]?(?:17|18|19|20|21|23)|youth|women(?:'s)?|femen[ií]|reserves?)\b", re.I)


def other_squad(text):
    return bool(_OTHER_SQUAD.search(text))


def detect_market_query(query: str) -> dict | None:
    """Identify crypto, stock, index, commodity, or FX live-price queries."""
    q = (query or "").strip()
    if not q:
        return None
    low = q.lower()

    # 1. FX currency pair ("USD to INR", "EUR/USD", "dollars in rupees")
    fx_match = re.search(
        r"\b(usd|eur|inr|gbp|jpy|cad|aud|chf|cny|sgd|hkd|aed|sar|krw|brl|mxn|zar|rub|try|nzd|"
        r"dollars?|euros?|rupees?|pounds?|yen)\s*(?:to|in|/|-)\s*"
        r"(usd|eur|inr|gbp|jpy|cad|aud|chf|cny|sgd|hkd|aed|sar|krw|brl|mxn|zar|rub|try|nzd|"
        r"dollars?|euros?|rupees?|pounds?|yen)\b",
        low,
    )
    if fx_match:
        base = _FX_NAME_MAP.get(fx_match.group(1), fx_match.group(1).upper())
        quote_ccy = _FX_NAME_MAP.get(fx_match.group(2), fx_match.group(2).upper())
        if base in {c.upper() for c in _FX_CODES} and quote_ccy in {c.upper() for c in _FX_CODES} and base != quote_ccy:
            return {"kind": "fx", "base": base, "quote": quote_ccy, "label": f"{base} {quote_ccy}"}

    has_market_cue = bool(_MARKET_PRICE_HINT.search(q))
    has_equity_cue = bool(re.search(
        r"\b(?:stocks?|shares?|ticker|market\s*cap(?:itali[sz]ation)?|nasdaq|nyse|earnings|dividend|etf|trading\s+at|pe\s+ratio)\b|\$[A-Z]{1,5}\b",
        q, re.I,
    ))
    has_index_live_cue = bool(re.search(r"\b(?:today|now|rn|live|right\s+now|close|closed|open|points?|up|down|chart|performance|levels?)\b", low))

    # 1b. Crypto-to-fiat pair ("BTC to INR", "ETH in EUR", "SOL/USD")
    if fx_match is None:
        crypto_pair = re.search(
            r"\b(btc|bitcoin|eth|ethereum|sol|solana|ton|toncoin|xrp|ripple|doge|dogecoin|bnb|usdt|usdc|ada|cardano|ltc|litecoin)\s*(?:to|in|/|-)\s*"
            r"(usd|eur|inr|gbp|jpy|cad|aud|chf|cny|sgd|hkd|aed|sar|krw|brl|mxn|zar|rub|try|nzd|"
            r"dollars?|euros?|rupees?|pounds?|yen)\b",
            low,
        )
        if crypto_pair:
            coin_tok = crypto_pair.group(1)
            for alias, (cg_id, sym, label) in _CRYPTO_TOKENS.items():
                if alias == coin_tok:
                    return {"kind": "crypto", "coingecko_id": cg_id, "symbol": sym, "label": f"{label} ({sym})"}

    # 3. Known stock / index / commodity aliases (indices also trigger on live/today cues).
    _product_consumer_cue = re.compile(
        r"\b(?:iphone|ipad|macbook|airpods|quest|model\s+[3syx]|cybertruck|roadster|rtx|gtx|geforce|radeon|"
        r"subscription|membership|plan|tier|monthly|annual|watch|ring|necklace|bracelet|chain|earring|jewelry|"
        r"laptop|phone|tablet|headset|console|gpu|card|edition|paint|color|colour|tv|monitor|speaker|headphone\w*)\b",
        re.I,
    )
    if has_market_cue or has_index_live_cue:
        for alias, (ticker, label) in sorted(_STOCK_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if alias in {"s&p 500", "s&p500", "sp500", "nasdaq", "dow jones", "nifty", "nifty 50", "sensex"} or has_market_cue:
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", low):
                    if alias in {"gold", "silver", "oil"} and not has_equity_cue and _product_consumer_cue.search(low):
                        continue
                    if alias in {"apple", "google", "amazon", "meta", "microsoft", "tesla", "nvidia", "netflix", "intel", "amd"}:
                        if not has_market_cue:
                            continue
                        if not has_equity_cue and _product_consumer_cue.search(low):
                            continue
                    return {"kind": "stock", "symbol": ticker, "label": f"{label} ({ticker})"}

    if not has_market_cue:
        return None

    # Exclude generic product/service pricing ("iPhone price", "FastAPI pricing") unless a known ticker/asset appears.
    # 2. Known crypto name/ticker (check multi-word first).
    for alias, (cg_id, sym, label) in sorted(_CRYPTO_TOKENS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", low):
            # Guard ambiguous short words like "not" / "op" / "link" / "ton" / "dot" unless uppercase or market-qualified.
            if alias in {"not", "op", "link", "dot", "near", "atom", "uni", "fil", "pol", "sei"}:
                is_upper = bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias.upper())}(?![A-Za-z0-9])", q))
                explicit_crypto = bool(re.search(r"\b(?:crypto|coin|token|market\s*cap|spot|market|trading|usd|usdt)\b", low))
                if not (is_upper or explicit_crypto):
                    continue
            if alias == "ton":
                # Disambiguate Toncoin (TON) vs metric ton commodity.
                is_commodity = bool(re.search(r"\b(?:metric\s+ton|per\s+ton|a\s+ton\s+of|coal|steel|wheat|zinc|copper|iron|freight|cargo|shipping)\b", low))
                if is_commodity:
                    continue
            return {"kind": "crypto", "coingecko_id": cg_id, "symbol": sym, "label": f"{label} ({sym})"}

    # 4. Unknown uppercase ticker in explicit price/market query ("price of PEPE", "HYPE coin price", "$AAPL").
    dollar_ticker = re.search(r"\$([A-Z]{2,6})\b", q)
    if dollar_ticker:
        sym = dollar_ticker.group(1)
        return {"kind": "crypto_or_stock", "symbol": sym, "label": sym}
    if not has_equity_cue and _product_consumer_cue.search(low):
        return None
    _ignore_upper = {
        "USD", "EUR", "INR", "GBP", "JPY", "THE", "FOR", "AND", "ARE", "NOT", "NOW", "NEW", "TOP", "ALL",
        "HOW", "WHAT", "PRICE", "COST", "TODAY", "MARKET", "STOCK", "CRYPTO", "COIN", "TOKEN", "ETF", "API", "AI",
        "RTX", "GTX", "GPU", "CPU", "RAM", "SSD", "HDD", "USB", "OLED", "LCD", "LED", "HDMI", "TV", "PC", "PS",
        "PRO", "MAX", "AIR", "MINI", "PLUS", "ULTRA", "ISO", "CVE", "WH", "WF", "XM", "HDR", "FPS",
    }
    upper_candidates = [
        tok for tok in re.findall(r"(?<![A-Za-z0-9-])([A-Z]{2,6})(?![A-Za-z0-9-])", q)
        if tok not in _ignore_upper
    ]
    if upper_candidates:
        sym = upper_candidates[0]
        return {"kind": "crypto_or_stock", "symbol": sym, "label": sym}

    return None


def detect_news_section(query: str) -> str:
    """Map a news query to its most relevant BBC/Google News/Publisher section."""
    q = query or ""
    if detect_sports_team(q) is not None or re.search(
        r"\b(?:football|soccer|la\s*liga|laliga|premier\s+league|epl|serie\s+a|bundesliga|"
        r"ligue\s+1|champions\s+league|ucl|europa\s+league|copa\s+del\s+rey|fa\s+cup|"
        r"fixture|fixtures|kick\s*off|transfer|transfers|striker|lineup|lineups)\b",
        q, re.I,
    ):
        return "football"
    market = detect_market_query(q)
    if market is not None and market["kind"] in {"crypto", "crypto_or_stock"}:
        return "crypto"
    if market is not None or re.search(
        r"\b(?:business|finance|markets?|stocks?|shares?|economy|economic|crypto|bitcoin|"
        r"toncoin|ethereum|solana|nasdaq|s&p|nifty|sensex|forex|exchange\s+rate)\b",
        q, re.I,
    ):
        return "business"
    if re.search(r"\b(?:tech|technology|software|ai|chips?|semiconductors?|cybersecurity|startups?|gadgets?)\b", q, re.I):
        return "technology"
    if re.search(r"\bindia\b|\bdelhi\b|\bmumbai\b|\bbengaluru\b|\bbangalore\b|\bchennai\b|\bkolkata\b", q, re.I):
        return "india"
    if re.search(r"\b(?:asia|china|japan|pakistan|bangladesh|korea)\b", q, re.I):
        return "asia"
    if re.search(r"\b(?:uk|britain|british|london)\b", q, re.I):
        return "uk"
    if re.search(r"\b(?:us|usa|america|american|washington|congress)\b", q, re.I):
        return "us"
    if re.search(r"\b(?:cricket|ipl|test\s+match|odi|t20)\b", q, re.I):
        return "cricket"
    if re.search(r"\b(?:sport|sports|nba|nfl|nhl|mlb|f1|formula\s*1|tennis|golf)\b", q, re.I):
        return "sport"
    if re.search(r"\b(?:science|space|nasa|climate|physics|medicine|health)\b", q, re.I):
        return "science"
    return "world"


def detect_sports_league(query: str) -> tuple[str, str, str, str] | None:
    """Return (label, sport, code, standings_url) for supported leagues."""
    for pattern, label, sport, code, url in _SPORTS_LEAGUES:
        if pattern.search(query or ""):
            return label, sport, code, url
    return None


@dataclass(frozen=True)
class PageSection:
    heading: str
    text: str
    is_table: bool = False
    is_faq: bool = False
    is_code: bool = False


@dataclass(frozen=True)
class Figure:
    url: str
    caption: str


@dataclass(frozen=True)
class CrawledPage:
    url: str
    title: str = ""
    description: str = ""
    published_at: datetime | None = None
    modified_at: datetime | None = None
    site_name: str = ""
    author: str = ""
    text: str = ""
    sections: tuple[PageSection, ...] = ()
    tables: tuple[str, ...] = ()
    faqs: tuple[tuple[str, str], ...] = ()
    facts: tuple[str, ...] = ()
    word_count: int = 0
    quality_score: float = 0.0
    blocked: bool = False
    links: tuple[tuple[str, str], ...] = ()
    canonical_url: str = ""
    meta_refresh: str = ""
    source_adapter: str = ""
    truncated: bool = False
    figures: tuple[Figure, ...] = ()


@dataclass(frozen=True)
class DocumentResult:
    """Unified typed retrieval result across local crawler, Reddit, PDF, and Rasp readers."""

    requested_url: str
    final_url: str = ""
    canonical_url: str = ""
    reader: str = ""
    status: str = "inaccessible"  # full|partial|metadata_only|inaccessible|transient_error|not_found|removed|deleted|restricted|rate_limited|auth_error|timeout|unsupported|encrypted|scanned|unconfigured
    title: str = ""
    author: str = ""
    published_at: datetime | None = None
    modified_at: datetime | None = None
    sections: tuple[PageSection, ...] = ()
    body: str = ""
    coverage: str = "none"  # full|partial|metadata_only|none
    truncated: bool = False
    failure_reason: str = ""
    content_type: str = ""
    page_count: int = 0
    comments: tuple[str, ...] = ()
    tables: tuple[str, ...] = ()
    faqs: tuple[tuple[str, str], ...] = ()
    facts: tuple[str, ...] = ()
    site_name: str = ""
    links: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class FallbackHit:
    title: str
    url: str
    content: str
    source: str
    published_at: datetime | None = None
    author: str = ""
    extra_facts: tuple[str, ...] = ()
    extra_tables: tuple[str, ...] = ()
    abstract: bool = False
    figures: tuple[Figure, ...] = ()


class _TTLCache:
    """Bounded in-memory LRU cache with TTL expiry."""

    def __init__(self, max_entries=_CACHE_MAX_ENTRIES, ttl_seconds=_CACHE_TTL_SECONDS):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, object]] = OrderedDict()

    def get(self, key: str):
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    def set(self, key: str, value, *, ttl_seconds=None):
        if key in self._store:
            self._store.move_to_end(key)
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        self._store[key] = (time.monotonic() + ttl, value)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(text or "")).strip()


def _parse_date(value) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, (int, float)):
        try:
            seconds = float(value)
            if seconds > 1e12:
                seconds /= 1000.0
            return datetime.fromtimestamp(seconds, timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw or len(raw) > 128:
        return None
    if re.fullmatch(r"\d{10}|\d{13}", raw):
        return _parse_date(float(raw))
    relative = re.fullmatch(
        r"(?:an?|\d{1,3})\s+(second|minute|hour|day|week|month|year)s?\s+ago",
        raw,
        re.IGNORECASE,
    )
    if relative:
        amount_text = re.match(r"(an?|\d+)", raw, re.I)[1].lower()
        amount = 1 if amount_text.startswith("a") else int(amount_text)
        unit = relative[1].lower()
        delta = {
            "second": timedelta(seconds=amount),
            "minute": timedelta(minutes=amount),
            "hour": timedelta(hours=amount),
            "day": timedelta(days=amount),
            "week": timedelta(weeks=amount),
            "month": timedelta(days=30 * amount),
            "year": timedelta(days=365 * amount),
        }[unit]
        return datetime.now(timezone.utc) - delta
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    try:
        parsed = parsedate_to_datetime(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError, OverflowError):
        pass
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y", "%Y/%m/%d",
                "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def is_safe_public_url(url: str, *, allow_pdf: bool = False) -> bool:
    """Syntax and literal-IP guard against non-public targets."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or parsed.username is not None or parsed.password is not None:
        return False
    if port == 0 or re.search(r"[\s\\]", url):
        return False
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False
    path = parsed.path.lower()
    skip = _SKIP_EXTENSIONS[1:] if allow_pdf else _SKIP_EXTENSIONS
    if path.endswith(skip):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "." in host
    return ip.is_global


def _photo_url(url):
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme == "http" and parts.port is None:
            scheme = "https"
            parts = parts._replace(scheme="https")
        if (scheme != "https" or parts.port not in (None, 443) or len(url) > 2000
                or not is_safe_public_url("https://" + parts.netloc)
                or re.search(r"[\s\\]", url)
                or re.search(r"(?:^|&)(?:(?:access_|api_)?token|(?:api_)?key|sig(?:nature)?|auth|expires|x-amz-\w+)=",
                             parts.query, re.I)
                or re.search(r"\.(?:svg|ico|gif|avif|bmp|tiff?|mp4|webm|mov|pdf|css|js|woff2?)(?:$)",
                             parts.path, re.I)):
            return ""
        segments = [seg.lower() for seg in parts.path.split("/") if seg]
        asset_dirs = {
            "logo", "logos", "avatar", "avatars", "icon", "icons",
            "favicon", "favicons", "sprite", "sprites", "tracking",
            "placeholder", "placeholders", "spacer",
        }
        if any(seg in asset_dirs for seg in segments[:-1]):
            return ""
        stem = segments[-1].rsplit(".", 1)[0] if segments else ""
        if stem and (
            re.fullmatch(r"(?:logos?|avatars?|icons?|favicons?|sprites?|tracking|placeholders?|spacer|blank|1x1|pixel)", stem)
            or re.fullmatch(
                r"(?:site|company|brand|header|footer|nav|app|user|author|profile|default)[-_.]?"
                r"(?:logos?|avatars?|icons?|favicons?|placeholders?)",
                stem,
            )
            or re.fullmatch(
                r"(?:logos?|avatars?|icons?|favicons?|sprites?|placeholders?|spacer|blank|1x1)[-_.]?"
                r"(?:\d+|sm|xs|mini|small|tiny|dark|light|white|black|default)",
                stem,
            )
        ):
            return ""
        if re.search(
            r"(?:^|[/_.-])(?:tracking[-_]?pixel|1x1)(?:[/_.-]|$)"
            r"|(?:^|[/_.-])(?:ad|ads|advert|cookie|promo|newsletter|subscribe|sidebar)[-_]banner(?:[/_.-]|$)",
            parts.path, re.I,
        ):
            return ""
        return parts._replace(fragment="").geturl()
    except ValueError:
        return ""


def _responsive_image(attrs):
    srcset = next((attrs.get(k) for k in ("data-srcset", "data-lazy-srcset", "data-original-srcset",
                                          "imagesrcset", "srcset")
                   if (attrs.get(k) or "").strip()), "")
    sizes = []
    # CDNs use commas inside transformation URLs. Split at candidate boundaries.
    for entry in re.split(r",\s+|(?<=\d[wx]),", srcset[:8000], maxsplit=23):
        fields = entry.split()
        if not fields or fields[0].lower().startswith("data:"):
            continue
        if re.search(r"\.(?:avif|svg|ico|gif)(?:[?#]|$)", fields[0], re.I):
            continue
        size = re.fullmatch(r"(\d{1,5}(?:\.\d{1,2})?)(w|x)", fields[-1]) if len(fields) > 1 else None
        width = float(size[1]) * (640 if size[2] == "x" else 1) if size else 800
        if width >= 120:
            sizes.append((abs(width - 1024), -width, fields[0]))
    return min(sizes)[2] if sizes else ""


_GENERIC_IMAGE_CAPTIONS = frozenset({
    "picture", "featured image", "article image", "image", "photo", "thumbnail",
    "cover", "hero", "hero image", "lead image", "banner", "untitled", "download",
    "img", "figure", "illustration",
})
_REJECT_IMAGE_CAPTIONS = frozenset({
    "ad", "ads", "advertisement", "sponsored", "logo", "site logo", "icon",
    "pixel", "avatar", "placeholder", "loading", "close", "share", "menu",
})


def _article_figure(base, src, caption, title):
    try:
        url = _photo_url(urljoin(base, src.strip())) if src else ""
    except ValueError:
        return None
    if not url:
        return None
    title = _clean_ws(title)
    caption = _clean_ws(caption)
    low = caption.lower()
    if low in _REJECT_IMAGE_CAPTIONS or re.match(r"^(?:advertisement|sponsored(?:\s+content)?|click here)\b", low):
        return None
    if (len(caption) < 6 or low in _GENERIC_IMAGE_CAPTIONS
            or re.search(r"(?i)https?://|www\.|@", caption)):
        if len(title) < 2:
            return None
        caption = "From " + title[:210]
    elif len(caption) > 350:
        caption = caption[:347].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return Figure(url, caption)


_DNS_CACHE = _TTLCache(max_entries=256, ttl_seconds=_DNS_CACHE_TTL_SECONDS)


async def _resolves_to_public_ip(url: str) -> bool:
    if not is_safe_public_url(url, allow_pdf=True):
        return False
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_global
    except ValueError:
        pass
    cached = _DNS_CACHE.get(host)
    if cached is not None:
        return bool(cached)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    loop = asyncio.get_running_loop()
    try:
        infos = await asyncio.wait_for(
            loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
            timeout=_DNS_TIMEOUT_SECONDS,
        )
    except (OSError, asyncio.TimeoutError, UnicodeError):
        return False
    if not infos:
        return False
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            return False
        try:
            address = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if not address.is_global:
            _DNS_CACHE.set(host, False)
            return False
    _DNS_CACHE.set(host, True)
    return True


def _decode_bytes(raw: bytes, header_encoding: str | None = None) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    candidates = []
    if header_encoding:
        candidates.append(header_encoding.strip())
    meta_match = _META_CHARSET.search(raw[:4096])
    if meta_match:
        try:
            candidates.append(meta_match.group(1).decode("ascii"))
        except UnicodeDecodeError:
            pass
    candidates.extend(("utf-8", "cp1252", "latin-1"))
    seen = set()
    best = None
    best_bad = None
    for enc in candidates:
        key = enc.lower()
        if not key or key in seen:
            continue
        seen.add(key)
        try:
            text = raw.decode(enc, errors="replace")
        except LookupError:
            continue
        bad = text.count("\ufffd")
        if bad == 0:
            return text
        if best is None or bad < best_bad:
            best = text
            best_bad = bad
    return best if best is not None else raw.decode("utf-8", errors="replace")


def _looks_like_text(raw: bytes) -> bool:
    if not raw:
        return False
    sample = raw[:2048]
    if b"\x00" in sample:
        return False
    printable = sum(1 for b in sample if b in (9, 10, 13) or 32 <= b <= 126 or b >= 128)
    return printable / len(sample) >= 0.85


def _extract_json_ld(raw_blocks: list[str]) -> dict:
    info = {
        "title": "",
        "description": "",
        "published_at": None,
        "modified_at": None,
        "author": "",
        "site_name": "",
        "body": "",
        "faqs": [],
        "facts": [],
        "images": [],
    }

    id_images: dict[str, tuple[str, str]] = {}
    image_refs: list[str] = []

    def _add_ld_image(value):
        src, caption = value, ""
        if isinstance(value, dict):
            ref = value.get("@id")
            src = value.get("contentUrl") or value.get("url")
            caption = value.get("caption") or value.get("description") or ""
            if not src and isinstance(ref, str):
                image_refs.append(ref)
                return
        if isinstance(src, str) and len(info["images"]) < 8:
            info["images"].append((src, caption if isinstance(caption, str) else ""))

    def visit(node):
        if isinstance(node, list):
            for item in node[:40]:
                visit(item)
            return
        if not isinstance(node, dict):
            return
        graph = node.get("@graph")
        if isinstance(graph, list):
            visit(graph)
        kind = node.get("@type")
        kinds = kind if isinstance(kind, list) else ([kind] if kind else [])
        kinds_lower = {str(k).lower() for k in kinds}
        if any(k.endswith("imageobject") for k in kinds_lower) and isinstance(node.get("@id"), str):
            src = node.get("contentUrl") or node.get("url")
            caption = node.get("caption") or node.get("description") or ""
            if isinstance(src, str):
                id_images[node["@id"]] = (src, caption if isinstance(caption, str) else "")
        if any(k.endswith(("article", "posting", "webpage", "collectionpage", "itempage",
                           "product", "recipe", "videoobject", "event", "review", "dataset",
                           "howto", "softwareapplication", "imagegallery")) for k in kinds_lower):
            for field in ("primaryImageOfPage", "image", "thumbnailUrl"):
                raw_val = node.get(field)
                if not raw_val:
                    continue
                for value in (raw_val if isinstance(raw_val, list) else [raw_val])[:6]:
                    _add_ld_image(value)

        if not info["title"] and isinstance(node.get("headline"), str):
            info["title"] = _clean_ws(node["headline"])[:240]
        if not info["description"] and isinstance(node.get("description"), str):
            info["description"] = _clean_ws(node["description"])[:600]
        if info["published_at"] is None and node.get("datePublished"):
            info["published_at"] = _parse_date(node.get("datePublished"))
        if info["modified_at"] is None and node.get("dateModified"):
            info["modified_at"] = _parse_date(node.get("dateModified"))
        if not info["body"] and isinstance(node.get("articleBody"), str):
            body = _clean_ws(node["articleBody"])
            if len(body) >= 80:
                info["body"] = body
        if not info["author"]:
            author = node.get("author")
            if isinstance(author, dict) and isinstance(author.get("name"), str):
                info["author"] = _clean_ws(author["name"])[:120]
            elif isinstance(author, list) and author:
                names = [
                    _clean_ws(a["name"])[:80]
                    for a in author[:3]
                    if isinstance(a, dict) and isinstance(a.get("name"), str)
                ]
                if names:
                    info["author"] = ", ".join(names)
            elif isinstance(author, str):
                info["author"] = _clean_ws(author)[:120]
        if not info["site_name"]:
            pub = node.get("publisher")
            if isinstance(pub, dict) and isinstance(pub.get("name"), str):
                info["site_name"] = _clean_ws(pub["name"])[:100]

        if "question" in kinds_lower:
            q = _clean_ws(str(node.get("name") or ""))
            ans = node.get("acceptedAnswer")
            a = ""
            if isinstance(ans, dict):
                a = _clean_ws(str(ans.get("text") or ""))
            if q and a:
                info["faqs"].append((q[:200], a[:500]))

        if "product" in kinds_lower or "softwareapplication" in kinds_lower:
            name = _clean_ws(str(node.get("name") or ""))
            offers = node.get("offers")
            offer = offers[0] if isinstance(offers, list) and offers else offers
            if isinstance(offer, dict):
                price = offer.get("price")
                currency = offer.get("priceCurrency") or ""
                avail = str(offer.get("availability") or "").rsplit("/", 1)[-1]
                if (name and isinstance(price, (str, float, int)) and not isinstance(price, bool)
                        and re.fullmatch(r"\d+(?:[.,]\d+)*", str(price).strip())
                        and isinstance(currency, str)):
                    fact = f"{name}: {price} {currency}".strip()
                    if avail:
                        fact += f" ({avail})"
                    info["facts"].append(fact[:160])
            rating = node.get("aggregateRating")
            if isinstance(rating, dict) and rating.get("ratingValue") is not None:
                val = rating.get("ratingValue")
                cnt = rating.get("reviewCount") or rating.get("ratingCount")
                fact = f"Rating: {val}/5"
                if cnt:
                    fact += f" ({cnt} reviews)"
                info["facts"].append(fact[:120])

        main_entity = node.get("mainEntity")
        if main_entity:
            visit(main_entity)

    def _parse_ld_block(raw: str):
        cleaned = raw.strip()
        if not cleaned or len(cleaned) > 250_000:
            return
        # Strip HTML comment wrappers sometimes placed inside script tags.
        if cleaned.startswith("<!--"):
            cleaned = re.sub(r"^<!--\s*|\s*-->$", "", cleaned).strip()
        try:
            visit(json.loads(cleaned))
            return
        except (ValueError, RecursionError):
            pass
        # Retry after stripping trailing commas before } or ].
        fixed = re.sub(r",\s*([}\]])", r"\1", cleaned)
        try:
            visit(json.loads(fixed))
            return
        except (ValueError, RecursionError):
            pass
        # Handle concatenated JSON objects in one script block.
        decoder = json.JSONDecoder()
        pos = 0
        limit = len(fixed)
        while pos < limit:
            while pos < limit and fixed[pos].isspace():
                pos += 1
            if pos >= limit:
                break
            try:
                obj, pos = decoder.raw_decode(fixed, pos)
                visit(obj)
            except (ValueError, RecursionError):
                break

    for block in raw_blocks[:12]:
        _parse_ld_block(block)
    for ref in image_refs:
        if len(info["images"]) >= 8:
            break
        resolved = id_images.get(ref)
        if resolved and resolved not in info["images"]:
            info["images"].append(resolved)
    return info


def _extract_next_data(raw_blocks: list[str] | str) -> dict:
    """Pull readable article text, title, date, and descriptions from SSR hydration JSON."""
    out = {"title": "", "description": "", "published_at": None, "body": ""}
    blocks = [raw_blocks] if isinstance(raw_blocks, str) else list(raw_blocks or [])
    if not blocks:
        return out

    paragraphs: list[str] = []
    seen: set[str] = set()
    budget = [0]

    def walk(node, depth: int = 0):
        if depth > 12 or budget[0] >= _DOCUMENT_CHARS:
            return
        if isinstance(node, list):
            for item in node[:60]:
                walk(item, depth + 1)
            return
        if not isinstance(node, dict):
            return
        for key in ("headline", "title"):
            if not out["title"] and isinstance(node.get(key), str):
                cand = _clean_ws(node[key])
                if 12 <= len(cand) <= 240:
                    out["title"] = cand
        for key in ("description", "summary", "excerpt", "dek", "standfirst"):
            if not out["description"] and isinstance(node.get(key), str):
                cand = _clean_ws(node[key])
                if 20 <= len(cand) <= 600:
                    out["description"] = cand
        if out["published_at"] is None:
            for key in ("publishedAt", "datePublished", "published_at", "pubDate", "createdAt", "firstPublished"):
                parsed = _parse_date(node.get(key))
                if parsed is not None:
                    out["published_at"] = parsed
                    break
        for key in ("articleBody", "body", "content", "text", "markdown", "lead", "paragraph"):
            val = node.get(key)
            if isinstance(val, str):
                cleaned = _clean_ws(re.sub(r"<[^>]+>", " ", val))
                if len(cleaned) >= 55 and not cleaned.startswith(("{", "[", "http", "function(", "var ")):
                    sig = cleaned.lower()[:70]
                    if sig not in seen:
                        seen.add(sig)
                        paragraphs.append(cleaned)
                        budget[0] += len(cleaned)
        for val in node.values():
            if isinstance(val, (dict, list)):
                walk(val, depth + 1)

    for raw_json in blocks[:4]:
        if not raw_json or len(raw_json) > 1_000_000:
            continue
        cleaned_raw = raw_json.strip()
        if cleaned_raw.startswith(("window.", "self.", "__")):
            eq = cleaned_raw.find("=")
            if eq >= 0:
                cleaned_raw = cleaned_raw[eq + 1:].strip().rstrip(";")
        try:
            data = json.loads(cleaned_raw)
        except (ValueError, RecursionError):
            continue
        root = data.get("props") if isinstance(data, dict) else None
        props = root.get("pageProps") if isinstance(root, dict) else None
        walk(props if isinstance(props, dict) else data)
        if budget[0] >= _DOCUMENT_CHARS:
            break
    out["body"] = "\n\n".join(paragraphs)
    return out


def _document_text(text):
    """Keep the actual conclusion when a document exceeds the direct reader's limit."""
    if len(text) <= _DOCUMENT_CHARS:
        return text, False
    gap = "\n\n[…]\n\n"
    size = (_DOCUMENT_CHARS - 2 * len(gap)) // 3
    middle = (len(text) - size) // 2
    return gap.join((text[:size], text[middle:middle + size], text[-size:])), True


def _bounded_sections(sections):
    """Keep a wider search window than the summary, even for one huge paragraph."""
    sections = tuple(dict.fromkeys(sections))
    total = sum(len(s.text) for s in sections)
    if total <= 3 * _DOCUMENT_CHARS:
        return sections
    starts = (0, (total - _DOCUMENT_CHARS) // 2, total - _DOCUMENT_CHARS)
    kept = []
    offset = 0
    for section in sections:
        end = offset + len(section.text)
        for start in starts:
            left, right = max(offset, start), min(end, start + _DOCUMENT_CHARS)
            if left < right:
                kept.append(replace(section, text=section.text[left - offset:right - offset]))
        offset = end
    return tuple(kept)


def _passages(text, size):
    """Prefer whole sentences and rows when splitting a long section."""
    start = 0
    while start + size < len(text):
        end = start + size
        lower = start + size // 2
        for delimiter in ("\n", ". ", " "):
            split = text.rfind(delimiter, lower, end)
            if split >= 0:
                end = split + 1
                break
        yield text[start:end].strip()
        start = end
    if start < len(text):
        yield text[start:].strip()


class _StructuredHTMLParser(HTMLParser):
    """Lightweight readability-inspired parser preserving headings, lists, tables, code, and links."""

    def __init__(self, *, relaxed: bool = False):
        super().__init__(convert_charrefs=True)
        self.relaxed = relaxed
        self.title = ""
        self.headline = ""
        self.meta: dict[str, str] = {}
        self.canonical_url = ""
        self.meta_refresh = ""
        self.json_ld: list[str] = []
        self.subscriber_gate = False
        self.next_data: list[str] = []
        self.time_candidates: list[str] = []
        self.sections: list[PageSection] = []
        self.tables: list[str] = []
        self.links: list[tuple[bool, str, str]] = []  # (in_main, href, anchor)
        self._in_title = False
        self._in_json_ld = False
        self._in_next_data = False
        self._in_state_script = False
        self._json_ld_buf: list[str] = []
        self._next_data_buf: list[str] = []
        self._state_script_buf: list[str] = []
        self._skip_depth = 0
        self._skip_stack: list[str] = []
        self._skip_hard: list[bool] = []
        self._in_main_depth = 0
        self._seen_main = False
        self._heading_level = 0
        self._heading_buf: list[str] = []
        self._current_heading = ""
        self._text_buf: list[str] = []
        self._list_stack: list[dict] = []
        self._in_pre = False
        self._pre_buf: list[str] = []
        self._table_rows: list[list[str]] | None = None
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None
        self._in_blockquote = False
        self._current_link_href = ""
        self._current_link_buf: list[str] = []
        self._all_sections: list[tuple[bool, PageSection]] = []
        self._photos = []
        self._meta_images: dict[str, list[list[str]]] = {}
        self._figure = None
        self._caption_parts = []
        self._picture = None
        self._picture_candidates = None
        self._caption = False
        self._preload_image = ""

    def figures(self, url, title, structured):
        images = {}
        candidates = [(src, caption) for bucket, src, caption in self._photos
                      if bucket == "main" and caption]
        candidates.extend((src, caption) for bucket, src, caption in self._photos
                          if bucket == "header_fig" and caption)
        candidates.extend(structured)
        for key in ("og:image:secure_url", "og:image", "og:image:url", "twitter:image",
                    "twitter:image:src", "image", "image_src"):
            alt_key = key.split(":")[0] + ":image:alt"
            for src, alt in self._meta_images.get(key, ()):
                candidates.append((src, alt or self.meta.get(alt_key, "")))
        candidates.extend((src, caption) for bucket, src, caption in self._photos
                          if bucket == "header_img" and caption)
        if not self._seen_main:
            candidates.extend((src, caption) for bucket, src, caption in self._photos
                              if bucket == "other" and caption)
        # Uncaptioned editorial images inside the article can lack alt text and a caption.
        # Label them by their source, never by a guessed description of the scene.
        allowed_buckets = ("main", "header_fig", "header_img") if self._seen_main else ("main", "header_fig", "header_img", "other")
        uncaptioned_added = 0
        for target_bucket in allowed_buckets:
            for bucket, src, caption in self._photos:
                if bucket == target_bucket and not caption:
                    candidates.append((src, ""))
                    uncaptioned_added += 1
                    if uncaptioned_added >= 3:
                        break
            if uncaptioned_added >= 3:
                break
        if self._preload_image:
            candidates.append((self._preload_image, ""))
        for src, caption in candidates:
            photo = _article_figure(url, src, caption, title)
            if photo:
                images.setdefault(photo.url, photo)
            if len(images) == 8:
                break
        return tuple(images.values())

    def _is_soft_header(self, tag: str, attrs_dict: dict[str, str]) -> bool:
        if self.relaxed or tag != "header" or self._in_main_depth > 0:
            return False
        if attrs_dict.get("aria-hidden") == "true" or "hidden" in attrs_dict:
            return False
        role = (attrs_dict.get("role") or "").lower()
        if role in {"navigation", "contentinfo", "complementary", "dialog", "search"}:
            return False
        marker = f"{attrs_dict.get('class', '')} {attrs_dict.get('id', '')}".strip()
        if marker and _BOILERPLATE_CLASS_ID.search(marker):
            if not re.search(r"\b(?:with|has|no|is)[-_](?:sidebar|banner|cookie|modal|nav|newsletter)\b", marker, re.I) and not re.search(r"\b(?:layout|page|main|content|article|post)[-_](?:wrapper|container|grid|body|shell|holder)\b", marker, re.I):
                return False
        return True

    def _flush_figure(self):
        if self._figure is None:
            return
        caption = _clean_ws("".join(self._caption_parts))
        for bucket, src, alt in self._figure:
            self._photos.append((bucket, src, caption or alt))
        self._figure = None
        self._caption_parts = []
        self._caption = False

    def _is_boilerplate_attr(self, tag: str, attrs_dict: dict[str, str]) -> bool:
        if attrs_dict.get("aria-hidden") == "true" or "hidden" in attrs_dict:
            return True
        if self.relaxed:
            return tag in _RELAXED_SKIP_TAGS
        if tag in _BOILERPLATE_TAGS:
            return True
        role = (attrs_dict.get("role") or "").lower()
        if role in {"navigation", "banner", "contentinfo", "complementary", "dialog", "search"}:
            return True
        if tag in _CHROME_TAGS and self._in_main_depth == 0:
            return True
        marker = f"{attrs_dict.get('class', '')} {attrs_dict.get('id', '')}".strip()
        if marker and tag not in {"article", "main", "body", "html", "section"}:
            if re.search(r"\b(?:with|has|no|is)[-_](?:sidebar|banner|cookie|modal|nav|newsletter)\b", marker, re.I):
                return False
            if re.search(r"\b(?:layout|page|main|content|article|post)[-_](?:wrapper|container|grid|body|shell|holder)\b", marker, re.I):
                return False
            if _BOILERPLATE_CLASS_ID.search(marker):
                return True
        return False

    def _flush_text(self, *, is_code: bool = False):
        if is_code:
            raw = "".join(self._pre_buf).strip("\n")
            self._pre_buf.clear()
            if raw and len(raw) >= 12:
                self._all_sections.append((
                    self._in_main_depth > 0,
                    PageSection(self._current_heading, raw[:900], is_code=True),
                ))
            return
        text = re.sub(r"[ \t]+", " ", "".join(self._text_buf))
        text = re.sub(r"\n{2,}", "\n", text).strip()
        self._text_buf.clear()
        if len(text) < 20:
            return
        self._all_sections.append((
            self._in_main_depth > 0,
            PageSection(self._current_heading, text),
        ))

    def _flush_table(self):
        rows = self._table_rows
        self._table_rows = None
        if not rows or len(rows) < 2:
            return
        max_cols = max(len(r) for r in rows)
        if not 2 <= max_cols <= 8:
            return
        normalized = []
        for row in rows[:16]:
            cells = [re.sub(r"[|\r\n]+", " ", c).strip()[:80] for c in row]
            if not any(cells):
                continue
            cells += [""] * (max_cols - len(cells))
            normalized.append(cells[:max_cols])
        if len(normalized) < 2:
            return
        header = "| " + " | ".join(normalized[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
        body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
        md = "\n".join([header, sep, *body])
        if len(md) <= 2200:
            self.tables.append(md)
            self._all_sections.append((
                self._in_main_depth > 0,
                PageSection(self._current_heading, md, is_table=True),
            ))

    def handle_starttag(self, tag: str, attrs):
        tag = tag.lower()
        attrs_dict = {k.lower(): (v if v is not None else "") for k, v in attrs}

        if tag == "meta":
            http_equiv = (attrs_dict.get("http-equiv") or "").lower()
            if http_equiv == "refresh" and not self.meta_refresh:
                match = _META_REFRESH_URL.match(attrs_dict.get("content") or "")
                if match:
                    self.meta_refresh = match.group(1).strip()
            key = (
                attrs_dict.get("property")
                or attrs_dict.get("name")
                or attrs_dict.get("itemprop")
                or ""
            ).lower()
            val = _clean_ws(attrs_dict.get("content") or "")[:600]
            if key and val:
                if key not in self.meta:
                    self.meta[key] = val
                if key in {"og:image:secure_url", "og:image", "og:image:url", "twitter:image", "twitter:image:src", "image"}:
                    items = self._meta_images.setdefault(key, [])
                    if len(items) < 6:
                        items.append([val, ""])
                elif key in {"og:image:alt", "twitter:image:alt"}:
                    prefix = key.split(":")[0]
                    for img_key in (f"{prefix}:image:secure_url", f"{prefix}:image", f"{prefix}:image:url", f"{prefix}:image:src"):
                        items = self._meta_images.get(img_key)
                        if items and not items[-1][1]:
                            items[-1][1] = val
            return

        if tag == "link":
            rel = (attrs_dict.get("rel") or "").lower().split()
            href = (attrs_dict.get("href") or "").strip()
            if "canonical" in rel and href and not self.canonical_url:
                self.canonical_url = href
            if ("image_src" in rel or attrs_dict.get("itemprop") == "image") and href:
                self.meta.setdefault("image_src", href)
                items = self._meta_images.setdefault("image_src", [])
                if len(items) < 6:
                    items.append([href, ""])
            if ("preload" in rel and (attrs_dict.get("as") or "").lower() == "image"
                    and not self._preload_image):
                stype = (attrs_dict.get("type") or "").partition(";")[0].strip().lower()
                if stype in {"", "image/jpeg", "image/jpg", "image/png", "image/webp"}:
                    self._preload_image = _responsive_image(attrs_dict) or href
            return

        if tag == "script":
            stype = (attrs_dict.get("type") or "").lower()
            sid = (attrs_dict.get("id") or "").lower()
            if "ld+json" in stype:
                self._in_json_ld = True
                self._json_ld_buf.clear()
                return
            if sid in {"__next_data__", "__nuxt_data__", "__initial_state__", "gatsby-chunk-mapping"}:
                self._in_next_data = True
                self._next_data_buf.clear()
                return
            if not stype or "javascript" in stype:
                self._in_state_script = True
                self._state_script_buf.clear()
                return
            self._skip_depth += 1
            self._skip_stack.append(tag)
            self._skip_hard.append(True)
            return

        if tag == "title" and not self.title:
            self._in_title = True
            return

        in_soft_header = self._skip_depth > 0 and bool(self._skip_hard) and not self._skip_hard[-1]
        if self._skip_depth > 0:
            hard = (self._skip_hard[-1] if self._skip_hard else True) or self._is_boilerplate_attr(tag, attrs_dict)
            if tag not in _VOID_TAGS:
                self._skip_depth += 1
                self._skip_stack.append(tag)
                self._skip_hard.append(hard)
            if not in_soft_header or hard or tag not in {"picture", "source", "figure", "figcaption", "img"}:
                return
        elif self._is_boilerplate_attr(tag, attrs_dict):
            if tag not in _VOID_TAGS:
                self._skip_depth += 1
                self._skip_stack.append(tag)
                self._skip_hard.append(not self._is_soft_header(tag, attrs_dict))
            return

        if tag in {"article", "main"} or attrs_dict.get("role", "").lower() == "main":
            self._seen_main = True
            self._in_main_depth += 1

        if tag == "picture":
            self._picture = ""
            self._picture_candidates = []
        elif tag == "source" and self._picture_candidates is not None:
            stype = (attrs_dict.get("type") or "").partition(";")[0].strip().lower()
            if stype in {"", "image/webp", "image/jpeg", "image/jpg", "image/png"}:
                candidate = _responsive_image(attrs_dict)
                if candidate:
                    media = (attrs_dict.get("media") or "").lower()
                    # Prefer desktop/unconstrained sources over narrow mobile crops.
                    narrow = 1 if re.search(r"max-width\s*:\s*(?:[1-5]?\d{2}|6[0-3]\d)px", media) else 0
                    self._picture_candidates.append((narrow, len(self._picture_candidates), candidate))
                    self._picture = min(self._picture_candidates)[2]
        elif tag == "figure":
            self._flush_figure()
            self._figure = []
            self._caption_parts = []
            self._caption = False
        elif tag == "figcaption" and self._figure is not None:
            self._caption = True
        elif tag == "img" and len(self._photos) < 40:
            img_marker = f"{attrs_dict.get('class', '')} {attrs_dict.get('id', '')}"
            if re.search(r"\b(?:placeholder|lqip|blur(?:red)?|lazy[-_]?placeholder)\b", img_marker, re.I):
                return
            raw_candidates = (
                _responsive_image(attrs_dict),
                self._picture or "",
                attrs_dict.get("data-src", ""),
                attrs_dict.get("data-original", ""),
                attrs_dict.get("data-lazy-src", ""),
                attrs_dict.get("data-hi-res-src", ""),
                attrs_dict.get("data-full-url", ""),
                attrs_dict.get("data-full-src", ""),
                attrs_dict.get("data-large_image", ""),
                attrs_dict.get("data-echo", ""),
                attrs_dict.get("data-url", ""),
                attrs_dict.get("data-image-src", ""),
                attrs_dict.get("data-actualsrc", ""),
                attrs_dict.get("src", ""),
            )
            src = next((c.strip() for c in raw_candidates
                        if c and c.strip() and not c.strip().lower().startswith("data:")), "")
            if not src or any(
                    re.fullmatch(r"\d{1,2}(?:px)?", attrs_dict.get(dim, "").strip(), re.I)
                    for dim in ("width", "height")):
                return
            alt = attrs_dict.get("alt") or attrs_dict.get("title") or ""
            if self._in_main_depth > 0:
                bucket = "main"
            elif in_soft_header:
                bucket = "header_fig" if self._figure is not None else "header_img"
            else:
                bucket = "other"
            image = (bucket, src, alt)
            if self._figure is not None:
                if len(self._figure) < 8:
                    self._figure.append(image)
            else:
                self._photos.append(image)
            return

        if tag == "time" and attrs_dict.get("datetime"):
            value = attrs_dict["datetime"]
            role = (attrs_dict.get("itemprop") or "").lower()
            if role in {"datepublished", "datemodified"}:
                self.meta.setdefault(role, value)
            elif not role and len(self.time_candidates) < 6:
                self.time_candidates.append(value)

        if tag == "a":
            href = (attrs_dict.get("href") or "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
                self._current_link_href = href
                self._current_link_buf.clear()

        if tag == "pre":
            self._flush_text()
            self._in_pre = True
            self._pre_buf.clear()
            return

        if tag == "table" and self._table_rows is None:
            self._flush_text()
            self._table_rows = []
            return
        if self._table_rows is not None:
            if tag == "tr":
                self._current_row = []
                return
            if tag in {"td", "th"} and self._current_row is not None:
                self._current_cell = []
                return

        if tag in _HEADING_TAGS:
            self._flush_text()
            self._heading_level = _HEADING_TAGS[tag]
            self._heading_buf.clear()
            return

        if tag in {"ul", "ol"}:
            self._list_stack.append({"ordered": tag == "ol", "count": 0})
            return
        if tag == "li":
            if self._text_buf and not self._text_buf[-1].endswith("\n"):
                self._text_buf.append("\n")
            if self._list_stack and self._list_stack[-1]["ordered"]:
                self._list_stack[-1]["count"] += 1
                self._text_buf.append(f"{self._list_stack[-1]['count']}. ")
            else:
                self._text_buf.append("- ")
            return

        if tag == "dt":
            if self._text_buf and not self._text_buf[-1].endswith("\n"):
                self._text_buf.append("\n")
            self._text_buf.append("**")
            return
        if tag == "dd":
            self._text_buf.append(": ")
            return
        if tag == "blockquote":
            self._in_blockquote = True
            if self._text_buf and not self._text_buf[-1].endswith("\n"):
                self._text_buf.append("\n")
            self._text_buf.append("> ")
            return

        if tag in _BLOCK_BREAK_TAGS and self._text_buf and not self._text_buf[-1].endswith("\n"):
            self._text_buf.append("\n")

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if tag == "script" and self._in_json_ld:
            self._in_json_ld = False
            self.json_ld.append("".join(self._json_ld_buf))
            self._json_ld_buf.clear()
            return
        if tag == "script" and self._in_next_data:
            self._in_next_data = False
            self.next_data.append("".join(self._next_data_buf))
            self._next_data_buf.clear()
            return
        if tag == "script" and self._in_state_script:
            self._in_state_script = False
            raw_js = "".join(self._state_script_buf)
            self._state_script_buf.clear()
            if raw_js and len(raw_js) <= 600_000:
                if any(
                    tok in raw_js[:400]
                    for tok in ("__INITIAL_STATE__", "__PRELOADED_STATE__", "__NEXT_DATA__", "__NUXT__")
                ):
                    self.next_data.append(raw_js)
            return
        if tag == "title" and self._in_title:
            self._in_title = False
            return
        if self._skip_depth > 0:
            if not self._skip_stack:
                self._skip_depth = 0
                self._skip_hard.clear()
                return
            if tag == self._skip_stack[-1]:
                was_soft = bool(self._skip_hard) and not self._skip_hard[-1]
                self._skip_stack.pop()
                if self._skip_hard:
                    self._skip_hard.pop()
                self._skip_depth = len(self._skip_stack)
                if was_soft:
                    if tag == "picture":
                        self._picture = None
                        self._picture_candidates = None
                    elif tag == "figcaption":
                        self._caption = False
                    elif tag == "figure":
                        self._flush_figure()
                return
            # Unwind up to 3 unclosed child tags inside a skipped block.
            for back in range(1, min(4, len(self._skip_stack)) + 1):
                if self._skip_stack[-back] == tag:
                    unwound = self._skip_stack[-back:]
                    del self._skip_stack[-back:]
                    del self._skip_hard[-back:]
                    self._skip_depth = len(self._skip_stack)
                    if "figcaption" in unwound:
                        self._caption = False
                    if "figure" in unwound:
                        self._flush_figure()
                    return
            # Ignore stray unmatched closing tags instead of corrupting skip depth.
            return

        if tag == "picture":
            self._picture = None
            self._picture_candidates = None
        if tag == "figcaption":
            self._caption = False
        if tag == "figure" and self._figure is not None:
            self._flush_figure()

        if tag == "a" and self._current_link_href:
            anchor = _clean_ws("".join(self._current_link_buf))[:140]
            href = self._current_link_href
            self._current_link_href = ""
            self._current_link_buf.clear()
            if anchor and len(self.links) < 80:
                self.links.append((self._in_main_depth > 0, href, anchor))

        if tag == "pre" and self._in_pre:
            self._in_pre = False
            self._flush_text(is_code=True)
            return

        if self._table_rows is not None:
            if tag in {"td", "th"} and self._current_cell is not None:
                if self._current_row is not None:
                    self._current_row.append(_clean_ws("".join(self._current_cell)))
                self._current_cell = None
                return
            if tag == "tr" and self._current_row is not None:
                if any(self._current_row):
                    self._table_rows.append(self._current_row)
                self._current_row = None
                return
            if tag == "table":
                self._flush_table()
                return

        if tag in _HEADING_TAGS and self._heading_level:
            heading = _clean_ws("".join(self._heading_buf))[:160]
            self._heading_buf.clear()
            self._heading_level = 0
            if heading:
                self._current_heading = heading
                if tag == "h1" and self._in_main_depth and not self.headline:
                    self.headline = heading
            return

        if tag in {"ul", "ol"} and self._list_stack:
            self._list_stack.pop()
            self._flush_text()
            return

        if tag == "dt":
            self._text_buf.append("**")
            return
        if tag == "dd":
            self._text_buf.append("\n")
            return
        if tag == "blockquote":
            self._in_blockquote = False
            self._flush_text()
            return

        if tag in {"p", "section", "article", "main"}:
            self._flush_text()
        if tag in {"article", "main"} and self._in_main_depth > 0:
            self._in_main_depth -= 1

    def handle_data(self, data: str):
        if self._in_json_ld:
            self._json_ld_buf.append(data)
            return
        if self._in_next_data:
            self._next_data_buf.append(data)
            return
        if self._in_state_script:
            self._state_script_buf.append(data)
            return
        if self._in_title:
            self.title += data
            return
        if not self.subscriber_gate and len(data) >= 16 and "script" not in self._skip_stack and _SUBSCRIBER_GATE.search(data):
            self.subscriber_gate = True
        if self._skip_depth > 0:
            if self._caption and self._figure is not None and self._skip_hard and not self._skip_hard[-1]:
                self._caption_parts.append(data)
            return
        if self._caption and self._figure is not None:
            self._caption_parts.append(data)
        if self._current_link_href:
            self._current_link_buf.append(data)
        if self._in_pre:
            self._pre_buf.append(data)
            return
        if self._current_cell is not None:
            self._current_cell.append(data)
            return
        if self._heading_level:
            self._heading_buf.append(data)
            return
        cleaned = (
            _WS_RUN_RE.sub(" ", data)
            if ("\n" in data or "\t" in data or "\r" in data or "  " in data)
            else data
        )
        if cleaned.strip():
            self._text_buf.append(cleaned)
        elif cleaned and self._text_buf and not self._text_buf[-1].endswith((" ", "\n")):
            self._text_buf.append(" ")

    def finish(self):
        if self._table_rows is not None:
            self._flush_table()
        if self._in_pre:
            self._flush_text(is_code=True)
        self._flush_text()
        all_sections = [s for _, s in self._all_sections]
        main_sections = [s for in_main, s in self._all_sections if in_main]
        # Prefer <main>/<article> sections only when they hold a real share of the page.
        main_words = sum(len(s.text.split()) for s in main_sections)
        total_words = sum(len(s.text.split()) for s in all_sections)
        if self._seen_main and main_words >= 60 and main_words >= total_words * 0.35:
            self.sections = tuple(main_sections)
        else:
            self.sections = tuple(all_sections)


def _extract_facts_from_text(text: str, limit: int = 8) -> tuple[str, ...]:
    facts = []
    seen = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = sentence.strip()
        if not 25 <= len(s) <= 220:
            continue
        if _NUMBER_RE.search(s):
            norm = s.lower()[:80]
            if norm not in seen:
                seen.add(norm)
                facts.append(s)
        if len(facts) >= limit:
            break
    return tuple(facts)


def _normalize_extracted_links(
    raw_links: list[tuple[bool, str, str]],
    base_url: str,
    *,
    limit: int = 60,
) -> tuple[tuple[str, str], ...]:
    """Filter, resolve, and deduplicate discovered outbound/internal links."""
    from services.planner import canonicalize_url
    base_norm = canonicalize_url(base_url)
    in_main = [item for item in raw_links if item[0]]
    source = in_main if len(in_main) >= 3 else raw_links
    out: list[tuple[str, str]] = []
    seen: set[str] = {base_norm}
    for _, href, anchor in source:
        clean_anchor = _clean_ws(anchor)[:120]
        if len(clean_anchor) < 4 or (_GENERIC_ANCHOR.match(clean_anchor) and not
                                    re.fullmatch(r"next(?: page)?\s*[>›»]?|page \d+", clean_anchor, re.I)):
            continue
        try:
            abs_url = urljoin(base_url, href).split("#", 1)[0].strip()
        except ValueError:
            continue
        if not is_safe_public_url(abs_url):
            continue
        parsed = urlsplit(abs_url)
        if _SKIP_LINK_PATH.search(parsed.path):
            continue
        norm = canonicalize_url(abs_url)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append((abs_url, clean_anchor))
        if len(out) >= limit:
            break
    return tuple(out)


_WS_RUN_RE = re.compile(r"\s+")
_SUBSCRIBER_GATE = re.compile(
    r"\b(?:subscribe|sign in|log in|register|become a member) (?:now )?to "
    r"(?:continue reading|(?:keep|finish) reading|(?:unlock|read|access|view) (?:the |this )?(?:full |entire )?(?:article|story|post|report))\b"
    r"|\b(?:this (?:article|story|post) is (?:only )?(?:for|available to) (?:paid )?subscribers|"
    r"you['’]ve reached your (?:free )?article limit)\b", re.I,
)


def _build_html_page(raw_text: str, url: str, *, relaxed: bool = False) -> CrawledPage:
    parser = _StructuredHTMLParser(relaxed=relaxed)
    try:
        parser.feed(raw_text)
        parser.close()
    except Exception:
        pass
    parser.finish()

    # Never fill in subscriber text from articleBody, application state or
    # hidden markup. Only the publisher's public preview is usable here.
    if (parser.subscriber_gate
            or any(re.search(r'"isAccessibleForFree"\s*:\s*"?false\b', block, re.I)
            for block in parser.json_ld)
            or parser.meta.get("isaccessibleforfree", "").lower() == "false"
            or _SUBSCRIBER_GATE.search(_clean_ws(" ".join(s.text for s in parser.sections)))
            or _SUBSCRIBER_GATE.search(parser.title)):
        title = (parser.meta.get("og:title") or _clean_ws(parser.title))[:240]
        preview = _clean_ws(parser.meta.get("citation_abstract") or parser.meta.get("dc.description")
                            or parser.meta.get("og:description") or parser.meta.get("description") or
                            parser.meta.get("twitter:description") or "")[:600]
        if not preview or _SUBSCRIBER_GATE.search(preview):
            return CrawledPage(url, title=title, blocked=True)
        return CrawledPage(url, title=title, description=preview, text=preview,
                           word_count=len(preview.split()), source_adapter="preview",
                           sections=(PageSection("Public preview", preview),))

    ld = _extract_json_ld(parser.json_ld)
    next_info = (
        _extract_next_data(parser.next_data)
        if parser.next_data
        else {"title": "", "description": "", "published_at": None, "body": ""}
    )
    title = (
        ld["title"]
        or parser.meta.get("og:title")
        or parser.meta.get("twitter:title")
        or parser.meta.get("citation_title")
        or parser.meta.get("dc.title")
        or next_info["title"]
        or _clean_ws(parser.title)
        or parser.headline
    )[:240]
    description = (
        ld["description"]
        or parser.meta.get("citation_abstract")
        or parser.meta.get("dc.description")
        or parser.meta.get("dcterms.abstract")
        or parser.meta.get("og:description")
        or parser.meta.get("description")
        or parser.meta.get("twitter:description")
        or next_info["description"]
        or ""
    )[:600]
    published_at = (
        ld["published_at"]
        or _parse_date(parser.meta.get("article:published_time"))
        or _parse_date(parser.meta.get("publish-date"))
        or _parse_date(parser.meta.get("pubdate"))
        or _parse_date(parser.meta.get("date"))
        or _parse_date(parser.meta.get("datepublished"))
        or _parse_date(parser.meta.get("parsely-pub-date"))
        or _parse_date(parser.meta.get("sailthru.date"))
        or _parse_date(parser.meta.get("citation_publication_date"))
        or _parse_date(parser.meta.get("citation_date"))
        or _parse_date(parser.meta.get("dc.date.issued"))
        or _parse_date(parser.meta.get("dc.date.created"))
        or _parse_date(parser.meta.get("dc.date"))
        or _parse_date(parser.meta.get("dcterms.created"))
        or next_info["published_at"]
    )
    if published_at is None:
        for candidate in parser.time_candidates[:6]:
            parsed = _parse_date(candidate)
            if parsed is not None:
                published_at = parsed
                break
    modified_at = (
        ld["modified_at"]
        or _parse_date(parser.meta.get("article:modified_time"))
        or _parse_date(parser.meta.get("og:updated_time"))
        or _parse_date(parser.meta.get("datemodified"))
        or _parse_date(parser.meta.get("dcterms.modified"))
        or _parse_date(parser.meta.get("last-modified"))
    )
    site_name = (ld["site_name"] or parser.meta.get("og:site_name") or "")[:100]
    author = (ld["author"] or parser.meta.get("author") or parser.meta.get("citation_author")
              or parser.meta.get("dc.creator") or "")[:120]

    sections = list(parser.sections)
    # Sparse public articles often put the complete text in structured data.
    # Keep it searchable through the same document limits as visible prose.
    if sum(len(s.text) for s in sections) < 500:
        body = ld["body"] or next_info["body"]
        if body and not _SUBSCRIBER_GATE.search(body):
            sections.append(PageSection(title, body))
    if ld["faqs"]:
        for q, a in ld["faqs"][:5]:
            sections.append(PageSection(q, a, is_faq=True))

    combined_parts = []
    seen_paragraphs = set()
    seen_headings = set()
    if description:
        combined_parts.append(description)
        seen_paragraphs.add(description.casefold())
    for sec in sections:
        if sec.heading and sec.heading not in seen_headings:
            combined_parts.append(f"## {sec.heading}")
            seen_headings.add(sec.heading)
        norm_sec = sec.text.casefold()
        if norm_sec and norm_sec in seen_paragraphs:
            continue
        if norm_sec:
            seen_paragraphs.add(norm_sec)
        combined_parts.append(sec.text)

    full_text, truncated = _document_text("\n\n".join(combined_parts))
    word_count = len(full_text.split())

    facts = list(ld["facts"][:6])
    facts.extend(_extract_facts_from_text(full_text, limit=max(0, 8 - len(facts))))

    quality = min(3.0, word_count / 200.0)
    if parser.tables:
        quality += 0.6
    if ld["faqs"]:
        quality += 0.4
    if published_at:
        quality += 0.3
    if word_count < 25 and not parser.tables and not ld["faqs"]:
        quality *= 0.3

    canonical = ""
    if parser.canonical_url:
        try:
            cand = urljoin(url, parser.canonical_url).split("#", 1)[0].strip()
            if is_safe_public_url(cand) and urlsplit(cand).hostname == urlsplit(url).hostname:
                canonical = cand
        except ValueError:
            pass
    meta_refresh = ""
    if parser.meta_refresh:
        try:
            cand = urljoin(url, parser.meta_refresh).strip()
            if is_safe_public_url(cand):
                meta_refresh = cand
        except ValueError:
            pass

    links = _normalize_extracted_links(parser.links, canonical or url)
    # Mark blocked only when challenge text actually dominates the page (avoids false
    # positives on legitimate articles discussing Cloudflare or bot detection).
    raw_sample = raw_text[:5000]
    title_blocked = bool(_BLOCK_TITLE_PATTERNS.search(parser.title or ""))
    pattern_blocked = bool(_BLOCK_PAGE_PATTERNS.search(raw_sample))
    is_blocked = (
        (title_blocked and word_count < 120 and not parser.tables and not ld["faqs"])
        or (pattern_blocked and word_count < 35 and not parser.tables and not ld["faqs"] and len(raw_text) < 40_000)
    )
    # A short product page can carry a complete offer in its structured data.
    # Check the original page for access challenges before adding any metadata.
    adapter = ""
    if word_count < 15 and not is_blocked:
        offers = [fact for fact in ld["facts"][:6] if re.search(r": \d[\d.,]* [A-Z]{3}\b", fact)]
        if offers:
            adapter = "jsonld"
            full_text = "\n".join([full_text, *offers]).strip()
            word_count = len(full_text.split())

    return CrawledPage(
        url=url,
        title=title,
        description=description,
        published_at=published_at,
        modified_at=modified_at,
        site_name=site_name,
        author=author,
        text=full_text,
        sections=_bounded_sections(sections),
        tables=tuple(parser.tables[:3]),
        faqs=tuple(ld["faqs"][:5]),
        facts=tuple(facts[:8]),
        word_count=word_count,
        quality_score=quality,
        blocked=is_blocked,
        figures=() if is_blocked else parser.figures(url, title, ld["images"]),
        links=links,
        canonical_url=canonical,
        meta_refresh=meta_refresh,
        source_adapter=adapter,
        truncated=truncated,
    )


def extract_page_content(raw_text: str, url: str, content_type: str = "text/html") -> CrawledPage:
    """Convert raw HTML/JSON/text response into a structured CrawledPage."""
    ctype = (content_type or "").lower()
    if not raw_text or not raw_text.strip():
        return CrawledPage(url=url)

    sample = raw_text[:4000]
    # Fast-path JSON/XML/Markdown before HTML parsing.

    if "json" in ctype or raw_text.lstrip().startswith(("{", "[")):
        try:
            data = json.loads(raw_text)
        except (ValueError, RecursionError):
            data = None
        if isinstance(data, (dict, list)):
            if isinstance(data, dict):
                title = _clean_ws(str(data.get("title") or data.get("name") or ""))[:240]
                desc = _clean_ws(str(data.get("description") or data.get("summary") or ""))[:600]
                body = data.get("content") or data.get("body") or data.get("extract") or ""
                if isinstance(body, list):
                    body = "\n".join(_clean_ws(str(p)) for p in body[:40] if p)
                elif not isinstance(body, str) or not body.strip():
                    body = json.dumps(data, ensure_ascii=False, indent=2)
                pub = _parse_date(
                    data.get("published_at") or data.get("datePublished") or data.get("date")
                )
            else:
                title, desc, pub = "", "", None
                body = json.dumps(data[:40], ensure_ascii=False, indent=2)
            text, truncated = _document_text((f"{desc}\n{body}" if desc else str(body)).strip())
            if isinstance(data, list) and len(data) > 40:
                truncated = True
            sections = (PageSection(title, text),) if text else ()
            wc = len(re.findall(r"\S+", text))
            return CrawledPage(
                url=url,
                title=title,
                description=desc,
                published_at=pub,
                text=text,
                source_adapter="json",
                truncated=truncated,
                sections=sections,
                facts=_extract_facts_from_text(text),
                word_count=wc,
                quality_score=min(3.0, wc / 120.0),
            )

    if ("xhtml" not in ctype and "html" not in ctype
            and ("xml" in ctype or "rss" in ctype or "atom" in ctype
                 or raw_text.lstrip().startswith(("<?xml", "<rss", "<feed")))
            and not re.search(r"<\s*html\b", sample, re.I)):
        try:
            root = ET.fromstring(raw_text)
        except ET.ParseError:
            root = None
        if root is not None:
            items = root.findall(".//item")
            if not items:
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                items = root.findall("atom:entry", ns)
                feed_title = _clean_ws(root.findtext("atom:title", "", ns))[:240]
                sections = []
                pub = None
                for entry in items[:15]:
                    t = _clean_ws(entry.findtext("atom:title", "", ns))
                    s = _clean_ws(entry.findtext("atom:summary", "", ns) or entry.findtext("atom:content", "", ns))
                    if pub is None:
                        pub = _parse_date(entry.findtext("atom:published", "", ns) or entry.findtext("atom:updated", "", ns))
                    if t or s:
                        sections.append(PageSection(t[:160], s[:1000] or t))
            else:
                feed_title = _clean_ws(root.findtext(".//channel/title", ""))[:240]
                sections = []
                pub = None
                for item in items[:15]:
                    t = _clean_ws(item.findtext("title", ""))
                    s = _clean_ws(item.findtext("description", ""))
                    if pub is None:
                        pub = _parse_date(item.findtext("pubDate", ""))
                    if t or s:
                        sections.append(PageSection(t[:160], s[:1000] or t))
            if sections:
                full_text = "\n\n".join(
                    f"## {s.heading}\n{s.text}" if s.heading else s.text
                    for s in sections
                )[:9000]
                wc = len(full_text.split())
                return CrawledPage(
                    url=url,
                    title=feed_title,
                    source_adapter="xml",
                    published_at=pub,
                    text=full_text,
                    sections=tuple(sections),
                    facts=_extract_facts_from_text(full_text),
                    word_count=wc,
                    quality_score=min(3.0, wc / 160.0),
                )
            if not items and root.tag.split("}")[-1] not in {"rss", "feed"}:
                text = "\n".join(f"{elem.tag.split('}')[-1]}: {_clean_ws(elem.text)}"
                                 for elem in root.iter() if elem.text and elem.text.strip())[:9000]
                if text:
                    return CrawledPage(url=url, text=text, word_count=len(text.split()),
                                       sections=(PageSection("", text),), source_adapter="xml")

    url_path = urlsplit(url).path.lower()
    if ("markdown" in ctype or url_path.endswith((".md", ".rst"))) and not re.search(r"<\s*html\b", sample, re.I):
        text, truncated = _document_text(re.sub(r"\n{3,}", "\n\n", raw_text.strip()))
        sections = []
        cur_heading = ""
        first_heading = ""
        buf = []
        for line in text.splitlines():
            h = re.match(r"^#{1,4}\s+(.+?)\s*$", line)
            if h:
                if buf:
                    body = "\n".join(buf).strip()
                    if body:
                        sections.append(PageSection(cur_heading, body))
                    buf.clear()
                cur_heading = h.group(1)[:160]
                if not first_heading:
                    first_heading = cur_heading
            else:
                buf.append(line)
        if buf:
            body = "\n".join(buf).strip()
            if body:
                sections.append(PageSection(cur_heading, body))
        wc = len(text.split())
        return CrawledPage(
            url=url,
            title=first_heading,
            text=text,
            sections=tuple(sections) or (PageSection("", text),),
            truncated=truncated,
            facts=_extract_facts_from_text(text),
            word_count=wc,
            quality_score=min(3.0, wc / 150.0),
            source_adapter="markdown",
        )

    looks_html = bool(
        re.search(
            r"^\s*(?:<!doctype\s+html|<\s*(?:html|head|body|main|article|section|header|footer|div|table|ul|ol|figure|script)\b)",
            sample,
            re.I,
        )
        or (
            "text/plain" not in ctype
            and re.search(
                r"<\s*(?:html|head|body|main|article|section|header|footer|div|p|h[1-6]|table|ul|ol|figure|script)\b",
                sample,
                re.I,
            )
        )
    )
    if "html" not in ctype and "xhtml" not in ctype and not looks_html:
        text, truncated = _document_text(re.sub(r"\n{3,}", "\n\n", raw_text.strip()))
        wc = len(text.split())
        return CrawledPage(
            url=url,
            text=text,
            sections=(PageSection("", text),) if text else (),
            truncated=truncated,
            facts=_extract_facts_from_text(text),
            word_count=wc,
            quality_score=min(2.5, wc / 180.0),
            source_adapter="text",
        )

    page = _build_html_page(raw_text, url, relaxed=False)
    if page.source_adapter == "preview":
        return page
    # If strict boilerplate stripping left almost nothing (e.g. ASP.NET <form> wrapper
    # or unusual layout class names), retry in relaxed mode and keep the richer page.
    if not page.blocked and page.word_count < 80 and not page.tables and not page.faqs and len(raw_text) > 1500:
        relaxed_page = _build_html_page(raw_text, url, relaxed=True)
        if not relaxed_page.blocked and (
            relaxed_page.word_count > page.word_count + 20
            or (relaxed_page.tables and not page.tables)
        ):
            return relaxed_page
    return page


_PDF_MAX_DECOMPRESSED_BYTES = 2_000_000
_PDF_MAX_TEXT_CHARS = 30_000
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_TEXT_OP_RE = re.compile(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj|\[(.*?)\]\s*TJ", re.DOTALL)
_PDF_PAREN_STR_RE = re.compile(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)")


def _unescape_pdf_literal(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while i < n:
        b = raw[i]
        if b == 92 and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:
                oct_digits = raw[i + 1:i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
            out.append(nxt)
            i += 2
            continue
        out.append(b)
        i += 1
    return out.decode("latin-1", errors="replace")


def extract_pdf_document(raw_bytes: bytes, url: str, *, max_chars: int = _PDF_MAX_TEXT_CHARS) -> DocumentResult:
    """Bounded text-PDF extractor keeping binary data outside the HTML decoder."""
    if not raw_bytes or not raw_bytes.lstrip().startswith(b"%PDF-"):
        return DocumentResult(
            requested_url=url,
            final_url=url,
            reader="pdf",
            status="unsupported",
            failure_reason="invalid_pdf_header",
            content_type="application/pdf",
        )
    if re.search(rb"/Encrypt\b", raw_bytes[:200_000]):
        return DocumentResult(
            requested_url=url,
            final_url=url,
            reader="pdf",
            status="encrypted",
            failure_reason="pdf_encrypted",
            content_type="application/pdf",
        )

    # Optional pypdf support when installed in the environment (never a hard dependency).
    try:
        import io as _io
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(_io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            return DocumentResult(
                requested_url=url, final_url=url, reader="pdf",
                status="encrypted", failure_reason="pdf_encrypted", content_type="application/pdf",
            )
        pages_out: list[str] = []
        sections: list[PageSection] = []
        total = 0
        truncated = False
        for idx, page in enumerate(reader.pages[:80], 1):
            txt = " ".join((page.extract_text() or "").split()).strip()
            if not txt:
                continue
            chunk = f"[Page {idx}]\n{txt}"
            if total + len(chunk) > max_chars:
                rem = max_chars - total
                if rem > 40:
                    pages_out.append(chunk[:rem].rstrip())
                    sections.append(PageSection(f"Page {idx}", txt[:max(0, rem - 12)]))
                truncated = True
                break
            pages_out.append(chunk)
            sections.append(PageSection(f"Page {idx}", txt[:2400]))
            total += len(chunk) + 2
        if pages_out:
            return DocumentResult(
                requested_url=url,
                final_url=url,
                reader="pdf",
                status="partial" if truncated else "full",
                coverage="partial" if truncated else "full",
                truncated=truncated,
                body="\n\n".join(pages_out),
                sections=tuple(sections),
                page_count=len(reader.pages),
                content_type="application/pdf",
            )
        return DocumentResult(
            requested_url=url, final_url=url, reader="pdf",
            status="scanned", failure_reason="no_text_layer",
            page_count=len(reader.pages), content_type="application/pdf",
        )
    except ImportError:
        pass
    except Exception:
        # Fall back to bounded stdlib text-stream parser for minimal or partial PDFs.
        pass

    # Stdlib bounded fallback for uncompressed and FlateDecode text streams.
    decompressed_total = 0
    page_texts: list[str] = []
    sections: list[PageSection] = []
    truncated = False
    page_num = 0
    for match in _PDF_STREAM_RE.finditer(raw_bytes):
        stream_data = match.group(1)
        header_window = raw_bytes[max(0, match.start() - 256):match.start()]
        if b"/FlateDecode" in header_window:
            try:
                decomp = zlib.decompressobj()
                stream_data = decomp.decompress(stream_data, max_length=max(1, _PDF_MAX_DECOMPRESSED_BYTES - decompressed_total))
                decompressed_total += len(stream_data)
                if decompressed_total >= _PDF_MAX_DECOMPRESSED_BYTES:
                    truncated = True
            except zlib.error:
                continue
        if b"BT" not in stream_data or b"ET" not in stream_data:
            continue
        frags: list[str] = []
        for op in _PDF_TEXT_OP_RE.finditer(stream_data):
            if op.group(1) is not None:
                frags.append(_unescape_pdf_literal(op.group(1)))
            elif op.group(2) is not None:
                for p in _PDF_PAREN_STR_RE.finditer(op.group(2)):
                    frags.append(_unescape_pdf_literal(p.group(1)))
        text = " ".join(" ".join(frags).split()).strip()
        if not text:
            continue
        page_num += 1
        chunk = f"[Page {page_num}]\n{text}"
        current_len = sum(len(x) + 2 for x in page_texts)
        if current_len + len(chunk) > max_chars:
            rem = max_chars - current_len
            if rem > 40:
                page_texts.append(chunk[:rem].rstrip())
                sections.append(PageSection(f"Page {page_num}", text[:max(0, rem - 12)]))
            truncated = True
            break
        page_texts.append(chunk)
        sections.append(PageSection(f"Page {page_num}", text[:2400]))

    if not page_texts:
        return DocumentResult(
            requested_url=url,
            final_url=url,
            reader="pdf",
            status="scanned",
            failure_reason="no_text_layer",
            content_type="application/pdf",
        )
    return DocumentResult(
        requested_url=url,
        final_url=url,
        reader="pdf",
        status="partial" if truncated else "full",
        coverage="partial" if truncated else "full",
        truncated=truncated,
        body="\n\n".join(page_texts),
        sections=tuple(sections),
        page_count=page_num,
        content_type="application/pdf",
    )


def _tokenize(text: str) -> list[str]:
    return [
        t for t in _WORD_RE.findall((text or "").lower())
        if (len(t) > 1 or t.isdigit() or not t.isascii()) and t not in _STOP_WORDS
    ]


def bm25_select_sections(
    sections: tuple[PageSection, ...],
    query: str,
    entity: str = "",
    intent: str = "general",
    *,
    max_chunks: int = 3,
    max_chars_per_chunk: int = 1100,
) -> tuple[tuple[str, str, float], ...]:
    """Select highest-signal semantic sections using BM25 + structure boosts.

    Returns tuples of (heading, text, score).
    """
    if not sections or max_chunks < 1 or max_chars_per_chunk < 1:
        return ()
    query_tokens = _tokenize(query)
    entity_tokens = set(_tokenize(entity))
    query_phrase = re.sub(r"\s+", " ", (entity or query).lower()).strip()
    if not query_tokens:
        return tuple(
            (s.heading, s.text[:max_chars_per_chunk], 1.0)
            for s in sections[:max_chunks]
        )

    # Rank the words that actually fit in each excerpt. Scoring the entire
    # section and then returning its prefix loses matches near the end.
    sections = tuple(
        sec if len(sec.text) <= max_chars_per_chunk else replace(sec, text=piece)
        for sec in sections for piece in _passages(sec.text, max_chars_per_chunk) if piece
    )
    docs = []
    df = Counter()
    for sec in sections:
        toks = _tokenize(f"{sec.heading} {sec.text}")
        docs.append(toks)
        for unique_t in set(toks):
            df[unique_t] += 1

    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    k1 = 1.4
    b = 0.72

    scored = []
    for sec, toks in zip(sections, docs):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in set(query_tokens):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * (freq * (k1 + 1.0)) / max(1e-6, denom)

        lowered = f"{sec.heading} {sec.text}".lower()
        if query_phrase and len(query_phrase) >= 4 and query_phrase in lowered:
            score += 2.0
        if entity_tokens:
            score += len(entity_tokens & set(tf)) * 0.85
        heading_tokens = set(_tokenize(sec.heading))
        if heading_tokens:
            score += len(heading_tokens & set(query_tokens)) * 0.9
        if sec.is_table and intent in {"comparison", "technical", "sports", "weather", "general"}:
            score += 1.2 if intent == "comparison" else 0.65
        if sec.is_faq:
            score += 0.9
        if sec.is_code and intent == "technical":
            score += 0.95
        if _NUMBER_RE.search(sec.text):
            score += 0.35

        scored.append((sec, score))

    scored.sort(key=lambda pair: (pair[1], len(pair[0].text)), reverse=True)
    selected = []
    seen_token_sets = []
    for sec, score in scored:
        text = sec.text.strip()
        tok_set = set(_tokenize(text))
        if tok_set and any(
            len(tok_set & prev) / max(1, len(tok_set | prev)) >= 0.78
            for prev in seen_token_sets
        ):
            continue
        seen_token_sets.append(tok_set)
        selected.append((sec.heading, text, score))
        if len(selected) >= max_chunks:
            break
    return tuple(selected)


_QUERY_CONVERSATIONAL_PREFIX = re.compile(
    r"^(?:(?:(?:hey|hi|yo|ok(?:ay)?|alright|bro|bruh|dude|pls|plz|please)[,\s]+)|(?:man,\s+))*"
    r"(?:(?:can|could|would)\s+you\s+(?:please\s+)?"
    r"(?:tell\s+me|find(?:\s+me)?|check|look\s+up|search(?:\s+(?:the\s+web|online))?(?:\s+for)?|"
    r"get(?:\s+me)?|fetch(?:\s+me)?|grab(?:\s+me)?|bring(?:\s+me)?|pull\s+up|"
    r"give\s+me|gimme|show\s+me|summarize|explain)\s+|"
    r"(?:get|fetch|grab|bring|send)\s+me\s+|pull\s+up\s+)?",
    re.IGNORECASE,
)
_QUERY_QUESTION_PREFIX = re.compile(
    r"^(?:what(?:'s|’s|\s+is|\s+are)|who(?:'s|’s|\s+is|\s+are)|when(?:'s|’s|\s+is|\s+does)|"
    r"where(?:'s|’s|\s+is|\s+are)|how\s+much\s+(?:is|does)|"
    r"(?:(?:do|did)\s+you\s+(?:have|got|know)|have\s+you\s+(?:got|seen)|you\s+(?:got|have|know))\s+"
    r"(?:(?:any\s+)?(?:info(?:rmation)?|news|updates?|details?)\s+(?:on|about|for|regarding)\s+|(?:the|a|an)\s+)?|"
    r"tell\s+me\s+(?:about|the)|give\s+me\s+(?:a\s+|the\s+)?|gimme\s+(?:a\s+|the\s+)?|"
    r"(?:check\s+)?reddit\s+(?:for|about|on)\s+|"
    r"what\s+people\s+are\s+saying\s+about\s+|"
    r"summarize\s+(?:me\s+)?(?:the\s+|a\s+)?|"
    r"do\s+(?:a\s+|some\s+)?(?:deep\s+)?research\s+(?:on|into|about)\s+|"
    r"any\s+(?:big|major|good|new|recent|latest)?\s*(?:news|updates?)\s+(?:related\s+to|about|on|regarding|for)\s+|"
    r"any\s+(?:big|major|good|new)\s+)",
    re.IGNORECASE,
)
_QUERY_TRAILING_REQUEST = re.compile(
    r"(?:"
    r"[,.;!?]*\s+(?:and\s+)?(?:please\s+|pls\s+|plz\s+|just\s+)?"
    r"(?:gimme|give\s+me|show\s+me|tell\s+me|send\s+me|write\s+me)"
    r"(?:\s+(?:a|an|the))?(?:\s+(?:quick|short|brief|full|detailed|nice|good|simple))?"
    r"(?:\s+(?:summary|recap|roundup|overview|details?|tldr|tl;?dr|breakdown|answer|list|update|updates|comparison))*"
    r"|"
    r"[,.;!?]*\s+(?:and\s+)?(?:tell|show)\s+me\s+which\s+(?:one\s+)?i\s+should\s+(?:pick|choose|use|buy)"
    r"|"
    r"[,.;!?]*\s+(?:and\s+)?(?:please\s+|just\s+)?(?:summarize|recap|explain(?:\s+it)?)"
    r"(?:\s+(?:nicely|simply|briefly|shortly|clearly|in\s+detail|for\s+me))*"
    r"|"
    # Leading/trailing casual vocatives ("what's the news today gng" -> "what's the news today").
    # Do not drop words like "man" or "twin" globally because they appear in entity names ("Man United", "Twin Peaks").
    r"[,.;!?]*\s+(?:gng|gang|bruh|brah|fam|dawg|blud|cuh|homie|bestie|mate|bhai|yaar|dost|fr|ngl|tbh|icl|smh|lol|lmao|lmfao|deadass|lowkey|highkey)"
    r"|"
    r"[,.;!?]*\s+(?:in\s+detail|with\s+details|for\s+me|right\s+now|rn|please|pls|plz|bro|dude|thanks?)"
    r")+$",
    re.IGNORECASE,
)
_CASUAL_VOCATIVES = frozenset({
    "bro", "bruh", "brah", "dude", "fam", "gng", "gang", "dawg", "blud",
    "cuh", "homie", "bestie", "mate", "bhai", "yaar", "dost", "bossman",
    "pls", "plz", "please", "thanks", "thx", "ty", "lol", "lmao", "lmfao", "rofl",
    "ngl", "tbh", "icl", "smh", "idk", "imo", "imho", "btw", "rn",
    "deadass", "lowkey", "highkey",
})
_QUERY_FILLER_WORDS = frozenset({
    "most", "very", "really", "actually", "basically", "pretty", "super",
    "big", "huge", "major", "nice", "nicely", "simply", "clearly", "quick",
    "short", "brief", "bro", "dude", "hey", "yo", "pls", "plz", "please",
    "just", "gimme", "gonna", "wanna", "roundup", "recap", "overview",
    "summary", "summarize", "tldr", "rn", "reddit", "people", "saying",
    "anything", "something", "stuff", "things", "good", "kindly", "btw",
    "related", "regarding", "concerning",
}) | _CASUAL_VOCATIVES
_NEWS_SECTION_QUERY = {
    "world": "top world news today",
    "news": "top world news today",
    "technology": "latest technology news today",
    "business": "latest business news today",
    "crypto": "latest crypto news today",
    "science": "latest science news today",
    "india": "latest India news today",
    "asia": "latest Asia news today",
    "uk": "latest UK news today",
    "us": "latest US news today",
    "sport": "latest sports news today",
    "football": "latest football news today",
    "cricket": "latest cricket news today",
}
_GENERIC_NEWS_TOKENS = frozenset({
    "news", "headline", "headlines", "story", "stories", "daily", "feed",
    "latest", "most", "very", "today", "todays",
    "day", "current", "currently", "recent", "recently", "breaking", "top",
    "this", "morning", "biggest", "main", "single", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten",
    "big", "major", "update", "updates", "world", "global", "international",
    "globe", "around", "across", "roundup", "recap", "summary", "summarize",
    "overview", "gimme", "give", "tell", "show", "get", "fetch", "grab",
    "bring", "pull", "up", "send", "me", "some", "any", "the",
    "a", "an", "of", "in", "on", "for", "and", "what", "whats", "is", "are",
    "happening", "happened", "going", "good", "new", "right", "now", "please",
    "quick", "short", "brief", "tech", "technology", "business", "crypto",
    "science", "sport", "sports", "india", "uk", "us", "usa", "asia", "football", "cricket",
    "can", "could", "would", "you", "pls", "plz", "hey", "yo", "bro", "just",
}) | _CASUAL_VOCATIVES


def condense_search_query(
    query: str,
    entity: str = "",
    *,
    intent: str = "",
    categories: str = "",
) -> str:
    """Turn a verbose conversational prompt into a crisp, high-signal search query."""
    raw = re.sub(r"\s+", " ", (query or "").strip())
    if not raw:
        return (entity or "").strip()

    # Keep direct URLs intact.
    if re.fullmatch(r"https?://\S+", raw):
        return raw

    # Smart fast-path for generic headline/roundup news requests.
    is_news_like = (
        categories == "news"
        or intent == "news"
        or bool(re.search(r"\b(?:news|headlines?)\b", raw, re.IGNORECASE))
    )
    if is_news_like and not (entity or "").strip():
        raw_tokens = {
            t.lower()
            for t in re.findall(r"[^\W_]+", re.sub(r"['’]s\b", "", raw))
        }
        if raw_tokens and all(t in _GENERIC_NEWS_TOKENS or (t.isdecimal() and len(t) <= 2) for t in raw_tokens):
            section = detect_news_section(raw)
            return _NEWS_SECTION_QUERY.get(section, "top world news today")

    # Strip leading conversational greetings/requests and trailing output instructions.
    cleaned = _QUERY_CONVERSATIONAL_PREFIX.sub("", raw).strip()
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _QUERY_TRAILING_REQUEST.sub("", cleaned).strip(" \t\r\n.,!?;:")
    cleaned = _QUERY_QUESTION_PREFIX.sub("", cleaned).strip()
    # Handle stacked question prefix after "check reddit for what ...".
    if re.match(r"^(?:what\s+people\s+are\s+saying\s+about|people\s+saying\s+about)\s+", cleaned, re.IGNORECASE):
        cleaned = re.sub(
            r"^(?:what\s+)?people\s+(?:are\s+)?saying\s+about\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
    # Normalize redundant stacked qualifiers ("most latest" -> "latest", "very latest" -> "latest").
    cleaned = re.sub(r"\b(?:most|very|really)\s+(latest|recent|current|new)\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[?!.,;:]+$", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    # Preserve short, clean queries like "the latest Python version" as-is when free of filler.
    words = cleaned.split()
    has_filler = any(w.lower().strip(".,!?") in _QUERY_FILLER_WORDS for w in words)
    if not has_filler and len(words) <= 6 and not re.search(r"[?,]", cleaned):
        return cleaned or entity or raw

    # Distill noisy/longer queries while preserving proper nouns, versions, numbers,
    # technical terms, and geographic qualifiers like "India".
    if words:
        keep_words = []
        seen_low = set()
        for w in words:
            bare = w.strip(".,!?;:\"'()")
            low = bare.lower()
            if not bare:
                continue
            if low in _QUERY_FILLER_WORDS:
                continue
            if low in _STOP_WORDS and not bare[:1].isupper():
                continue
            # Drop redundant "what's" / "why" / "hard" fluff when we have rich anchors.
            if low in {"what's", "what’s", "who's", "who’s", "explain", "hard", "easy"} and len(words) > 4:
                continue
            if low in seen_low:
                continue
            seen_low.add(low)
            keep_words.append(bare)
        if keep_words:
            distilled = " ".join(keep_words[:8])
            if distilled:
                return distilled
    return cleaned or entity or raw


class WebCrawler:
    """Bounded async page fetcher with SSRF guards, caching, API adapters, and structured extraction."""

    def __init__(
        self,
        http_client: httpx.AsyncClient | None = None,
        *,
        timeout_seconds: float = 8.0,
        max_bytes: int = _MAX_PAGE_BYTES,
        max_concurrent: int = _MAX_CONCURRENT_CRAWLS,
        verify_dns: bool = True,
        js_renderer=None,
    ):
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.verify_dns = verify_dns
        self.js_renderer = js_renderer
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._host_semaphores: dict[str, asyncio.Semaphore] = {}
        self._cache = _TTLCache()
        self._robots = _TTLCache(max_entries=256, ttl_seconds=900)
        self._robots_locks = [asyncio.Lock() for _ in range(32)]
        self._owns_client = http_client is None
        self.http_client = http_client or httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_seconds, connect=4.5),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            headers={
                "User-Agent": _USER_AGENT,
                "Accept": _ACCEPT_HEADER,
                "Accept-Language": "en-US,en;q=0.9",
                "Upgrade-Insecure-Requests": "1",
            },
        )

    def _host_semaphore(self, host: str) -> asyncio.Semaphore:
        key = (host or "").lower()
        sem = self._host_semaphores.get(key)
        if sem is None:
            if len(self._host_semaphores) >= 128:
                idle = [
                    k for k, v in self._host_semaphores.items()
                    if not v.locked() and getattr(v, "_value", 0) >= _MAX_PER_HOST_CONCURRENT
                ]
                for k in idle[:64]:
                    self._host_semaphores.pop(k, None)
            sem = asyncio.Semaphore(_MAX_PER_HOST_CONCURRENT)
            self._host_semaphores[key] = sem
        return sem

    async def close(self):
        if self._owns_client:
            await self.http_client.aclose()

    async def permitted(self, url, timeout):
        """Check the origin on every hop. Cache only its robots policy."""
        parsed = urlsplit(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if not is_safe_public_url(origin):
            return False
        if self.verify_dns and not await _resolves_to_public_ip(origin):
            return False
        async with self._robots_locks[hash(origin) % len(self._robots_locks)]:
            rules = self._robots.get(origin)
            if rules is None:
                try:
                    rules = await asyncio.wait_for(self._read_policy(origin), min(3, timeout))
                except (asyncio.TimeoutError, httpx.HTTPError):
                    rules = False
                self._robots.set(origin, rules, ttl_seconds=30 if rules is False else 900)
        return rules if isinstance(rules, bool) else rules.can_fetch(url, "TardBot")

    async def _read_policy(self, origin):
        current = origin + "/robots.txt"
        visited = set()
        for _ in range(_MAX_REDIRECTS + 1):
            if current in visited or not is_safe_public_url(current):
                return False
            visited.add(current)
            async with self.http_client.stream(
                "GET", current, follow_redirects=False,
                headers={"User-Agent": _USER_AGENT, "Accept": "text/plain"}, timeout=3,
            ) as response:
                if response.is_redirect and response.headers.get("location"):
                    target = urljoin(current, response.headers["location"])
                    if (urlsplit(target).hostname != urlsplit(origin).hostname
                            or urlsplit(target).port != urlsplit(origin).port
                            or (current.startswith("https:") and not target.startswith("https:"))):
                        return False
                    current = target
                    continue
                if response.status_code in {404, 410}:
                    return True
                if response.status_code != 200:
                    return False
                data = await self._read_bounded_bytes(response)
                if len(data) >= self.max_bytes:
                    return False
                return await asyncio.to_thread(Protego.parse, data.decode("utf-8-sig", "replace"))
        return False

    async def video_bytes(self, url, limit):
        """Read a single HTTPS video into request-local memory, never into the page cache."""
        seen = set()
        async with self._semaphore:
            for _ in range(_MAX_REDIRECTS + 1):
                parsed = urlsplit(url)
                origin = f"{parsed.scheme}://{parsed.netloc}"
                if (parsed.scheme != "https" or parsed.port not in {None, 443}
                        or not is_safe_public_url(origin) or url in seen
                        or _LOGIN_REDIRECT_PATH.search(parsed.path)
                        or not await self.permitted(url, self.timeout_seconds)):
                    raise ValueError("restricted")
                seen.add(url)
                async with self._host_semaphore(parsed.hostname):
                    async with self.http_client.stream("GET", url, follow_redirects=False,
                                                       headers={"Accept": "video/*"}) as response:
                        if response.is_redirect and response.headers.get("location"):
                            url = urljoin(url, response.headers["location"])
                            continue
                        if response.status_code != 200:
                            raise ValueError("unavailable")
                        mime = response.headers.get("content-type", "").split(";")[0].lower()
                        if mime not in {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska", "video/x-msvideo"}:
                            raise ValueError("unsupported")
                        data = bytearray()
                        async for chunk in response.aiter_bytes(65536):
                            if len(data) + len(chunk) > limit:
                                raise ValueError("too_large")
                            data.extend(chunk)
                        return bytes(data), mime.split("/")[1]
        raise ValueError("redirect")

    async def _read_bounded_bytes(self, response: httpx.Response, *, state=None) -> bytes:
        chunks = []
        total = 0
        async for chunk in response.aiter_bytes(chunk_size=16384):
            total += len(chunk)
            if total > self.max_bytes:
                if state is not None:
                    state["truncated"] = True
                remaining = self.max_bytes - (total - len(chunk))
                if remaining > 0:
                    chunks.append(chunk[:remaining])
                break
            chunks.append(chunk)
        return b"".join(chunks)

    async def _read_bounded(self, response: httpx.Response) -> str:
        raw = await self._read_bounded_bytes(response)
        header_enc = None
        ctype = response.headers.get("content-type") or ""
        m = re.search(r"charset\s*=\s*['\"]?([A-Za-z0-9._-]+)", ctype, re.IGNORECASE)
        if m:
            header_enc = m.group(1)
        elif response.encoding and response.encoding.lower() != "iso-8859-1":
            header_enc = response.encoding
        return _decode_bytes(raw, header_enc)

    async def _fetch_via_official_api(self, url: str, deadline: float | None) -> CrawledPage | None:
        """Fetch structured content from official keyless public APIs when HTML fails or is thin."""
        if not is_safe_public_url(url):
            return None
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""
        if deadline is not None:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.5:
                return None
            timeout = min(4.5, remaining)
        else:
            timeout = min(4.5, self.timeout_seconds)

        # 1. Wikipedia (any language edition, mobile, and Simple English)
        wiki_match = re.fullmatch(r"([a-z]{2,3}|simple)(?:\.m)?\.wikipedia\.org", host)
        if wiki_match and path.startswith("/wiki/"):
            lang = wiki_match.group(1)
            page_title = re.sub(r"_", " ", path[len("/wiki/"):].split("#", 1)[0])
            if page_title and ":" not in page_title:
                from urllib.parse import unquote
                decoded_title = unquote(page_title)
                data = await _safe_get_json(
                    self.http_client,
                    f"https://{lang}.wikipedia.org/w/api.php",
                    {
                        "action": "query",
                        "titles": decoded_title,
                        "prop": "extracts|info|links|pageimages",
                        "explaintext": "1",
                        "exchars": "5500",
                        "inprop": "url",
                        "piprop": "thumbnail",
                        "pithumbsize": "1200",
                        "pllimit": "20",
                        "plnamespace": "0",
                        "redirects": "1",
                        "format": "json",
                        "utf8": "1",
                    },
                    timeout=timeout,
                )
                pages = ((data or {}).get("query") or {}).get("pages") if isinstance(data, dict) else None
                if isinstance(pages, dict):
                    page_obj = next(iter(pages.values()), None)
                    if isinstance(page_obj, dict) and not page_obj.get("missing"):
                        extract = (page_obj.get("extract") or "").strip()
                        title = _clean_ws(str(page_obj.get("title") or decoded_title))
                        fullurl = str(page_obj.get("fullurl") or url)
                        thumb = (page_obj.get("thumbnail") or {}).get("source") if isinstance(page_obj.get("thumbnail"), dict) else ""
                        wiki_fig = _article_figure(fullurl, thumb, title, title) if isinstance(thumb, str) and thumb else None
                        links = tuple(
                            (f"https://{lang}.wikipedia.org/wiki/{quote(str(lk.get('title')).replace(' ', '_'), safe='()_-')}",
                             _clean_ws(str(lk.get("title"))))
                            for lk in (page_obj.get("links") or [])[:20]
                            if isinstance(lk, dict) and lk.get("title")
                        )
                        if len(extract) >= 40:
                            page = extract_page_content(f"# {title}\n\n{extract}", fullurl, "text/markdown")
                            return CrawledPage(
                                url=page.url,
                                title=title[:240],
                                description=extract[:400],
                                published_at=_parse_date(page_obj.get("touched")),
                                site_name="Wikipedia",
                                text=page.text,
                                sections=page.sections,
                                facts=page.facts,
                                word_count=page.word_count,
                                quality_score=max(2.0, page.quality_score),
                                links=links,
                                canonical_url=fullurl,
                                source_adapter="wikipedia_api",
                                figures=(wiki_fig,) if wiki_fig else (),
                            )

        # 2. GitHub blob -> raw.githubusercontent.com
        if host == "github.com":
            blob = re.match(r"^/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/blob/([^/]+)/(.+)$", path)
            if blob:
                owner, repo, ref, file_path = blob.groups()
                raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{file_path}"
                raw_text = await _safe_get_text(self.http_client, raw_url, None, timeout=timeout)
                if raw_text and len(raw_text.strip()) >= 20:
                    ctype = "text/markdown" if file_path.lower().endswith((".md", ".rst")) else "text/plain"
                    page = extract_page_content(raw_text, url, ctype)
                    return CrawledPage(
                        url=page.url,
                        title=page.title or f"{owner}/{repo}/{file_path}"[:240],
                        site_name="GitHub",
                        text=page.text,
                        sections=page.sections,
                        facts=page.facts,
                        word_count=page.word_count,
                        quality_score=max(1.5, page.quality_score),
                        source_adapter="github_raw",
                    )
            repo_match = re.fullmatch(r"/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?", path)
            if repo_match:
                owner, repo = repo_match.groups()
                if owner.lower() not in {"topics", "explore", "features", "pricing", "login", "orgs", "marketplace", "search"}:
                    meta = await _safe_get_json(
                        self.http_client,
                        f"https://api.github.com/repos/{owner}/{repo}",
                        None,
                        timeout=timeout,
                    )
                    if isinstance(meta, dict) and meta.get("full_name"):
                        branch = str(meta.get("default_branch") or "main")
                        readme_text = ""
                        rem = (deadline - asyncio.get_running_loop().time()) if deadline else timeout
                        if rem > 0.6:
                            for fname in ("README.md", "readme.md", "README.rst"):
                                raw = await _safe_get_text(
                                    self.http_client,
                                    f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{fname}",
                                    None,
                                    timeout=min(2.5, rem),
                                )
                                if raw and len(raw.strip()) >= 40:
                                    readme_text = raw[:8000]
                                    break
                        desc = _clean_ws(str(meta.get("description") or ""))
                        stars = meta.get("stargazers_count", 0)
                        lang = str(meta.get("language") or "n/a")
                        lic = (meta.get("license") or {}).get("spdx_id") if isinstance(meta.get("license"), dict) else ""
                        header = (
                            f"# {meta['full_name']}\n\n{desc}\n\n"
                            f"Stars: {stars:,}. Language: {lang}."
                            + (f" License: {lic}." if lic else "")
                        )
                        combined = f"{header}\n\n{readme_text}" if readme_text else header
                        page = extract_page_content(combined, url, "text/markdown")
                        return CrawledPage(
                            url=url,
                            title=str(meta["full_name"])[:240],
                            description=desc[:400],
                            published_at=_parse_date(meta.get("pushed_at") or meta.get("updated_at")),
                            site_name="GitHub",
                            text=page.text,
                            sections=page.sections,
                            facts=page.facts,
                            word_count=page.word_count,
                            quality_score=max(2.0, page.quality_score),
                            source_adapter="github_api",
                        )

        # 3. StackExchange Q&A sites (all network subdomains)
        se_sites = {
            "stackoverflow.com": "stackoverflow",
            "serverfault.com": "serverfault",
            "superuser.com": "superuser",
            "askubuntu.com": "askubuntu",
            "stackapps.com": "stackapps",
            "mathoverflow.net": "mathoverflow",
        }
        bare_host = host.removeprefix("www.")
        se_site = se_sites.get(bare_host)
        if not se_site:
            se_sub = re.fullmatch(r"([a-z0-9-]+)\.stackexchange\.com", bare_host)
            if se_sub and se_sub.group(1) not in {"meta", "chat", "area51"}:
                se_site = se_sub.group(1)
        if se_site:
            q_match = re.search(r"/questions/(\d+)", path)
            if q_match:
                qid = q_match.group(1)
                q_data = await _safe_get_json(
                    self.http_client,
                    f"https://api.stackexchange.com/2.3/questions/{qid}",
                    {"site": se_site, "filter": "withbody"},
                    timeout=timeout,
                )
                items = (q_data or {}).get("items") if isinstance(q_data, dict) else None
                if isinstance(items, list) and items:
                    q_item = items[0]
                    q_title = _clean_ws(str(q_item.get("title") or ""))
                    q_body = _clean_ws(re.sub(r"<[^>]+>", " ", str(q_item.get("body") or "")))[:2000]
                    parts = [f"## Question: {q_title}", q_body]
                    rem = (deadline - asyncio.get_running_loop().time()) if deadline else timeout
                    if rem > 0.6:
                        a_data = await _safe_get_json(
                            self.http_client,
                            f"https://api.stackexchange.com/2.3/questions/{qid}/answers",
                            {"order": "desc", "sort": "votes", "site": se_site, "pagesize": 3, "filter": "withbody"},
                            timeout=min(2.8, rem),
                        )
                        for idx, ans in enumerate(((a_data or {}).get("items") or [])[:3], 1):
                            if not isinstance(ans, dict):
                                continue
                            ab = _clean_ws(re.sub(r"<[^>]+>", " ", str(ans.get("body") or "")))[:1800]
                            if ab:
                                label = "Accepted Answer" if ans.get("is_accepted") else f"Answer {idx}"
                                parts.append(f"## {label} ({ans.get('score', 0)} votes)\n{ab}")
                    page = extract_page_content("\n\n".join(parts), url, "text/markdown")
                    return CrawledPage(
                        url=url,
                        title=q_title[:240],
                        published_at=_parse_date(q_item.get("last_activity_date")),
                        site_name=se_site,
                        text=page.text,
                        sections=page.sections,
                        facts=page.facts,
                        word_count=page.word_count,
                        quality_score=max(2.0, page.quality_score),
                        source_adapter="stackexchange_api",
                    )

        # 4. arXiv papers
        if host.endswith("arxiv.org"):
            arxiv_match = re.search(r"/(?:abs|html|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", path)
            if arxiv_match:
                aid = arxiv_match.group(1)
                xml_text = await _safe_get_text(
                    self.http_client,
                    "https://export.arxiv.org/api/query",
                    {"id_list": aid},
                    timeout=timeout,
                )
                if xml_text:
                    ns = {"atom": "http://www.w3.org/2005/Atom"}
                    try:
                        root = ET.fromstring(xml_text)
                        entry = root.find("atom:entry", ns)
                    except ET.ParseError:
                        entry = None
                    if entry is not None:
                        title = _clean_ws(entry.findtext("atom:title", "", ns))
                        summary = _clean_ws(entry.findtext("atom:summary", "", ns))
                        pub = _parse_date(entry.findtext("atom:published", "", ns))
                        authors = ", ".join(
                            _clean_ws(a.findtext("atom:name", "", ns))
                            for a in entry.findall("atom:author", ns)[:6]
                        )
                        if title and summary:
                            md = f"# {title}\n\nAuthors: {authors}\n\n{summary}" if authors else f"# {title}\n\n{summary}"
                            page = extract_page_content(md, url, "text/markdown")
                            return CrawledPage(
                                url=url,
                                title=title[:240],
                                description=summary[:400],
                                published_at=pub,
                                site_name="arXiv",
                                author=authors[:120],
                                text=page.text,
                                sections=page.sections,
                                facts=page.facts,
                                word_count=page.word_count,
                                quality_score=max(2.0, page.quality_score),
                                source_adapter="arxiv_api",
                            )

        # 5. PyPI & npm package pages
        if host == "pypi.org":
            m = re.match(r"^/project/([A-Za-z0-9._-]+)", path)
            if m:
                hits = await fetch_package_fallback(self.http_client, f"pypi {m.group(1)}", asyncio.get_running_loop().time() + timeout)
                if hits:
                    p = extract_page_content(hits[0].content, url, "text/plain")
                    return CrawledPage(
                        url=url, title=hits[0].title, site_name="PyPI",
                        published_at=hits[0].published_at, text=p.text,
                        sections=p.sections, word_count=p.word_count,
                        quality_score=1.8, source_adapter="pypi_api",
                    )
        if host.endswith("npmjs.com"):
            m = re.match(r"^/package/((?:@[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+)", path)
            if m:
                hits = await fetch_package_fallback(self.http_client, f"npm {m.group(1)}", asyncio.get_running_loop().time() + timeout)
                if hits:
                    p = extract_page_content(hits[0].content, url, "text/plain")
                    return CrawledPage(
                        url=url, title=hits[0].title, site_name="npm",
                        published_at=hits[0].published_at, text=p.text,
                        sections=p.sections, word_count=p.word_count,
                        quality_score=1.8, source_adapter="npm_registry",
                    )

        # 6. Hacker News item discussion
        if host == "news.ycombinator.com" and path == "/item":
            m = re.search(r"(?:^|&)id=(\d+)", parsed.query or "")
            if m:
                data_item = await _safe_get_json(
                    self.http_client,
                    f"https://hn.algolia.com/api/v1/items/{m.group(1)}",
                    None,
                    timeout=timeout,
                )
                if isinstance(data_item, dict) and (data_item.get("title") or data_item.get("children")):
                    title = _clean_ws(str(data_item.get("title") or "HN Discussion"))
                    story_text = _clean_ws(re.sub(r"<[^>]+>", " ", str(data_item.get("text") or "")))
                    lines = [f"# {title}"]
                    if story_text:
                        lines.append(story_text[:1500])
                    links = []
                    story_url = str(data_item.get("url") or "").strip()
                    if story_url and is_safe_public_url(story_url):
                        links.append((story_url, title[:100]))
                    for child in (data_item.get("children") or [])[:8]:
                        if not isinstance(child, dict):
                            continue
                        ct = _clean_ws(re.sub(r"<[^>]+>", " ", str(child.get("text") or "")))
                        if len(ct) >= 35:
                            lines.append(f"- {ct[:500]}")
                    page = extract_page_content("\n\n".join(lines), url, "text/markdown")
                    return CrawledPage(
                        url=url, title=title[:240], site_name="Hacker News",
                        published_at=_parse_date(data_item.get("created_at")),
                        text=page.text, sections=page.sections,
                        word_count=page.word_count, quality_score=max(1.8, page.quality_score),
                        links=tuple(links), source_adapter="hn_api",
                    )

        return None

    async def read_photo(self, url, limit=3_000_000):
        """Read only a selected public article photo. Recheck every redirect."""
        supported_types = {"image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/x-png", "image/webp"}
        sniff_types = {"", "application/octet-stream", "binary/octet-stream"}

        def has_image_magic(buf):
            return (buf.startswith(b"\xff\xd8\xff")
                    or buf.startswith(b"\x89PNG\r\n\x1a\n")
                    or (len(buf) >= 12 and buf[:4] == b"RIFF" and buf[8:12] == b"WEBP"))

        async def fetch(current):
            async with self._semaphore:
                visited = set()
                for _ in range(5):
                    safe_url = _photo_url(current)
                    if not safe_url or safe_url in visited or not await self.permitted(safe_url, 2.5):
                        return None
                    visited.add(safe_url)
                    async with self._host_semaphore(urlsplit(safe_url).hostname):
                        async with self.http_client.stream(
                            "GET", safe_url, timeout=httpx.Timeout(4.5, connect=2.5), follow_redirects=False,
                            headers={
                                "User-Agent": _USER_AGENT,
                                "Accept": "image/webp,image/png,image/jpeg,image/*;q=0.5",
                                "Accept-Encoding": "identity",
                            },
                        ) as response:
                            if response.is_redirect and response.headers.get("location"):
                                current = urljoin(safe_url, response.headers["location"])
                                continue
                            kind = response.headers.get("content-type", "").partition(";")[0].lower().strip()
                            encoding = response.headers.get("content-encoding", "identity").lower().strip()
                            raw_len = response.headers.get("content-length", "").strip()
                            if (response.status_code != 200
                                    or kind not in supported_types | sniff_types
                                    or encoding not in {"", "identity", "gzip", "deflate", "br"}
                                    or (raw_len.isdigit() and int(raw_len) > limit)):
                                return None
                            data = bytearray()
                            async for part in response.aiter_bytes(32768):
                                if len(data) + len(part) > limit:
                                    return None
                                data.extend(part)
                            if not data:
                                return None
                            if kind in sniff_types and not has_image_magic(bytes(data[:16])):
                                return None
                            return bytes(data)
                return None

        try:
            return await asyncio.wait_for(fetch(url), 6.0)
        except (asyncio.TimeoutError, httpx.HTTPError, ValueError, OSError):
            return None

    async def read_page(self, url, deadline=None, *, allow_pdf=False, cache=False):
        state = {}
        loop = asyncio.get_running_loop()
        deadline = deadline or loop.time() + self.timeout_seconds
        started = loop.time()
        page = None
        if deadline <= loop.time():
            state["status"] = "timeout"
        else:
            try:
                page = await asyncio.wait_for(self._fetch_page(url, deadline, allow_pdf, cache, state),
                                              deadline - loop.time())
            except (asyncio.TimeoutError, httpx.TimeoutException):
                state["status"] = "timeout"
            except (ValueError, UnicodeError, httpx.HTTPError):
                state["status"] = "transient_error"
        if page and state.get("truncated"):
            page = replace(page, truncated=True)
        preview = page and page.source_adapter == "preview"
        status = ("partial" if preview or page.truncated else "full") if page else state.get("status", "inaccessible")
        logger.info("Page read (status=%s, elapsed_ms=%.1f, extraction_ms=%.1f).",
                    status, (loop.time() - started) * 1000, state.get("extraction_ms", 0.0))
        return page, state.get("pdf") or DocumentResult(
            requested_url=url, final_url=page.url if page else url, status=status,
            coverage="preview" if preview else status if page else "none",
            reader="preview" if preview else "crawler", truncated=bool(page and page.truncated),
            failure_reason="" if page else status,
        )

    async def fetch_page(self, url: str, deadline: float | None = None, *, allow_pdf: bool = False) -> CrawledPage | None:
        page, _ = await self.read_page(url, deadline, allow_pdf=allow_pdf, cache=not allow_pdf)
        return page

    async def _fetch_page(self, url, deadline, allow_pdf, cache, state):
        if not is_safe_public_url(url, allow_pdf=allow_pdf):
            state["status"] = "restricted"
            return None
        cached = self._cache.get(url) if cache else None
        if cached is not None:
            return cached

        async with self._semaphore:
            current_url = url
            accept_override = None
            retried_transient = False
            best_thin: CrawledPage | None = None
            visited = set()
            for _ in range(_MAX_REDIRECTS + 1):
                if deadline is not None:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0.25:
                        state["status"] = "timeout"
                        return None
                    req_timeout = min(self.timeout_seconds, remaining)
                else:
                    req_timeout = self.timeout_seconds

                if current_url in visited:
                    state["status"] = "redirect"
                    return None
                if not await self.permitted(current_url, req_timeout):
                    state["status"] = "restricted"
                    return None

                host = (urlsplit(current_url).hostname or "").lower()
                extra_headers = {"Accept": accept_override} if accept_override else None
                try:
                    async with self._host_semaphore(host):
                        async with asyncio.timeout(req_timeout) if hasattr(asyncio, "timeout") else _NullCtx():
                            async with self.http_client.stream(
                                "GET",
                                current_url,
                                timeout=req_timeout,
                                headers=extra_headers,
                                follow_redirects=False,
                            ) as response:
                                if 300 <= response.status_code < 400:
                                    location = response.headers.get("location")
                                    visited.add(current_url)
                                    if not location:
                                        state["status"] = "redirect"
                                        return None
                                    next_url = urljoin(current_url, location)
                                    if (not is_safe_public_url(next_url, allow_pdf=allow_pdf)
                                            or _LOGIN_REDIRECT_PATH.search(urlsplit(next_url).path)):
                                        state["status"] = "restricted"
                                        return None
                                    current_url = next_url
                                    accept_override = None
                                    continue
                                if response.status_code == 406 and accept_override is None:
                                    accept_override = "*/*"
                                    continue
                                if response.status_code >= 400:
                                    code = response.status_code
                                    if code in (401, 402, 403, 407, 451):
                                        state["status"] = "restricted"
                                        return None
                                    if code in (408, 429, 500, 502, 503, 504) and not retried_transient:
                                        value = response.headers.get("retry-after")
                                        delay = 0.2 if not value else float(value) if value.isdecimal() else None
                                        if delay is not None and delay < min(2, req_timeout / 2):
                                            retried_transient = True
                                            await asyncio.sleep(delay)
                                            continue
                                    if code == 429:
                                        state["status"] = "rate_limited"
                                        return None
                                    state["status"] = "not_found" if code in (404, 410) else "transient_error"
                                    break
                                ctype = (response.headers.get("content-type") or "").lower()
                                state["truncated"] = response.status_code == 206
                                raw_bytes = await self._read_bounded_bytes(response, state=state)
                                if not raw_bytes:
                                    state["status"] = "empty_content"
                                    break
                                if "application/pdf" in ctype or raw_bytes.lstrip().startswith(b"%PDF-"):
                                    pdf_doc = await asyncio.to_thread(extract_pdf_document, raw_bytes, current_url)
                                    if pdf_doc.body and state["truncated"]:
                                        pdf_doc = replace(pdf_doc, status="partial", coverage="partial", truncated=True)
                                    state["pdf"] = pdf_doc
                                    if pdf_doc.body:
                                        pdf_page = CrawledPage(
                                            url=current_url,
                                            title=pdf_doc.title or urlsplit(current_url).path.rsplit("/", 1)[-1],
                                            text=pdf_doc.body,
                                            sections=pdf_doc.sections,
                                            word_count=len(pdf_doc.body.split()),
                                            quality_score=min(3.0, len(pdf_doc.body.split()) / 150.0),
                                            source_adapter="pdf",
                                            truncated=pdf_doc.truncated,
                                        )
                                        return pdf_page
                                    return None
                                allowed_ctype = (not ctype) or any(a in ctype for a in _ALLOWED_CONTENT_TYPES)
                                if not allowed_ctype:
                                    if "octet-stream" in ctype and _looks_like_text(raw_bytes):
                                        ctype = "text/plain"
                                    else:
                                        state["status"] = "unsupported_content"
                                        return None
                                if not ctype and not _looks_like_text(raw_bytes):
                                    state["status"] = "unsupported_content"
                                    return None
                                header_enc = None
                                m = re.search(r"charset\s*=\s*['\"]?([A-Za-z0-9._-]+)", ctype, re.IGNORECASE)
                                if m:
                                    header_enc = m.group(1)
                                elif response.encoding and response.encoding.lower() != "iso-8859-1":
                                    header_enc = response.encoding
                                body = _decode_bytes(raw_bytes, header_enc)
                                started = time.perf_counter()
                                page = await asyncio.to_thread(extract_page_content, body, current_url, ctype)
                                state["extraction_ms"] = (time.perf_counter() - started) * 1000
                                # Follow safe HTML <meta http-equiv="refresh"> redirects.
                                if page.meta_refresh and page.word_count < 40 and not page.blocked:
                                    next_url = page.meta_refresh
                                    if is_safe_public_url(next_url) and not _LOGIN_REDIRECT_PATH.search(urlsplit(next_url).path):
                                        if next_url != current_url:
                                            visited.add(current_url)
                                            current_url = next_url
                                            continue
                                if page.blocked:
                                    state["status"] = "restricted"
                                    return None
                                if page.source_adapter == "preview":
                                    return page
                                if (page.word_count < 40 and not page.tables and not page.faqs
                                        and not (page.text and page.source_adapter in {"json", "xml", "jsonld", "markdown", "text"})):
                                    best_thin = page
                                    state["status"] = "extraction_failed"
                                    break
                                if cache and not state["truncated"]:
                                    self._cache.set(url, page)
                                return page
                except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError):
                    state["status"] = "transient_error"
                    if not retried_transient:
                        retried_transient = True
                        continue
                    break
                except (asyncio.TimeoutError, httpx.TimeoutException):
                    state["status"] = "timeout"
                    break
                except httpx.RequestError:
                    state["status"] = "transient_error"
                    break
                except Exception as error:
                    state["status"] = "extraction_failed"
                    logger.debug("Crawl skipped (%s).", type(error).__name__)
                    break

            # Recover thin documents through a structured adapter, never bypass access denials.
            api_page = await self._fetch_via_official_api(url, deadline)
            if api_page is not None:
                state.pop("truncated", None)
                if cache:
                    self._cache.set(url, api_page)
                return api_page
            # Optional isolated JS renderer hook for empty JS shells when explicitly enabled.
            if (
                self.js_renderer is not None
                and best_thin is not None
                and not best_thin.blocked
                and (deadline is None or deadline - asyncio.get_running_loop().time() > 1.0)
            ):
                try:
                    rendered_html = await self.js_renderer(current_url, deadline)
                    if isinstance(rendered_html, str) and rendered_html.strip():
                        js_page = await asyncio.to_thread(extract_page_content, rendered_html, current_url, "text/html")
                        if js_page.blocked:
                            state["status"] = "restricted"
                            return None
                        if js_page.source_adapter == "preview":
                            return js_page
                        if not js_page.blocked and (js_page.word_count >= 15 or js_page.tables or js_page.faqs):
                            state.pop("truncated", None)
                            if cache:
                                self._cache.set(url, js_page)
                            return js_page
                except Exception as error:
                    logger.debug("Optional JS renderer skipped (%s).", type(error).__name__)
            if (best_thin is not None and not best_thin.sections and best_thin.title
                    and len(best_thin.description) >= 45 and not best_thin.tables and not best_thin.faqs):
                return CrawledPage(best_thin.url, title=best_thin.title, source_adapter="preview",
                                   text=best_thin.description, description=best_thin.description,
                                   word_count=len(best_thin.description.split()))
            if best_thin is not None and best_thin.word_count >= 15:
                if cache and not state.get("truncated"):
                    self._cache.set(url, best_thin)
                return best_thin
            return None

    async def crawl_many(
        self,
        urls: list[str],
        *,
        deadline: float | None = None,
        max_pages: int = 6,
        min_ready: int = 3,
        straggler_grace_seconds: float = 1.5,
        failures=None,
        cache=True,
        on_progress=None,
    ) -> dict[str, CrawledPage]:
        from services.planner import canonicalize_url
        unique_urls = []
        seen = set()
        for url in urls:
            if not url or not is_safe_public_url(url, allow_pdf=True):
                continue
            canon = canonicalize_url(url)
            if canon in seen:
                continue
            seen.add(canon)
            unique_urls.append(url)
            if len(unique_urls) >= max_pages:
                break
        if not unique_urls:
            return {}
        target_ready = min(max(1, min_ready), len(unique_urls))
        task_to_url = {
            asyncio.create_task(self.read_page(u, deadline, allow_pdf=True, cache=cache)): u
            for u in unique_urls
        }
        pending = set(task_to_url)
        pages: dict[str, CrawledPage] = {}
        grace_deadline = None
        loop = asyncio.get_running_loop()
        try:
            while pending:
                wait_timeout = None
                if grace_deadline is not None:
                    wait_timeout = max(0.0, grace_deadline - loop.time())
                    if wait_timeout <= 0.0:
                        break
                elif deadline is not None:
                    wait_timeout = max(0.0, deadline - loop.time())
                    if wait_timeout <= 0.0:
                        break
                done, pending = await asyncio.wait(
                    pending,
                    timeout=wait_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                for task in done:
                    url = task_to_url[task]
                    try:
                        res, report = task.result()
                        if failures is not None and res is None:
                            failures[url] = report.status
                    except Exception as error:
                        logger.warning("Page task failed (%s).", type(error).__name__)
                        if failures is not None:
                            failures[url] = "extraction_failed"
                        continue
                    if isinstance(res, CrawledPage) and res.source_adapter == "preview":
                        if failures is not None:
                            failures[url] = "restricted"
                        continue
                    if isinstance(res, CrawledPage) and (res.word_count >= 15 or res.tables or res.faqs
                            or (res.text and res.source_adapter in {"json", "xml", "jsonld", "markdown", "text", "pdf"})):
                        pages[url] = res
                if on_progress:
                    await on_progress(len(unique_urls) - len(pending), len(unique_urls), len(pages))
                if grace_deadline is None and len(pages) >= target_ready and pending:
                    grace_deadline = loop.time() + straggler_grace_seconds
                    if deadline is not None:
                        grace_deadline = min(grace_deadline, deadline)
        finally:
            for task in pending:
                if failures is not None:
                    failures[task_to_url[task]] = "timeout"
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        return pages


class _NullCtx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


# ---------------------------------------------------------------------------
# Open, keyless, zero-CAPTCHA fallback providers (official APIs & RSS feeds)
# ---------------------------------------------------------------------------

async def _provider_bytes(client, url, params, timeout, *, max_bytes, json_response):
    """Give the entire provider read one deadline, including redirects and slow bodies."""
    async def read():
        target = url
        for hop in range(4 if json_response else 5):
            if not is_safe_public_url(target):
                return None
            async with client.stream("GET", target, params=params if not hop else None,
                                     follow_redirects=False, timeout=timeout) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        return None
                    target = urljoin(target, location)
                    continue
                if response.status_code != 200:
                    return None
                data = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=16384):
                    room = max_bytes - len(data)
                    if len(chunk) > room:
                        if json_response:
                            return None
                        data.extend(chunk[:room])
                        break
                    data.extend(chunk)
                return bytes(data), response.encoding
        return None

    try:
        return await asyncio.wait_for(read(), timeout)
    except (asyncio.TimeoutError, httpx.RequestError, httpx.InvalidURL, ValueError):
        return None


async def _safe_get_json(client: httpx.AsyncClient, url: str, params: dict | None, timeout: float):
    response = await _provider_bytes(client, url, params, timeout, max_bytes=_MAX_PAGE_BYTES, json_response=True)
    if response is None:
        return None
    try:
        return json.loads(response[0])
    except (ValueError, RecursionError):
        return None


async def _safe_get_text(
    client: httpx.AsyncClient,
    url: str,
    params: dict | None,
    timeout: float,
    *,
    max_bytes: int = _MAX_PAGE_BYTES,
):
    response = await _provider_bytes(client, url, params, timeout, max_bytes=max_bytes, json_response=False)
    if response is None:
        return None
    raw, encoding = response
    return _decode_bytes(raw, encoding)


async def fetch_weather_fallback(
    client: httpx.AsyncClient,
    location: str,
    deadline: float,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not location:
        return []
    geo = await _safe_get_json(
        client,
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": location, "count": 1, "language": "en", "format": "json"},
        timeout=min(4.0, remaining * 0.5),
    )
    results = geo.get("results") if isinstance(geo, dict) else None
    if not isinstance(results, list) or not results:
        return []
    place = results[0]
    lat = place.get("latitude")
    lon = place.get("longitude")
    if lat is None or lon is None:
        return []

    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.3:
        return []
    forecast = await _safe_get_json(
        client,
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 8,
            "timezone": "auto",
        },
        timeout=min(4.5, remaining),
    )
    if not isinstance(forecast, dict) or not forecast.get("current"):
        return []

    cur = forecast["current"]
    name = ", ".join(
        str(p) for p in (place.get("name"), place.get("admin1"), place.get("country")) if p
    )
    cond = _WEATHER_CODES.get(cur.get("weather_code"), "Unknown")
    parts = [
        f"Location: {name}.",
        f"Current: {cur.get('temperature_2m')} C (feels like {cur.get('apparent_temperature')} C), "
        f"{cond}, humidity {cur.get('relative_humidity_2m')}%, "
        f"wind {cur.get('wind_speed_10m')} km/h, precipitation {cur.get('precipitation')} mm.",
    ]
    tables = []
    daily = forecast.get("daily")
    if isinstance(daily, dict) and isinstance(daily.get("time"), list):
        rows = ["| Date | Low | High | Rain % | Condition |", "| --- | --- | --- | --- | --- |"]
        times = daily["time"]
        mins = daily.get("temperature_2m_min") or []
        maxs = daily.get("temperature_2m_max") or []
        probs = daily.get("precipitation_probability_max") or []
        codes = daily.get("weather_code") or []
        for idx, day in enumerate(times[:8]):
            lo = f"{mins[idx]} C" if idx < len(mins) else "n/a"
            hi = f"{maxs[idx]} C" if idx < len(maxs) else "n/a"
            rain = f"{probs[idx]}%" if idx < len(probs) and probs[idx] is not None else "n/a"
            dc = _WEATHER_CODES.get(codes[idx], "n/a") if idx < len(codes) else "n/a"
            rows.append(f"| {day} | {lo} | {hi} | {rain} | {dc} |")
        table = "\n".join(rows)
        tables.append(table)
        parts.append(table)

    return [FallbackHit(
        title=f"Weather forecast for {name}",
        url="https://open-meteo.com/",
        content="\n".join(parts),
        source="open_meteo",
        published_at=_parse_date(cur.get("time")) or datetime.now(timezone.utc),
        extra_tables=tuple(tables),
    )]


async def fetch_arxiv_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 5,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    xml_text = await _safe_get_text(
        client,
        "https://export.arxiv.org/api/query",
        {
            "search_query": f"all:{query}",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": limit,
        },
        timeout=min(5.0, remaining),
    )
    if not xml_text:
        return []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    hits = []
    for entry in root.findall("atom:entry", ns)[:limit]:
        title = _clean_ws(entry.findtext("atom:title", "", ns))
        summary = _clean_ws(entry.findtext("atom:summary", "", ns))
        link = _clean_ws(entry.findtext("atom:id", "", ns))
        pub = _parse_date(entry.findtext("atom:published", "", ns))
        authors = [
            _clean_ws(a.findtext("atom:name", "", ns))
            for a in entry.findall("atom:author", ns)[:4]
        ]
        if title and link and summary:
            hits.append(FallbackHit(
                title=title[:240],
                url=link,
                content=summary[:1800],
                source="arxiv_api",
                published_at=pub,
                author=", ".join(a for a in authors if a),
            ))
    return hits


async def fetch_wikipedia_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 3,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    data = await _safe_get_json(
        client,
        "https://en.wikipedia.org/w/api.php",
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "extracts|info|pageimages",
            "exintro": "1",
            "explaintext": "1",
            "exchars": "1800",
            "inprop": "url",
            "piprop": "thumbnail",
            "pithumbsize": "1200",
            "format": "json",
            "utf8": "1",
        },
        timeout=min(4.5, remaining),
    )
    pages = (data or {}).get("query", {}).get("pages") if isinstance(data, dict) else None
    if not isinstance(pages, dict):
        return []
    hits = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 999)):
        title = _clean_ws(str(page.get("title") or ""))
        extract = _clean_ws(str(page.get("extract") or ""))
        url = str(page.get("fullurl") or "")
        thumb = (page.get("thumbnail") or {}).get("source") if isinstance(page.get("thumbnail"), dict) else ""
        wiki_fig = _article_figure(url, thumb, title, title) if isinstance(thumb, str) and thumb and url else None
        if title and extract and url:
            hits.append(FallbackHit(
                title=title[:240],
                url=url,
                content=extract[:2000],
                source="wikipedia",
                published_at=_parse_date(page.get("touched")),
                figures=(wiki_fig,) if wiki_fig else (),
            ))
    return hits


def _feed_figures(item, title, base_url=""):
    """Use only images associated with this specific publisher feed entry."""
    media = "{http://search.yahoo.com/mrss/}"
    content_ns = "{http://purl.org/rss/1.0/modules/content/}"
    images = {}
    for element in item.iter():
        if element.tag in {media + "content", media + "thumbnail"}:
            if element.get("medium", "image") != "image" or not element.get("type", "image/").startswith("image/"):
                continue
        elif element.tag == "enclosure" or (element.tag == "{http://www.w3.org/2005/Atom}link"
                                             and element.get("rel") == "enclosure"):
            etype = element.get("type", "")
            src_hint = element.get("url") or element.get("href", "")
            if not (etype.startswith("image/") or (not etype and re.search(r"\.(?:jpe?g|png|webp)(?:[?#]|$)", src_hint, re.I))):
                continue
        else:
            continue
        src = element.get("url") or element.get("href", "")
        caption = element.findtext(media + "title", "") or element.findtext(media + "description", "") or element.get("alt", "")
        photo = _article_figure(base_url, src, _clean_ws(re.sub(r"<[^>]+>", " ", caption)), title)
        if photo:
            images.setdefault(photo.url, photo)
        if len(images) == 3:
            break
    if not images:
        for html_snippet in (
            item.findtext(content_ns + "encoded", ""),
            item.findtext("description", ""),
            item.findtext("{http://www.w3.org/2005/Atom}content", ""),
            item.findtext("{http://www.w3.org/2005/Atom}summary", ""),
        ):
            if not html_snippet or "<img" not in html_snippet.lower():
                continue
            for match in re.finditer(r"<img\b([^>]+)>", html_snippet, re.I):
                attrs_raw = match.group(1)
                src_m = re.search(r"\b(?:data-src|src)\s*=\s*['\"]([^'\"]+)['\"]", attrs_raw, re.I)
                if not src_m or src_m.group(1).strip().lower().startswith("data:"):
                    continue
                alt_m = re.search(r"\balt\s*=\s*['\"]([^'\"]*)['\"]", attrs_raw, re.I)
                photo = _article_figure(base_url, unescape(src_m.group(1)), unescape(alt_m.group(1)) if alt_m else "", title)
                if photo:
                    images.setdefault(photo.url, photo)
                if len(images) == 2:
                    break
            if images:
                break
    return tuple(images.values())


async def fetch_bbc_rss_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    *,
    section: str = "world",
    limit: int = 8,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4:
        return []
    feed_url = _BBC_FEEDS.get(section, _BBC_FEEDS["world"])
    xml_text = await _safe_get_text(client, feed_url, None, timeout=min(4.5, remaining))
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    hits = []
    for item in root.findall(".//item")[:25]:
        title = _clean_ws(unescape(item.findtext("title", "")))
        link = _clean_ws(item.findtext("link", ""))
        desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", ""))))
        pub = _parse_date(item.findtext("pubDate", ""))
        if title and link:
            hits.append(FallbackHit(
                title=title[:240],
                url=link,
                content=desc[:1200] or title,
                source="bbc_rss",
                published_at=pub,
                figures=_feed_figures(item, title, base_url=link or feed_url),
            ))
    if query and section in {"news", "world", "india", "asia", "technology", "business", "science", "sport", "football", "cricket"}:
        q_terms = set(_tokenize(query)) - {"news", "today", "latest", "tech", "technology", "india", "world", "sport", "sports"}
        if q_terms:
            hits.sort(
                key=lambda h: len(q_terms & set(_tokenize(f"{h.title} {h.content}"))),
                reverse=True,
            )
    return hits[:limit]


async def fetch_google_news_rss_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    *,
    section: str = "world",
    limit: int = 8,
) -> list[FallbackHit]:
    """Fetch fresh topic, region, or query headlines from Google News RSS (keyless)."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4:
        return []
    q = (query or "").strip()
    if q and not re.fullmatch(r"(?:world|global|top|latest|tech|technology|india|news|headlines|today|\s)+", q, re.I):
        is_india = section == "india" or bool(re.search(r"\bindia\b", q, re.I))
        hl, gl, ceid = ("en-IN", "IN", "IN:en") if is_india else ("en-US", "US", "US:en")
        url = "https://news.google.com/rss/search"
        params = {"q": q, "hl": hl, "gl": gl, "ceid": ceid}
    else:
        topic, hl, gl, ceid = _GNEWS_TOPICS.get(section, _GNEWS_TOPICS["world"])
        url = f"https://news.google.com/rss/headlines/section/topic/{topic}"
        params = {"hl": hl, "gl": gl, "ceid": ceid}
    xml_text = await _safe_get_text(client, url, params, timeout=min(4.5, remaining))
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    hits = []
    for item in root.findall(".//item")[:limit]:
        title = _clean_ws(unescape(item.findtext("title", "")))
        link = _clean_ws(item.findtext("link", ""))
        pub = _parse_date(item.findtext("pubDate", ""))
        source_el = item.find("source")
        publisher = _clean_ws(unescape(source_el.text)) if source_el is not None and source_el.text else ""
        desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", ""))))
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -(len(publisher) + 3)].strip()
        if not title or not link:
            continue
        content = f"{title} (via {publisher})" if publisher else title
        if desc and len(desc) > len(title) + 15 and "Google News" not in desc:
            content = f"{content}. {desc[:320]}"
        hits.append(FallbackHit(
            title=title[:240],
            url=link,
            content=content[:1000],
            source="google_news_rss",
            published_at=pub,
            author=publisher[:80],
        ))
    return hits


def _parse_espn_standings_html(html: str, label: str, url: str) -> FallbackHit | None:
    """Parse ESPN's side-by-side team + stats standings HTML tables into one Markdown table."""
    raw_tables = re.findall(r"<table[\s\S]*?</table>", html or "", re.I)
    if len(raw_tables) < 2:
        return None

    def extract_rows(tbl_html: str) -> list[list[str]]:
        rows = []
        for row_html in re.findall(r"<tr[\s\S]*?</tr>", tbl_html, re.I):
            cells = [
                _clean_ws(re.sub(r"<[^>]+>", " ", cell))
                for cell in re.findall(r"<t[hd][\s\S]*?</t[hd]>", row_html, re.I)
            ]
            if cells:
                rows.append(cells)
        return rows

    left_rows = extract_rows(raw_tables[0])
    right_rows = extract_rows(raw_tables[1])
    if len(left_rows) < 3 or len(right_rows) < 3:
        return None

    season = left_rows[0][0] if left_rows[0] else ""
    stat_headers = right_rows[0]
    # Keep a clean mobile-friendly 4-to-7 column table (Pos/Team + GP/W/D/L/GD/P when present).
    keep_idx = [i for i, h in enumerate(stat_headers) if h.upper() in {"GP", "W", "D", "L", "GD", "P", "PTS", "PCT", "GB"}]
    if not keep_idx:
        keep_idx = list(range(min(6, len(stat_headers))))
    kept_headers = [stat_headers[i] for i in keep_idx]

    md_lines = [
        "| Pos | Team | " + " | ".join(kept_headers) + " |",
        "| --- | --- | " + " | ".join("---" for _ in kept_headers) + " |",
    ]
    summary_lines = []
    pair_count = min(len(left_rows), len(right_rows))
    for r_idx in range(1, min(pair_count, 65)):
        raw_team = left_rows[r_idx][0] if left_rows[r_idx] else ""
        # Format like "1 BAR Barcelona" -> pos="1", team="Barcelona"
        m = re.match(r"^(\d{1,2})\s+[A-Z]{2,4}\s+(.+)$", raw_team)
        if m:
            pos, team = m.group(1), m.group(2).strip()
        else:
            pos, team = str(r_idx), raw_team.strip()
        stats = right_rows[r_idx]
        vals = [stats[i] if i < len(stats) else "-" for i in keep_idx]
        md_lines.append(f"| {pos} | {team} | " + " | ".join(vals) + " |")
        if r_idx <= 6:
            stat_summary = ", ".join(f"{h} {v}" for h, v in zip(kept_headers, vals))
            summary_lines.append(f"{pos}. {team} ({stat_summary})")

    if len(md_lines) < 3:
        return None
    title = f"{season} {label} Standings".strip()
    table_md = "\n".join(md_lines)
    content = (
        f"{title} (live standings table).\nTop teams: "
        + "; ".join(summary_lines[:6])
        + "\n"
        + table_md
    )
    return FallbackHit(
        title=title[:240],
        url=url,
        content=content[:2800],
        source="espn_standings",
        published_at=datetime.now(timezone.utc),
        extra_tables=(table_md[:6000],),
    )


def _parse_espn_standings_json(data: dict, label: str, url: str) -> FallbackHit | None:
    """Parse ESPN's official public JSON standings API into a clean Markdown table."""
    if not isinstance(data, dict):
        return None
    children = data.get("children") or []
    groups = children if isinstance(children, list) and children else [data]
    entries = []
    season_label = ""
    for group in groups:
        if not isinstance(group, dict):
            continue
        standings = group.get("standings") or {}
        if not season_label:
            season_label = _clean_ws(str(standings.get("seasonDisplayName") or group.get("name") or ""))
        group_entries = standings.get("entries") or []
        if isinstance(group_entries, list):
            for entry in group_entries:
                if isinstance(entry, dict) and isinstance(entry.get("team"), dict):
                    entries.append(entry)
    if len(entries) < 2:
        return None

    def stat_map(entry: dict) -> dict[str, str]:
        out: dict[str, str] = {}
        for st in entry.get("stats") or []:
            if not isinstance(st, dict):
                continue
            key = str(st.get("name") or st.get("abbreviation") or "").lower()
            val = st.get("displayValue")
            if val is None and st.get("value") is not None:
                val = str(st["value"])
            if key and val is not None:
                out[key] = str(val)
        return out

    def sort_key(entry: dict):
        sm = stat_map(entry)
        rank = sm.get("rank")
        if rank and re.fullmatch(r"\d+", rank):
            return (0, int(rank), 0)
        pts = sm.get("points")
        try:
            return (1, -float(pts or 0), -float(sm.get("pointdifferential") or 0))
        except ValueError:
            return (2, 0, 0)

    entries.sort(key=sort_key)
    sample_stats = stat_map(entries[0])
    is_soccer = "draws" in sample_stats or "ties" in sample_stats or "points" in sample_stats
    if is_soccer:
        cols = [("GP", ("gamesplayed", "gp")), ("W", ("wins", "w")), ("D", ("ties", "draws", "d")),
                ("L", ("losses", "l")), ("GD", ("pointdifferential", "gd")), ("Pts", ("points", "p", "pts"))]
    else:
        cols = [("GP", ("gamesplayed", "gp")), ("W", ("wins", "w")), ("L", ("losses", "l")),
                ("PCT", ("winpercent", "pct")), ("GB", ("gamesbehind", "gb"))]

    md_lines = [
        "| Pos | Team | " + " | ".join(h for h, _ in cols) + " |",
        "| --- | --- | " + " | ".join("---" for _ in cols) + " |",
    ]
    summary_lines = []
    for idx, entry in enumerate(entries[:64], 1):
        team_obj = entry.get("team") or {}
        team_name = _clean_ws(str(team_obj.get("displayName") or team_obj.get("shortDisplayName") or team_obj.get("name") or ""))
        if not team_name:
            continue
        sm = stat_map(entry)
        pos = sm.get("rank") if sm.get("rank") and re.fullmatch(r"\d+", sm.get("rank", "")) else str(idx)
        vals = []
        for _, keys in cols:
            v = next((sm[k] for k in keys if k in sm), "-")
            vals.append(v)
        md_lines.append(f"| {pos} | {team_name} | " + " | ".join(vals) + " |")
        if idx <= 8:
            summary_lines.append(f"{pos}. {team_name} (" + ", ".join(f"{h} {v}" for (h, _), v in zip(cols, vals)) + ")")

    if len(md_lines) < 4:
        return None
    title = f"{season_label} {label} Standings".strip()
    table_md = "\n".join(md_lines)
    content = (
        f"{title} (live standings table, {len(md_lines) - 2} teams).\nTop teams: "
        + "; ".join(summary_lines[:8])
        + "\n"
        + table_md
    )
    return FallbackHit(
        title=title[:240],
        url=url,
        content=content[:3200],
        source="espn_standings",
        published_at=datetime.now(timezone.utc),
        extra_tables=(table_md[:6000],),
    )


async def fetch_sports_standings_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
) -> list[FallbackHit]:
    """Fetch live league standings from ESPN's public JSON API (HTML fallback backup)."""
    league = detect_sports_league(query)
    if league is None:
        return []
    label, sport, code, url = league
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4:
        return []

    api_url = f"https://site.api.espn.com/apis/v2/sports/{sport}/{code}/standings"
    data = await _safe_get_json(client, api_url, None, timeout=min(4.5, remaining))
    if isinstance(data, dict):
        hit = _parse_espn_standings_json(data, label, url)
        if hit is not None:
            return [hit]

    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5:
        return []
    html = await _safe_get_text(client, url, None, timeout=min(4.5, remaining))
    if not html:
        return []
    hit = _parse_espn_standings_html(html, label, url)
    return [hit] if hit else []


def _format_scoreboard_events(label: str, events: list, url: str) -> FallbackHit | None:
    if not isinstance(events, list) or not events:
        return None
    now = datetime.now(timezone.utc)
    rows: list[tuple[datetime | None, str, str, str]] = []
    lines: list[str] = [f"Live & upcoming {label} scoreboard/schedule:"]
    for ev in events[:12]:
        if not isinstance(ev, dict):
            continue
        ev_date = _parse_date(ev.get("date"))
        name = _clean_ws(str(ev.get("name") or ev.get("shortName") or ""))
        comps = ev.get("competitions") or []
        comp = comps[0] if comps and isinstance(comps[0], dict) else {}
        status_obj = ((comp.get("status") or {}).get("type") or {})
        status_txt = _clean_ws(str(status_obj.get("shortDetail") or status_obj.get("detail") or status_obj.get("description") or ""))
        state = str(status_obj.get("state") or "").lower()
        competitors = comp.get("competitors") or []
        score_parts = []
        if competitors and state in {"in", "post"}:
            for c in competitors[:2]:
                if isinstance(c, dict):
                    cname = _clean_ws(str((c.get("team") or c.get("athlete") or {}).get("shortDisplayName")
                                          or (c.get("team") or c.get("athlete") or {}).get("displayName") or ""))
                    sc = c.get("score")
                    if isinstance(sc, dict):
                        sc = sc.get("displayValue")
                    if cname and sc not in (None, ""):
                        score_parts.append(f"{cname} {sc}")
        match_str = " vs ".join(score_parts) if score_parts else name
        if not match_str:
            continue
        ds = ev_date.strftime("%Y-%m-%d %H:%M UTC") if ev_date else "TBD"
        status_col = status_txt or ("Live" if state == "in" else ("Final" if state == "post" else "Scheduled"))
        rows.append((ev_date, match_str, status_col, label))
        lines.append(f"- {ds}: {match_str} ({status_col})")
    if not rows:
        return None
    table = "\n".join([
        "| Date (UTC) | Match | Status / Score | Competition |",
        "| --- | --- | --- | --- |",
        *[f"| {d.strftime('%Y-%m-%d %H:%M UTC') if d else 'TBD'} | {m} | {s} | {c} |" for d, m, s, c in rows[:10]],
    ])
    lines.append(table)
    return FallbackHit(
        title=f"{label} Live Scores & Upcoming Fixtures"[:240],
        url=url,
        content="\n".join(lines)[:3000],
        source="espn_scoreboard",
        published_at=now,
        extra_tables=(table,),
    )


async def fetch_sports_scoreboard_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
) -> list[FallbackHit]:
    """Fetch live scores, recent results, and upcoming fixtures from ESPN's public scoreboard API."""
    q = (query or "").strip()
    targets: list[tuple[str, str, str, str]] = []
    league = detect_sports_league(q)
    if league is not None:
        targets.append(league)
    elif re.search(r"\b(?:f1|formula\s*1|formula\s+one)\b", q, re.I):
        targets.append(("Formula 1", "racing", "f1", "https://www.espn.com/f1/schedule"))
    elif re.search(r"\b(?:cricket|ipl)\b", q, re.I):
        targets.append(("Cricket", "cricket", "8048", "https://www.espncricinfo.com/live-cricket-score"))
    elif re.search(r"\b(?:football|soccer)\b", q, re.I):
        targets.extend([
            ("Premier League", "soccer", "eng.1", "https://www.espn.com/soccer/scoreboard/_/league/eng.1"),
            ("La Liga", "soccer", "esp.1", "https://www.espn.com/soccer/scoreboard/_/league/esp.1"),
            ("Serie A", "soccer", "ita.1", "https://www.espn.com/soccer/scoreboard/_/league/ita.1"),
            ("UEFA Champions League", "soccer", "uefa.champions", "https://www.espn.com/soccer/scoreboard/_/league/uefa.champions"),
        ])
    else:
        targets.extend([
            ("Premier League", "soccer", "eng.1", "https://www.espn.com/soccer/scoreboard/_/league/eng.1"),
            ("La Liga", "soccer", "esp.1", "https://www.espn.com/soccer/scoreboard/_/league/esp.1"),
            ("NBA", "basketball", "nba", "https://www.espn.com/nba/scoreboard"),
            ("NFL", "football", "nfl", "https://www.espn.com/nfl/scoreboard"),
        ])

    async def load_one(label: str, sport: str, code: str, url: str) -> FallbackHit | None:
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return None
        api_url = f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{code}/scoreboard"
        data = await _safe_get_json(client, api_url, None, timeout=min(4.5, rem))
        if not isinstance(data, dict):
            return None
        return _format_scoreboard_events(label, data.get("events") or [], url)

    results = await asyncio.gather(*(load_one(*t) for t in targets[:4]), return_exceptions=True)
    return [hit for hit in results if isinstance(hit, FallbackHit)]


_ESPN_TEAMS_CACHE = _TTLCache(max_entries=32, ttl_seconds=3600.0)


async def _resolve_espn_team(
    client: httpx.AsyncClient,
    team_name: str,
    sport: str,
    code: str,
    deadline: float,
) -> tuple[str, str] | None:
    cache_key = f"{sport}/{code}"
    teams = _ESPN_TEAMS_CACHE.get(cache_key)
    if teams is None:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.5:
            return None
        data = await _safe_get_json(
            client,
            f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{code}/teams",
            {"limit": 100},
            timeout=min(4.0, remaining),
        )
        extracted = []
        for sp in (data or {}).get("sports") or [] if isinstance(data, dict) else []:
            for lg in sp.get("leagues") or []:
                for item in lg.get("teams") or []:
                    t = item.get("team") if isinstance(item, dict) else None
                    if isinstance(t, dict) and re.fullmatch(r"[0-9]{1,12}", str(t.get("id"))):
                        extracted.append((
                            str(t["id"]),
                            str(t.get("displayName") or t.get("name") or ""),
                            str(t.get("shortDisplayName") or ""),
                            str(t.get("location") or ""),
                        ))
        if extracted:
            teams = extracted
            _ESPN_TEAMS_CACHE.set(cache_key, teams)
    if not teams:
        return None
    target = team_name.casefold()
    for tid, display, short, _ in teams:
        if target in {display.casefold(), short.casefold()}:
            return tid, display or team_name
    for tid, display, short, loc in teams:
        hay = f"{display} {short} {loc}".lower()
        if re.search(rf"\b{re.escape(target)}\b", hay):
            return tid, display or team_name
    return None


async def fetch_sports_team_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
) -> list[FallbackHit]:
    """Fetch upcoming fixtures, recent results, and official team news from ESPN JSON API."""
    info = detect_sports_team(query)
    if info is None or other_squad(query):
        return []
    team_name, sport, code = info
    resolved = await _resolve_espn_team(client, team_name, sport, code, deadline)
    if resolved is None:
        return []
    team_id, display_name = resolved
    now = datetime.now(timezone.utc)
    fixtures = wants_fixture(query)
    league = detect_sports_league(query)
    schedule_code = code
    results_only = bool(not fixtures and re.search(r"\b(?:latest|last|recent|result|results|finished)\b", query, re.I))
    if fixtures or results_only:
        # Resolve the club in its domestic league, then fetch the requested
        # competition or all competitions (a cup tie can precede a league game).
        schedule_code = league[2] if league and league[1] == sport else "all"

    async def load_schedule():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.5:
            return []
        data = await _safe_get_json(
            client,
            f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{schedule_code}/teams/{team_id}/schedule",
            {"fixture": "true"} if fixtures else None,
            timeout=min(4.5, rem),
        )
        events = (data or {}).get("events") if isinstance(data, dict) else None
        if not isinstance(events, list):
            return []
        upcoming = []
        recent = []
        for ev in events:
            if not isinstance(ev, dict):
                continue
            ev_date = _parse_date(ev.get("date"))
            name = _clean_ws(str(ev.get("name") or ev.get("shortName") or ""))
            comps = ev.get("competitions") or []
            comp = comps[0] if isinstance(comps, list) and comps and isinstance(comps[0], dict) else {}
            status = comp.get("status") or ev.get("status") or {}
            status_obj = status.get("type", {}) if isinstance(status, dict) else {}
            if not name or not isinstance(status_obj, dict):
                continue
            completed = status_obj.get("completed") or status_obj.get("state") == "post"
            event_league = ev.get("league") or {}
            if not isinstance(event_league, dict):
                continue
            league_name = _clean_ws(str(event_league.get("name") or ""))
            if results_only and (not completed or not ev_date or ev_date > now):
                continue
            if fixtures:
                if (completed or not ev_date or ev_date <= now or status_obj.get("state") == "in"
                        or re.search(r"cancel|postpon|suspend|abandon", str(status_obj), re.I)):
                    continue
            if fixtures or results_only:
                event_code = str(event_league.get("slug") or "").lower()
                if league and ((event_code and event_code != league[2])
                               or (league_name and not event_code and detect_sports_league(league_name) != league)):
                    continue
            venue_obj = comp.get("venue") or {}
            venue = _clean_ws(str(venue_obj.get("fullName") or "")) if isinstance(venue_obj, dict) else ""
            score_note = ""
            competitors = comp.get("competitors") or []
            if not isinstance(competitors, list):
                continue
            if fixtures or results_only:
                ids = {str(c["team"]["id"]) for c in competitors if isinstance(c, dict)
                       and isinstance(c.get("team"), dict) and c["team"].get("id")}
                if ids and team_id not in ids:
                    continue
                if not ids and not any(label.casefold() in name.casefold() for label in (display_name, team_name)):
                    continue
            if completed and len(competitors) == 2:
                parts = []
                for c in competitors:
                    if isinstance(c, dict) and isinstance(c.get("team"), dict):
                        cname = _clean_ws(str((c.get("team") or {}).get("shortDisplayName") or (c.get("team") or {}).get("displayName") or ""))
                        sc = c.get("score")
                        sc_val = sc.get("displayValue") if isinstance(sc, dict) else sc
                        if cname and re.fullmatch(r"\d{1,3}", str(sc_val)):
                            parts.append(f"{cname} {sc_val}")
                if len(parts) == 2:
                    score_note = " | ".join(parts)
            if results_only and not score_note:
                continue
            row = (ev_date, name, league_name, venue, score_note, ev.get("timeValid") is not False)
            if completed:
                recent.append(row)
            elif ev_date is None or ev_date >= now - timedelta(hours=4):
                upcoming.append(row)

        upcoming.sort(key=lambda r: r[0] or datetime.max.replace(tzinfo=timezone.utc))
        recent.sort(key=lambda r: r[0] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        out = []
        lines = []
        tables = []
        if upcoming:
            tbl = ["| Date (UTC) | Fixture | Competition |", "| --- | --- | --- |"]
            lines.append(f"Upcoming {display_name} fixtures:")
            for ev_date, name, league_name, venue, _, time_valid in upcoming[:6]:
                fmt = "%Y-%m-%d %H:%M UTC" if time_valid else "%Y-%m-%d (time TBD)"
                ds = ev_date.strftime(fmt) if ev_date else "TBD"
                comp_label = league_name or (league[0] if league else "Not specified")
                loc_str = f" ({venue})" if venue else ""
                lines.append(f"- {ds}: {name} [{comp_label}]{loc_str}")
                tbl.append(f"| {ds} | {name} | {comp_label} |")
            tables.append("\n".join(tbl))
        if recent:
            lines.append(f"Recent {display_name} results:")
            for ev_date, name, league_name, _, score_note, _ in recent[:4]:
                ds = ev_date.strftime("%Y-%m-%d") if ev_date else ""
                label_txt = score_note or name
                lines.append(f"- {ds}: {label_txt}" + (f" [{league_name}]" if league_name else ""))
        if lines:
            out.append(FallbackHit(
                title=f"{display_name} Results" if results_only else f"{display_name} Fixtures & Schedule (Football)"[:240],
                url=f"https://www.espn.com/{sport}/team/{'results' if results_only else 'fixtures'}/_/id/{team_id}",
                content="\n".join(lines)[:2800],
                source="espn_schedule",
                published_at=now,
                extra_facts=(upcoming[0][1],) if upcoming else (),
                extra_tables=tuple(tables),
            ))
        return out

    async def load_news():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.5:
            return []
        data = await _safe_get_json(
            client,
            f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{code}/news",
            {"team": team_id, "limit": 6},
            timeout=min(4.0, rem),
        )
        articles = (data or {}).get("articles") if isinstance(data, dict) else None
        if not isinstance(articles, list):
            return []
        out = []
        for art in articles[:6]:
            if not isinstance(art, dict):
                continue
            headline = _clean_ws(str(art.get("headline") or ""))
            desc = _clean_ws(str(art.get("description") or ""))
            pub = _parse_date(art.get("published"))
            link = ""
            links = art.get("links") or {}
            if isinstance(links, dict):
                web = links.get("web") or {}
                if isinstance(web, dict):
                    link = str(web.get("href") or "")
            if headline and link and is_safe_public_url(link):
                out.append(FallbackHit(
                    title=headline[:240],
                    url=link,
                    content=f"{headline}. {desc[:600]}" if desc else headline,
                    source="espn_news",
                    published_at=pub,
                    author="ESPN",
                ))
        return out

    if fixtures and not re.search(r"\bnews\b", query, re.I):
        return await load_schedule()
    batches = await asyncio.gather(load_schedule(), load_news(), return_exceptions=True)
    return [h for b in batches if isinstance(b, list) for h in b]


async def _fetch_coingecko_price(
    client: httpx.AsyncClient,
    cg_id: str | None,
    symbol: str,
    deadline: float,
) -> FallbackHit | None:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5:
        return None
    if not cg_id:
        search = await _safe_get_json(
            client,
            "https://api.coingecko.com/api/v3/search",
            {"query": symbol},
            timeout=min(3.5, remaining),
        )
        coins = (search or {}).get("coins") if isinstance(search, dict) else None
        if isinstance(coins, list) and coins:
            exact = [c for c in coins if isinstance(c, dict) and str(c.get("symbol") or "").upper() == symbol.upper()]
            chosen = exact[0] if exact else coins[0]
            cg_id = str(chosen.get("id") or "")
    if not cg_id:
        return None

    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4:
        return None
    markets = await _safe_get_json(
        client,
        "https://api.coingecko.com/api/v3/coins/markets",
        {
            "vs_currency": "usd",
            "ids": cg_id,
            "price_change_percentage": "24h,7d",
        },
        timeout=min(4.0, remaining),
    )
    if isinstance(markets, list) and markets and isinstance(markets[0], dict):
        m = markets[0]
        name = _clean_ws(str(m.get("name") or symbol))
        sym = str(m.get("symbol") or symbol).upper()
        price = m.get("current_price")
        if price is None:
            return None
        chg24 = m.get("price_change_percentage_24h")
        chg7d = m.get("price_change_percentage_7d_in_currency")
        mcap = m.get("market_cap")
        vol = m.get("total_volume")
        hi24 = m.get("high_24h")
        lo24 = m.get("low_24h")
        rank = m.get("market_cap_rank")
        updated = _parse_date(m.get("last_updated")) or datetime.now(timezone.utc)
        fmt_price = f"${price:,.4f}" if isinstance(price, (int, float)) and price < 10 else f"${price:,.2f}"
        chg24_s = f"{chg24:+.2f}%" if isinstance(chg24, (int, float)) else "n/a"
        chg7d_s = f"{chg7d:+.2f}%" if isinstance(chg7d, (int, float)) else "n/a"
        mcap_s = f"${mcap:,.0f}" if isinstance(mcap, (int, float)) else "n/a"
        vol_s = f"${vol:,.0f}" if isinstance(vol, (int, float)) else "n/a"
        range_s = f"${lo24:,.4f} to ${hi24:,.4f}" if isinstance(lo24, (int, float)) and isinstance(hi24, (int, float)) and hi24 < 10 else (
            f"${lo24:,.2f} to ${hi24:,.2f}" if isinstance(lo24, (int, float)) and isinstance(hi24, (int, float)) else "n/a"
        )
        table = "\n".join([
            "| Metric | Value |",
            "| --- | --- |",
            f"| Price (USD) | {fmt_price} |",
            f"| 24h Change | {chg24_s} |",
            f"| 7d Change | {chg7d_s} |",
            f"| Market Cap | {mcap_s} |",
            f"| 24h Volume | {vol_s} |",
            f"| 24h Range | {range_s} |",
        ])
        rank_note = f" (Rank #{rank})" if rank else ""
        content = (
            f"Live market data for {name} ({sym}){rank_note}: {fmt_price} USD, "
            f"24h change {chg24_s}, 7d change {chg7d_s}, market cap {mcap_s}, "
            f"24h volume {vol_s}, 24h range {range_s}.\n{table}"
        )
        return FallbackHit(
            title=f"{name} ({sym}) Live Price: {fmt_price}"[:240],
            url=f"https://www.coingecko.com/en/coins/{quote(cg_id, safe='-')}",
            content=content[:2000],
            source="coingecko_api",
            published_at=updated,
            extra_tables=(table,),
        )
    return None


async def _fetch_exchange_spot_price(
    client: httpx.AsyncClient,
    symbol: str,
    label: str,
    deadline: float,
) -> list[FallbackHit]:
    sym = symbol.upper()
    hits = []

    async def coinbase():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return None
        data = await _safe_get_json(
            client,
            f"https://api.coinbase.com/v2/prices/{quote(sym, safe='')}-USD/spot",
            None,
            timeout=min(3.5, rem),
        )
        amt = ((data or {}).get("data") or {}).get("amount") if isinstance(data, dict) else None
        if amt is None:
            return None
        try:
            price = float(amt)
        except ValueError:
            return None
        fmt = f"${price:,.4f}" if price < 10 else f"${price:,.2f}"
        return FallbackHit(
            title=f"{label} Spot Price (Coinbase): {fmt}"[:240],
            url=f"https://www.coinbase.com/price/{quote(sym.lower(), safe='-')}",
            content=f"Live spot price for {label} on Coinbase: {fmt} USD.",
            source="coinbase_api",
            published_at=datetime.now(timezone.utc),
        )

    async def binance():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return None
        data = await _safe_get_json(
            client,
            "https://api.binance.com/api/v3/ticker/24hr",
            {"symbol": f"{sym}USDT"},
            timeout=min(3.5, rem),
        )
        if not isinstance(data, dict) or data.get("lastPrice") is None:
            return None
        try:
            price = float(data["lastPrice"])
            chg = float(data.get("priceChangePercent") or 0)
            hi = float(data.get("highPrice") or 0)
            lo = float(data.get("lowPrice") or 0)
            vol = float(data.get("quoteVolume") or 0)
        except ValueError:
            return None
        fmt = f"${price:,.4f}" if price < 10 else f"${price:,.2f}"
        table = "\n".join([
            "| Metric | Value |",
            "| --- | --- |",
            f"| Price (USDT) | {fmt} |",
            f"| 24h Change | {chg:+.2f}% |",
            f"| 24h Range | ${lo:,.4f} to ${hi:,.4f} |" if hi < 10 else f"| 24h Range | ${lo:,.2f} to ${hi:,.2f} |",
            f"| 24h Quote Volume | ${vol:,.0f} |",
        ])
        return FallbackHit(
            title=f"{label} Price (Binance): {fmt} ({chg:+.2f}%)"[:240],
            url=f"https://www.binance.com/en/trade/{quote(sym, safe='')}_USDT",
            content=f"Live {label} market data on Binance: {fmt} USDT, 24h change {chg:+.2f}%, 24h quote volume ${vol:,.0f}.\n{table}",
            source="binance_api",
            published_at=datetime.now(timezone.utc),
            extra_tables=(table,),
        )

    async def kraken():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return None
        data = await _safe_get_json(
            client,
            "https://api.kraken.com/0/public/Ticker",
            {"pair": f"{sym}USD"},
            timeout=min(3.5, rem),
        )
        result = (data or {}).get("result") if isinstance(data, dict) else None
        if not isinstance(result, dict) or not result:
            return None
        pair_obj = next(iter(result.values()), None)
        if not isinstance(pair_obj, dict) or not pair_obj.get("c"):
            return None
        try:
            price = float(pair_obj["c"][0])
            hi = float(pair_obj["h"][1]) if pair_obj.get("h") else None
            lo = float(pair_obj["l"][1]) if pair_obj.get("l") else None
        except (ValueError, IndexError, TypeError):
            return None
        fmt = f"${price:,.4f}" if price < 10 else f"${price:,.2f}"
        extra = f" 24h range ${lo:,.4f} to ${hi:,.4f}." if lo is not None and hi is not None else ""
        return FallbackHit(
            title=f"{label} Price (Kraken): {fmt}"[:240],
            url=f"https://www.kraken.com/prices/{quote(sym.lower(), safe='-')}",
            content=f"Live {label} price on Kraken: {fmt} USD.{extra}",
            source="kraken_api",
            published_at=datetime.now(timezone.utc),
        )

    results = await asyncio.gather(coinbase(), binance(), kraken(), return_exceptions=True)
    for res in results:
        if isinstance(res, FallbackHit):
            hits.append(res)
    return hits


async def _fetch_yahoo_finance_price(
    client: httpx.AsyncClient,
    symbol: str,
    label: str,
    deadline: float,
) -> FallbackHit | None:
    rem = deadline - asyncio.get_running_loop().time()
    if rem <= 0.4:
        return None
    data = await _safe_get_json(
        client,
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='^=.')}",
        {"range": "5d", "interval": "1d"},
        timeout=min(4.0, rem),
    )
    chart = ((data or {}).get("chart") or {}).get("result") if isinstance(data, dict) else None
    if not isinstance(chart, list) or not chart or not isinstance(chart[0], dict):
        return None
    meta = chart[0].get("meta") or {}
    price = meta.get("regularMarketPrice")
    if price is None:
        return None
    prev = meta.get("chartPreviousClose") or meta.get("previousClose")
    ccy = str(meta.get("currency") or "USD")
    exch = str(meta.get("exchangeName") or "")
    mkt_time = _parse_date(meta.get("regularMarketTime")) or datetime.now(timezone.utc)
    hi = meta.get("regularMarketDayHigh")
    lo = meta.get("regularMarketDayLow")
    chg_s = "n/a"
    if isinstance(prev, (int, float)) and prev:
        pct = (price - prev) / prev * 100.0
        chg_s = f"{pct:+.2f}%"
    fmt = f"{price:,.4f} {ccy}" if isinstance(price, (int, float)) and price < 10 else f"{price:,.2f} {ccy}"
    range_s = f"{lo:,.2f} to {hi:,.2f} {ccy}" if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) else "n/a"
    table = "\n".join([
        "| Metric | Value |",
        "| --- | --- |",
        f"| Price | {fmt} |",
        f"| Change vs Prev Close | {chg_s} |",
        f"| Day Range | {range_s} |",
    ])
    exch_note = f" ({exch})" if exch else ""
    return FallbackHit(
        title=f"{label} Live Quote: {fmt}{exch_note}"[:240],
        url=f"https://finance.yahoo.com/quote/{quote(symbol, safe='^=.')}",
        content=f"Live market quote for {label}{exch_note}: {fmt}, change {chg_s}, day range {range_s}.\n{table}",
        source="yahoo_finance",
        published_at=mkt_time,
        extra_tables=(table,),
    )


async def fetch_market_overview_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
) -> list[FallbackHit]:
    """Fetch broad crypto and equity market stats and trending movers from keyless APIs."""
    scope = detect_market_overview_query(query) or "both"
    now = datetime.now(timezone.utc)
    tasks = []

    async def load_crypto_global():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return None
        data = await _safe_get_json(
            client, "https://api.coingecko.com/api/v3/global", None, timeout=min(4.0, rem),
        )
        g = (data or {}).get("data") if isinstance(data, dict) else None
        if not isinstance(g, dict):
            return None
        mcap_usd = (g.get("total_market_cap") or {}).get("usd")
        vol_usd = (g.get("total_volume") or {}).get("usd")
        chg24 = g.get("market_cap_change_percentage_24h_usd")
        dom = g.get("market_cap_percentage") or {}
        btc_dom = dom.get("btc")
        eth_dom = dom.get("eth")
        active = g.get("active_cryptocurrencies")
        if mcap_usd is None:
            return None
        mcap_s = f"${mcap_usd / 1e12:,.2f}T" if mcap_usd >= 1e12 else f"${mcap_usd:,.0f}"
        vol_s = f"${vol_usd / 1e9:,.2f}B" if isinstance(vol_usd, (int, float)) and vol_usd >= 1e9 else (f"${vol_usd:,.0f}" if isinstance(vol_usd, (int, float)) else "n/a")
        chg_s = f"{chg24:+.2f}%" if isinstance(chg24, (int, float)) else "n/a"
        btc_s = f"{btc_dom:.1f}%" if isinstance(btc_dom, (int, float)) else "n/a"
        eth_s = f"{eth_dom:.1f}%" if isinstance(eth_dom, (int, float)) else "n/a"
        table = "\n".join([
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total Market Cap | {mcap_s} |",
            f"| 24h Market Cap Change | {chg_s} |",
            f"| 24h Volume | {vol_s} |",
            f"| BTC Dominance | {btc_s} |",
            f"| ETH Dominance | {eth_s} |",
        ])
        active_note = f", {active:,} active coins" if isinstance(active, int) else ""
        return FallbackHit(
            title=f"Global Crypto Market Stats: {mcap_s} ({chg_s})",
            url="https://www.coingecko.com/en/global-charts",
            content=(
                f"Global crypto market cap {mcap_s} ({chg_s} 24h), 24h volume {vol_s}, "
                f"BTC dominance {btc_s}, ETH dominance {eth_s}{active_note}.\n{table}"
            )[:2200],
            source="coingecko_global",
            published_at=now,
            extra_tables=(table,),
        )

    async def load_crypto_trending():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return None
        data = await _safe_get_json(
            client, "https://api.coingecko.com/api/v3/search/trending", None, timeout=min(4.0, rem),
        )
        coins = (data or {}).get("coins") if isinstance(data, dict) else None
        if not isinstance(coins, list) or not coins:
            return None
        rows = []
        lines = ["Trending cryptocurrencies (CoinGecko):"]
        for entry in coins[:7]:
            item = (entry or {}).get("item") if isinstance(entry, dict) else None
            if not isinstance(item, dict):
                continue
            name = _clean_ws(str(item.get("name") or ""))
            sym = _clean_ws(str(item.get("symbol") or "")).upper()
            rank = item.get("market_cap_rank") or "-"
            price = ((item.get("data") or {}).get("price"))
            price_s = f"${price:,.4f}" if isinstance(price, (int, float)) and price < 10 else (f"${price:,.2f}" if isinstance(price, (int, float)) else "n/a")
            if name and sym:
                rows.append(f"| {name} ({sym}) | #{rank} | {price_s} |")
                lines.append(f"- {name} ({sym}): rank #{rank}, price {price_s}")
        if not rows:
            return None
        table = "\n".join(["| Coin | Rank | Price |", "| --- | --- | --- |", *rows])
        return FallbackHit(
            title="Trending Crypto Movers (CoinGecko)",
            url="https://www.coingecko.com/en/highlights/trending-crypto",
            content=("\n".join(lines) + "\n" + table)[:2200],
            source="coingecko_trending",
            published_at=now,
            extra_tables=(table,),
        )

    async def load_stocks_overview():
        indices = (
            ("^GSPC", "S&P 500"),
            ("^IXIC", "NASDAQ Composite"),
            ("^DJI", "Dow Jones"),
            ("^NSEI", "NIFTY 50"),
        )
        quotes = await asyncio.gather(
            *(_fetch_yahoo_finance_price(client, sym, lbl, deadline) for sym, lbl in indices),
            return_exceptions=True,
        )
        return [q for q in quotes if isinstance(q, FallbackHit)]

    async def load_stocks_trending():
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return None
        data = await _safe_get_json(
            client, "https://query1.finance.yahoo.com/v1/finance/trending/US", None, timeout=min(4.0, rem),
        )
        result = ((data or {}).get("finance") or {}).get("result") if isinstance(data, dict) else None
        quotes = (result[0].get("quotes") if isinstance(result, list) and result and isinstance(result[0], dict) else None)
        if not isinstance(quotes, list) or not quotes:
            return None
        syms = [str(q.get("symbol") or "").strip() for q in quotes[:10] if isinstance(q, dict) and q.get("symbol")]
        if not syms:
            return None
        return FallbackHit(
            title="Trending US Stocks (Yahoo Finance)",
            url="https://finance.yahoo.com/markets/stocks/trending/",
            content="Trending US stock tickers on Yahoo Finance: " + ", ".join(syms) + ".",
            source="yahoo_trending",
            published_at=now,
        )

    if scope in {"crypto", "both"}:
        tasks.extend([load_crypto_global(), load_crypto_trending()])
    if scope in {"stocks", "both"}:
        tasks.extend([load_stocks_overview(), load_stocks_trending()])

    batches = await asyncio.gather(*tasks, return_exceptions=True)
    hits: list[FallbackHit] = []
    for item in batches:
        if isinstance(item, FallbackHit):
            hits.append(item)
        elif isinstance(item, list):
            hits.extend(item)
    return hits


async def fetch_crypto_market_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
) -> list[FallbackHit]:
    """Fetch live crypto, stock, index, commodity, or FX market data from keyless APIs."""
    market = detect_market_query(query)
    if market is None:
        if detect_market_overview_query(query) is not None:
            return await fetch_market_overview_fallback(client, query, deadline)
        return []
    kind = market["kind"]
    if kind == "fx":
        base, quote_ccy = market["base"], market["quote"]
        rem = deadline - asyncio.get_running_loop().time()
        hits: list[FallbackHit] = []
        if rem > 0.4:
            fx = await _safe_get_json(
                client,
                "https://api.frankfurter.app/latest",
                {"from": base, "to": quote_ccy},
                timeout=min(3.5, rem),
            )
            rate = ((fx or {}).get("rates") or {}).get(quote_ccy) if isinstance(fx, dict) else None
            if isinstance(rate, (int, float)):
                date_str = str(fx.get("date") or "")
                hits.append(FallbackHit(
                    title=f"{base} to {quote_ccy} Exchange Rate: {rate:,.4f}",
                    url="https://www.frankfurter.app/",
                    content=f"1 {base} = {rate:,.4f} {quote_ccy} (ECB reference rate, date {date_str}).",
                    source="frankfurter_fx",
                    published_at=_parse_date(date_str) or datetime.now(timezone.utc),
                ))
        if not hits:
            yf = await _fetch_yahoo_finance_price(client, f"{base}{quote_ccy}=X", f"{base}/{quote_ccy}", deadline)
            if yf is not None:
                hits.append(yf)
        return hits

    if kind == "stock":
        yf = await _fetch_yahoo_finance_price(client, market["symbol"], market["label"], deadline)
        return [yf] if yf is not None else []

    # crypto or crypto_or_stock: query CoinGecko + exchanges in parallel (plus Yahoo backup for ambiguous tickers).
    sym = market["symbol"]
    label = market["label"]
    tasks = [
        _fetch_coingecko_price(client, market.get("coingecko_id"), sym, deadline),
        _fetch_exchange_spot_price(client, sym, label, deadline),
    ]
    if kind == "crypto_or_stock":
        tasks.append(_fetch_yahoo_finance_price(client, sym, label, deadline))
    results = await asyncio.gather(*tasks, return_exceptions=True)
    hits: list[FallbackHit] = []
    for res in results:
        if isinstance(res, FallbackHit):
            hits.append(res)
        elif isinstance(res, list):
            hits.extend(res)
    return hits


def _unwrap_redirect_url(url: str) -> str:
    """Unwrap Bing/Yahoo RSS redirect wrappers to expose the direct publisher URL."""
    if not url:
        return url
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        if host.endswith("bing.com") and "/apiclick" in parsed.path:
            from urllib.parse import parse_qs
            target = parse_qs(parsed.query).get("url", [""])[0]
            if target and is_safe_public_url(target):
                return target
        if "search.yahoo.com" in host or host.endswith("r.search.yahoo.com"):
            from urllib.parse import unquote
            m = re.search(r"/RU=([^/]+)/RK=", parsed.path)
            if m:
                target = unquote(m.group(1))
                if target and is_safe_public_url(target):
                    return target
        if host.endswith("google.com") and parsed.path == "/url":
            from urllib.parse import parse_qs
            qs = parse_qs(parsed.query)
            target = (qs.get("q") or qs.get("url") or [""])[0]
            if target and is_safe_public_url(target):
                return target
    except ValueError:
        pass
    return url


async def fetch_bing_news_rss_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 8,
) -> list[FallbackHit]:
    """Search Bing News RSS (keyless) and unwrap direct publisher URLs for crawling."""
    remaining = deadline - asyncio.get_running_loop().time()
    q = (query or "").strip()
    if remaining <= 0.5 or not q:
        return []
    xml_text = await _safe_get_text(
        client,
        "https://www.bing.com/news/search",
        {"q": q, "format": "rss", "setlang": "en"},
        timeout=min(4.5, remaining),
    )
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    hits = []
    for item in root.findall(".//item")[:limit]:
        title = _clean_ws(unescape(item.findtext("title", "")))
        raw_link = _clean_ws(item.findtext("link", ""))
        link = _unwrap_redirect_url(raw_link)
        desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", ""))))
        pub = _parse_date(item.findtext("pubDate", ""))
        source_el = item.find("{http://www.bing.com/news}Source")
        publisher = _clean_ws(unescape(source_el.text)) if source_el is not None and source_el.text else ""
        if title and link and is_safe_public_url(link):
            content = desc[:1000] if desc else title
            if publisher and publisher.lower() not in content.lower():
                content = f"{content} (via {publisher})"
            hits.append(FallbackHit(
                title=title[:240],
                url=link,
                content=content[:1200],
                source="bing_news_rss",
                published_at=pub,
                author=publisher[:80],
            ))
    return hits


async def fetch_yahoo_news_rss_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 8,
) -> list[FallbackHit]:
    """Search Yahoo News RSS (keyless) and unwrap direct publisher URLs for crawling."""
    remaining = deadline - asyncio.get_running_loop().time()
    q = (query or "").strip()
    if remaining <= 0.5 or not q:
        return []
    xml_text = await _safe_get_text(
        client,
        "https://news.search.yahoo.com/rss",
        {"p": q},
        timeout=min(4.5, remaining),
    )
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    hits = []
    for item in root.findall(".//item")[:limit]:
        title = _clean_ws(unescape(item.findtext("title", "")))
        raw_link = _clean_ws(item.findtext("link", ""))
        link = _unwrap_redirect_url(raw_link)
        desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", ""))))
        pub = _parse_date(item.findtext("pubDate", ""))
        source_el = item.find("source")
        publisher = _clean_ws(unescape(source_el.text)) if source_el is not None and source_el.text else ""
        if title and link and is_safe_public_url(link):
            content = desc[:1000] if desc else title
            if publisher and publisher.lower() not in content.lower():
                content = f"{content} (via {publisher})"
            hits.append(FallbackHit(
                title=title[:240],
                url=link,
                content=content[:1200],
                source="yahoo_news_rss",
                published_at=pub,
                author=publisher[:80],
            ))
    return hits


async def fetch_duckduckgo_instant_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 4,
) -> list[FallbackHit]:
    """Query DuckDuckGo's keyless Instant Answer JSON API (zero CAPTCHA)."""
    remaining = deadline - asyncio.get_running_loop().time()
    q = (query or "").strip()
    if remaining <= 0.4 or not q:
        return []
    data = await _safe_get_json(
        client,
        "https://api.duckduckgo.com/",
        {"q": q, "format": "json", "no_html": "1", "skip_disambig": "1"},
        timeout=min(3.5, remaining),
    )
    if not isinstance(data, dict):
        return []
    hits = []
    abstract = _clean_ws(str(data.get("AbstractText") or ""))
    abstract_url = str(data.get("AbstractURL") or "").strip()
    heading = _clean_ws(str(data.get("Heading") or q))
    if abstract and abstract_url and is_safe_public_url(abstract_url):
        hits.append(FallbackHit(
            title=heading[:240],
            url=abstract_url,
            content=abstract[:1400],
            source="ddg_instant",
        ))
    answer = _clean_ws(str(data.get("Answer") or ""))
    if answer and not abstract:
        ans_url = abstract_url if (abstract_url and is_safe_public_url(abstract_url)) else "https://duckduckgo.com/"
        hits.append(FallbackHit(
            title=f"{heading}: {answer}"[:240],
            url=ans_url,
            content=answer[:1000],
            source="ddg_instant",
        ))
    for topic in data.get("RelatedTopics") or []:
        if len(hits) >= limit:
            break
        if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
            url = str(topic["FirstURL"])
            if is_safe_public_url(url) and "duckduckgo.com/" not in url:
                txt = _clean_ws(str(topic["Text"]))
                hits.append(FallbackHit(
                    title=txt[:120],
                    url=url,
                    content=txt[:800],
                    source="ddg_instant",
                ))
    return hits[:limit]


async def fetch_publisher_rss_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    *,
    section: str = "world",
    limit: int = 8,
) -> list[FallbackHit]:
    """Fetch recent articles concurrently from diverse open publisher RSS feeds for a section."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.6:
        return []
    feeds = _PUBLISHER_RSS_FEEDS.get(section, _PUBLISHER_RSS_FEEDS["world"])

    async def load_feed(name: str, feed_url: str):
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return []
        xml_text = await _safe_get_text(client, feed_url, None, timeout=min(3.8, rem))
        if not xml_text:
            return []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []
        out = []
        items = root.findall(".//item")
        if not items:
            # Handle RDF RSS 1.0 (e.g. DW News)
            rdf_ns = {"rss": "http://purl.org/rss/1.0/", "dc": "http://purl.org/dc/elements/1.1/"}
            for item in root.findall("rss:item", rdf_ns)[:10]:
                t = _clean_ws(unescape(item.findtext("rss:title", "", rdf_ns)))
                link = _clean_ws(item.findtext("rss:link", "", rdf_ns))
                desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", item.findtext("rss:description", "", rdf_ns))))
                pub = _parse_date(item.findtext("dc:date", "", rdf_ns))
                if t and link and is_safe_public_url(link):
                    out.append(FallbackHit(
                        title=t[:240],
                        url=link,
                        content=f"{t}. {desc[:500]}" if desc else t,
                        source="publisher_rss",
                        published_at=pub,
                        author=name,
                        figures=_feed_figures(item, t, base_url=link or feed_url),
                    ))
        if items:
            for item in items[:10]:
                t = _clean_ws(unescape(item.findtext("title", "")))
                link = _clean_ws(item.findtext("link", ""))
                if not link:
                    guid = item.find("guid")
                    if guid is not None and guid.get("isPermaLink", "true").lower() == "true":
                        link = _clean_ws(guid.text or "")
                desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", ""))))
                pub = (_parse_date(item.findtext("pubDate", ""))
                       or _parse_date(item.findtext("{http://purl.org/dc/elements/1.1/}date", "")))
                if t and link and is_safe_public_url(link):
                    out.append(FallbackHit(
                        title=t[:240],
                        url=link,
                        content=f"{t}. {desc[:500]}" if desc else t,
                        source="publisher_rss",
                        published_at=pub,
                        author=name,
                        figures=_feed_figures(item, t, base_url=link or feed_url),
                    ))
        elif not out:
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns)[:10]:
                t = _clean_ws(unescape(entry.findtext("atom:title", "", ns)))
                link = next((el.get("href") for el in entry.findall("atom:link", ns)
                             if el.get("rel", "alternate") == "alternate" and el.get("href")
                             and el.get("type", "text/html") in {"text/html", "application/xhtml+xml"}), "")
                if link:
                    try:
                        link = urljoin(feed_url, link.strip())
                    except ValueError:
                        continue
                desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", entry.findtext("atom:summary", "", ns) or entry.findtext("atom:content", "", ns))))
                pub = _parse_date(entry.findtext("atom:published", "", ns) or entry.findtext("atom:updated", "", ns))
                if t and link and is_safe_public_url(link):
                    out.append(FallbackHit(
                        title=t[:240],
                        url=link,
                        content=f"{t}. {desc[:500]}" if desc else t,
                        source="publisher_rss",
                        published_at=pub,
                        author=name,
                        figures=_feed_figures(entry, t, base_url=link or feed_url),
                    ))
        return out

    batches = await asyncio.gather(*(load_feed(n, u) for n, u in feeds), return_exceptions=True)
    # Take each publisher's lead story before its second item. Flattening
    # entire batches first lets a single busy feed exhaust the result limit.
    feeds_with_hits = [batch for batch in batches if isinstance(batch, list)]
    combined = [hit for row in zip_longest(*feeds_with_hits) for hit in row if hit]
    if query:
        q_terms = set(_tokenize(query)) - {"news", "today", "latest", "tech", "technology", "sport", "sports", "football", "world", "business", "science", "related"}
        if q_terms:
            combined.sort(
                key=lambda h: len(q_terms & set(_tokenize(f"{h.title} {h.content}"))),
                reverse=True,
            )
    return combined[:limit]


async def fetch_hn_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    *,
    recent: bool = False,
    limit: int = 6,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    endpoint = (
        "https://hn.algolia.com/api/v1/search_by_date"
        if recent
        else "https://hn.algolia.com/api/v1/search"
    )
    data = await _safe_get_json(
        client,
        endpoint,
        {"query": query, "tags": "story", "hitsPerPage": limit * 2 if recent else limit},
        timeout=min(4.5, remaining),
    )
    raw_hits = data.get("hits") if isinstance(data, dict) else None
    if not isinstance(raw_hits, list):
        return []
    hits = []
    for item in raw_hits:
        if not isinstance(item, dict):
            continue
        title = _clean_ws(str(item.get("title") or ""))
        url = str(item.get("url") or "").strip()
        if not url and item.get("objectID"):
            url = f"https://news.ycombinator.com/item?id={item['objectID']}"
        story_text = _clean_ws(str(item.get("story_text") or ""))
        points = item.get("points")
        comments = item.get("num_comments")
        # For recency-ranked tech news, filter out low-signal spam and Ask/Show HN chatter.
        if recent and (points or 0) < 10 and re.match(r"^(?:Ask|Show|Tell)\s+HN:", title, re.I):
            continue
        if recent and (points or 0) < 5:
            continue
        meta = []
        if points is not None:
            meta.append(f"{points} points")
        if comments is not None:
            meta.append(f"{comments} comments")
        content = story_text or title
        if meta:
            content = f"{content} ({', '.join(meta)})"
        if title and url and is_safe_public_url(url):
            hits.append(FallbackHit(
                title=title[:240],
                url=url,
                content=content[:1200],
                source="hn_algolia",
                published_at=_parse_date(item.get("created_at")),
                author=_clean_ws(str(item.get("author") or ""))[:80],
                extra_facts=(f"hn_id:{item.get('objectID')}",) if item.get("objectID") else (),
            ))
            if len(hits) >= limit:
                break
    # Enrich top 2 HN discussions with real comment text (zero HTML scraping).
    remaining = deadline - asyncio.get_running_loop().time()
    if not recent and hits and remaining > 1.2:
        comment_targets = [h for h in hits if h.extra_facts and h.extra_facts[0].startswith("hn_id:")][:2]
        async def _load_comments(hit: FallbackHit):
            item_id = hit.extra_facts[0].split(":", 1)[1]
            data_item = await _safe_get_json(
                client,
                f"https://hn.algolia.com/api/v1/items/{item_id}",
                None,
                timeout=min(2.5, max(0.5, deadline - asyncio.get_running_loop().time())),
            )
            children = data_item.get("children") if isinstance(data_item, dict) else None
            if not isinstance(children, list):
                return hit
            snippets = []
            for child in children[:6]:
                if not isinstance(child, dict):
                    continue
                raw_txt = _clean_ws(re.sub(r"<[^>]+>", " ", str(child.get("text") or "")))
                if len(raw_txt) >= 35:
                    snippets.append(f"Comment: {raw_txt[:260]}")
                if len(snippets) >= 2:
                    break
            if not snippets:
                return FallbackHit(hit.title, hit.url, hit.content, hit.source, hit.published_at, hit.author)
            return FallbackHit(
                hit.title,
                hit.url,
                (hit.content + "\n" + "\n".join(snippets))[:1800],
                hit.source,
                hit.published_at,
                hit.author,
            )
        enriched = await asyncio.gather(*(_load_comments(h) for h in comment_targets), return_exceptions=True)
        by_url = {h.url: res for h, res in zip(comment_targets, enriched) if isinstance(res, FallbackHit)}
        hits = [
            by_url.get(h.url, FallbackHit(h.title, h.url, h.content, h.source, h.published_at, h.author))
            for h in hits
        ]
    else:
        hits = [FallbackHit(h.title, h.url, h.content, h.source, h.published_at, h.author) for h in hits]
    return hits


async def fetch_github_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 4,
) -> list[FallbackHit]:
    """Search public repositories via GitHub's keyless REST API."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5 or not query:
        return []
    data = await _safe_get_json(
        client,
        "https://api.github.com/search/repositories",
        {"q": query[:200], "sort": "stars", "per_page": limit},
        timeout=min(4.0, remaining),
    )
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    hits = []
    for repo in items[:limit]:
        if not isinstance(repo, dict):
            continue
        full_name = str(repo.get("full_name") or "")
        url = str(repo.get("html_url") or "")
        desc = _clean_ws(str(repo.get("description") or ""))
        stars = repo.get("stargazers_count", 0)
        lang = str(repo.get("language") or "n/a")
        lic = (repo.get("license") or {}).get("spdx_id") if isinstance(repo.get("license"), dict) else None
        topics = ", ".join(str(t) for t in (repo.get("topics") or [])[:5])
        parts = [f"{full_name}: {desc}" if desc else full_name]
        parts.append(f"Stars: {stars:,}, Language: {lang}" + (f", License: {lic}" if lic else ""))
        if topics:
            parts.append(f"Topics: {topics}")
        if full_name and url and is_safe_public_url(url):
            hits.append(FallbackHit(
                title=f"GitHub: {full_name}"[:240],
                url=url,
                content=". ".join(parts)[:1200],
                source="github_api",
                published_at=_parse_date(repo.get("pushed_at") or repo.get("updated_at")),
            ))
    return hits


async def fetch_package_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
) -> list[FallbackHit]:
    """Fetch official PyPI / npm package metadata (bypasses npmjs.com HTML challenges cleanly)."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5 or not query:
        return []
    tokens = [
        t for t in re.findall(r"[A-Za-z0-9@._/-]{2,40}", query)
        if t.lower() not in {
            "python", "pip", "pypi", "npm", "node", "nodejs", "js", "javascript", "package", "library",
            "module", "version", "latest", "install", "compare", "vs", "versus", "release", "update",
            "what", "about", "tell", "me", "show", "get", "find", "check", "please", "docs",
            "documentation", "info", "is", "the", "of", "for",
        }
    ]
    if not tokens:
        return []
    pkg = tokens[0].lower().strip("._/")
    if not re.fullmatch(r"[@a-z0-9._/-]{2,40}", pkg):
        return []
    lower_q = query.lower()
    explicit_pypi = bool(re.search(r"\b(?:python|pip|pypi|fastapi|litestar|django|flask|httpx|pydantic|pytest)\b", lower_q))
    explicit_npm = bool(re.search(r"\b(?:npm|node|nodejs|javascript|typescript|js|react|vite|next\.?js)\b", lower_q))
    tasks = []
    if explicit_npm:
        tasks.append(("npm", f"https://registry.npmjs.org/{quote(pkg, safe='@')}/latest"))
    if explicit_pypi or not tasks:
        tasks.append(("pypi", f"https://pypi.org/pypi/{quote(pkg, safe='')}/json"))

    hits = []
    for kind, url in tasks[:2]:
        data = await _safe_get_json(client, url, None, timeout=min(3.5, max(0.5, deadline - asyncio.get_running_loop().time())))
        if not isinstance(data, dict):
            continue
        if kind == "pypi" and isinstance(data.get("info"), dict):
            info = data["info"]
            name = str(info.get("name") or pkg)
            ver = str(info.get("version") or "")
            summary = _clean_ws(str(info.get("summary") or ""))
            req_py = str(info.get("requires_python") or "")
            lic = _clean_ws(str(info.get("license") or ""))[:60]
            content = f"PyPI package {name} latest version {ver}. {summary}"
            if req_py:
                content += f" Requires Python {req_py}."
            if lic:
                content += f" License: {lic}."
            hits.append(FallbackHit(
                title=f"PyPI: {name} {ver}"[:240],
                url=f"https://pypi.org/project/{quote(name, safe='')}/",
                content=content[:1000],
                source="pypi_api",
                published_at=datetime.now(timezone.utc),
            ))
            links = info.get("project_urls")
            if isinstance(links, dict):
                docs = next((href for key, href in links.items()
                             if key.casefold() in {"documentation", "docs"} and is_safe_public_url(href)), "")
                if docs:
                    hits.append(FallbackHit(f"{name} documentation", docs, summary or name, "package_docs"))
        elif kind == "npm" and data.get("version"):
            name = str(data.get("name") or pkg)
            ver = str(data.get("version") or "")
            desc = _clean_ws(str(data.get("description") or ""))
            lic = str(data.get("license") or "")[:60]
            content = f"npm package {name} latest version {ver}. {desc}"
            if lic:
                content += f" License: {lic}."
            hits.append(FallbackHit(
                title=f"npm: {name} {ver}"[:240],
                url=f"https://www.npmjs.com/package/{quote(name, safe='@/')}",
                content=content[:1000],
                source="npm_registry",
                published_at=datetime.now(timezone.utc),
            ))
    return hits


_SE_NETWORKS = (
    ("security", r"\b(?:cve-\d{4}-\d+|exploit|vulnerability|xss|csrf|sql injection|cryptography|encryption|pentest|tls|oauth|jwt)\b"),
    ("unix", r"\b(?:linux|bash|zsh|shell script|systemd|grep|awk|sed|chmod|cron|kernel|ssh|ubuntu|debian|arch linux)\b"),
    ("dba", r"\b(?:postgres(?:ql)?|mysql|mariadb|sqlite|oracle db|query plan|sql index|database migration|deadlock)\b"),
    ("serverfault", r"\b(?:nginx|apache|haproxy|dns|bgp|firewall|iptables|load balancer|reverse proxy|smtp|vpc|kubernetes)\b"),
    ("electronics", r"\b(?:mosfet|resistor|capacitor|pcb|arduino|esp32|microcontroller|op-amp|voltage|ohm|circuit)\b"),
    ("physics", r"\b(?:quantum|relativity|thermodynamics|photon|electromagnetic|gravity|momentum|entropy|plasma|physics)\b"),
    ("chemistry", r"\b(?:molecule|reaction|molarity|stoichiometry|catalyst|acid|alkaline|organic chemistry|isotope|chemistry)\b"),
    ("biology", r"\b(?:cell|dna|rna|protein|enzyme|evolution|species|mitosis|genetics|neuroscience|biology)\b"),
    ("math", r"\b(?:theorem|integral|derivative|eigenvalue|topology|probability|matrix|prime number|differential equation)\b"),
    ("economics", r"\b(?:inflation|gdp|monetary policy|fiscal|interest rate|elasticity|central bank|macroeconomics|tariff)\b"),
    ("money", r"\b(?:mortgage|etf|roth ira|capital gains|dividend|credit score|tax bracket|personal finance|index fund)\b"),
    ("law", r"\b(?:lawsuit|statute|copyright|trademark|gdpr|contract law|supreme court|liability|patent|tenant rights)\b"),
    ("history", r"\b(?:century|empire|treaty|battle of|world war|ancient|medieval|dynasty|revolution|historical)\b"),
    ("cooking", r"\b(?:recipe|bake|baking|sourdough|roast|simmer|marinade|ferment|spices|substitute for|cooking)\b"),
    ("travel", r"\b(?:visa|passport|layover|customs|train pass|rail pass|airport transit|tourist|itinerary|travel)\b"),
    ("gaming", r"\b(?:steam|ps5|xbox|nintendo|minecraft|elden ring|boss fight|patch notes|speedrun|fps|rpg|dlc)\b"),
    ("movies", r"\b(?:movie|film|director|cinematography|box office|oscar|ending explained|screenplay)\b"),
    ("anime", r"\b(?:anime|manga|light novel|ova|crunchyroll|shonen|seinen)\b"),
    ("music", r"\b(?:chord|scale|tempo|key signature|guitar|piano|harmony|synth|bpm|music theory)\b"),
    ("diy", r"\b(?:plumbing|drywall|wiring|woodworking|insulation|tile|grout|leak|breaker panel)\b"),
    ("mechanics", r"\b(?:engine|transmission|brake pad|coolant|spark plug|torque|obd|car repair|alternator)\b"),
    ("english", r"\b(?:etymology|grammar|idiom|punctuation|pronunciation|synonym|word origin)\b"),
)


def _stackexchange_site(query: str) -> str:
    text = query or ""
    # Explicit coding cues always stay on Stack Overflow.
    if re.search(r"\b(?:python|javascript|typescript|rust|golang|java|c\+\+|c#|react|nextjs|django|fastapi|flask|node\.?js|pandas|numpy|traceback|exception|compile)\b", text, re.I):
        return "stackoverflow"
    for site, pattern in _SE_NETWORKS:
        if re.search(pattern, text, re.I):
            return site
    return "stackoverflow"


async def fetch_stackexchange_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 4,
    *,
    site: str | None = None,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    target_site = site or _stackexchange_site(query)
    data = await _safe_get_json(
        client,
        "https://api.stackexchange.com/2.3/search/advanced",
        {
            "order": "desc",
            "sort": "relevance",
            "q": query,
            "site": target_site,
            "pagesize": limit,
            "filter": "default",
        },
        timeout=min(4.5, remaining),
    )
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    # Fetch top answer body for up to 2 top answered questions (rescues SO HTML 403!).
    answer_bodies: dict[int, str] = {}
    q_ids = [
        str(it["question_id"])
        for it in items[:limit]
        if isinstance(it, dict) and it.get("is_answered") and it.get("question_id")
    ][:2]
    if q_ids and deadline - asyncio.get_running_loop().time() > 1.0:
        ans_data = await _safe_get_json(
            client,
            f"https://api.stackexchange.com/2.3/questions/{';'.join(q_ids)}/answers",
            {
                "order": "desc",
                "sort": "votes",
                "site": target_site,
                "pagesize": 4,
                "filter": "withbody",
            },
            timeout=min(3.5, max(0.5, deadline - asyncio.get_running_loop().time())),
        )
        for ans in (ans_data or {}).get("items") or [] if isinstance(ans_data, dict) else []:
            if not isinstance(ans, dict):
                continue
            qid = ans.get("question_id")
            if qid is None or qid in answer_bodies:
                continue
            plain = _clean_ws(re.sub(r"<[^>]+>", " ", str(ans.get("body") or "")))
            if plain:
                answer_bodies[qid] = plain[:700]

    hits = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = _clean_ws(str(item.get("title") or ""))
        url = str(item.get("link") or "")
        tags = ", ".join(str(t) for t in (item.get("tags") or [])[:5])
        score = item.get("score", 0)
        answered = "answered" if item.get("is_answered") else "unanswered"
        content = f"{title}. Tags: {tags}. Score: {score} ({answered})."
        qid = item.get("question_id")
        if qid in answer_bodies:
            content += f"\nTop answer: {answer_bodies[qid]}"
        if title and url and is_safe_public_url(url):
            hits.append(FallbackHit(
                title=title[:240],
                url=url,
                content=content[:1800],
                source="stackexchange",
                published_at=_parse_date(item.get("last_activity_date")),
            ))
    return hits


def _reconstruct_openalex_abstract(inv_index) -> str:
    if not isinstance(inv_index, dict):
        return ""
    words: dict[int, str] = {}
    for word, positions in inv_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and 0 <= pos < 400:
                words[pos] = str(word)
    if not words:
        return ""
    return " ".join(words[i] for i in sorted(words))[:1600]


async def fetch_openalex_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 4,
) -> list[FallbackHit]:
    """Query OpenAlex's open keyless scholarly works index for papers and concepts."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5 or not query:
        return []
    data = await _safe_get_json(
        client,
        "https://api.openalex.org/works",
        {
            "search": query[:200],
            "per-page": limit,
            "sort": "relevance_score:desc",
            "select": "id,title,publication_date,cited_by_count,doi,primary_location,authorships,abstract_inverted_index,concepts",
        },
        timeout=min(4.5, remaining),
    )
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        return []
    hits = []
    for work in results[:limit]:
        if not isinstance(work, dict):
            continue
        title = _clean_ws(str(work.get("title") or ""))
        primary_loc = work.get("primary_location") or {}
        url = ""
        if isinstance(primary_loc, dict):
            url = str(primary_loc.get("landing_page_url") or "")
        if not url:
            doi = str(work.get("doi") or "")
            url = doi if doi.startswith("http") else str(work.get("id") or "")
        if not title or not url or not is_safe_public_url(url):
            continue
        abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        authors = [
            _clean_ws(str((a.get("author") or {}).get("display_name") or ""))
            for a in (work.get("authorships") or [])[:4]
            if isinstance(a, dict)
        ]
        concepts = [
            _clean_ws(str(c.get("display_name") or ""))
            for c in (work.get("concepts") or [])[:4]
            if isinstance(c, dict) and c.get("display_name")
        ]
        cited = work.get("cited_by_count")
        parts = [abstract] if abstract else [title]
        meta = []
        if cited is not None:
            meta.append(f"{cited} citations")
        if concepts:
            meta.append("Topics: " + ", ".join(concepts))
        if meta:
            parts.append(" | ".join(meta))
        hits.append(FallbackHit(
            title=title[:240],
            url=url,
            content="\n".join(parts)[:1800],
            source="openalex",
            abstract=bool(abstract),
            published_at=_parse_date(work.get("publication_date")),
            author=", ".join(a for a in authors if a)[:120],
        ))
    return hits


async def fetch_mdn_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 3,
) -> list[FallbackHit]:
    """Search official MDN Web Docs JSON API for web/JS/CSS/HTML/HTTP references."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5 or not query:
        return []
    data = await _safe_get_json(
        client,
        "https://developer.mozilla.org/api/v1/search",
        {"q": query[:160], "locale": "en-US", "size": limit},
        timeout=min(4.0, remaining),
    )
    docs = data.get("documents") if isinstance(data, dict) else None
    if not isinstance(docs, list):
        return []
    hits = []
    for doc in docs[:limit]:
        if not isinstance(doc, dict):
            continue
        title = _clean_ws(str(doc.get("title") or ""))
        summary = _clean_ws(str(doc.get("summary") or ""))
        mdn_url = str(doc.get("mdn_url") or "")
        url = urljoin("https://developer.mozilla.org", mdn_url) if mdn_url else ""
        if title and summary and is_safe_public_url(url):
            hits.append(FallbackHit(
                title=f"MDN: {title}"[:240],
                url=url,
                content=summary[:1200],
                source="mdn_docs",
            ))
    return hits


async def fetch_devto_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 4,
) -> list[FallbackHit]:
    """Fetch recent developer articles via Dev.to's public keyless JSON API."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5 or not query:
        return []
    tag_tokens = [
        t for t in _tokenize(query)
        if re.fullmatch(r"[a-z0-9]{2,20}", t) and t not in {"best", "latest", "compare", "tutorial", "guide", "error", "fix"}
    ]
    if not tag_tokens:
        return []
    data = await _safe_get_json(
        client,
        "https://dev.to/api/articles",
        {"tag": tag_tokens[0], "per_page": min(10, limit * 2)},
        timeout=min(4.0, remaining),
    )
    if not isinstance(data, list):
        return []
    q_terms = set(_tokenize(query))
    scored = []
    for art in data:
        if not isinstance(art, dict):
            continue
        title = _clean_ws(str(art.get("title") or ""))
        desc = _clean_ws(str(art.get("description") or ""))
        url = str(art.get("url") or "")
        if not title or not url or not is_safe_public_url(url):
            continue
        overlap = len(q_terms & set(_tokenize(f"{title} {desc}")))
        scored.append((overlap, art.get("positive_reactions_count", 0), art, title, desc, url))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    hits = []
    for _, reactions, art, title, desc, url in scored[:limit]:
        content = f"{desc} ({reactions} reactions)" if desc else f"{title} ({reactions} reactions)"
        author = ""
        user = art.get("user")
        if isinstance(user, dict):
            author = _clean_ws(str(user.get("name") or ""))[:80]
        hits.append(FallbackHit(
            title=title[:240],
            url=url,
            content=content[:1200],
            source="devto_api",
            published_at=_parse_date(art.get("published_at")),
            author=author,
        ))
    return hits


async def fetch_wikidata_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 3,
) -> list[FallbackHit]:
    """Fetch structured entity descriptions and aliases from Wikidata's keyless API."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    data = await _safe_get_json(
        client,
        "https://www.wikidata.org/w/api.php",
        {
            "action": "wbsearchentities",
            "search": query[:120],
            "language": "en",
            "limit": limit,
            "format": "json",
        },
        timeout=min(3.5, remaining),
    )
    items = data.get("search") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    hits = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        label = _clean_ws(str(item.get("label") or ""))
        desc = _clean_ws(str(item.get("description") or ""))
        url = str(item.get("concepturi") or "")
        if url.startswith("http://"):
            url = "https://" + url[len("http://"):]
        if label and desc and url and is_safe_public_url(url):
            hits.append(FallbackHit(
                title=label[:200],
                url=url,
                content=f"{label}: {desc}"[:800],
                source="wikidata",
            ))
    return hits


async def fetch_tech_rss_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 6,
) -> list[FallbackHit]:
    """Fetch recent articles from open official tech publisher RSS feeds."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.6:
        return []

    async def load_feed(name: str, feed_url: str):
        rem = deadline - asyncio.get_running_loop().time()
        if rem <= 0.4:
            return []
        xml_text = await _safe_get_text(client, feed_url, None, timeout=min(3.8, rem))
        if not xml_text:
            return []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []
        out = []
        items = root.findall(".//item")
        if items:
            for item in items[:10]:
                t = _clean_ws(unescape(item.findtext("title", "")))
                link = _clean_ws(item.findtext("link", ""))
                desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", item.findtext("description", ""))))
                pub = _parse_date(item.findtext("pubDate", ""))
                if t and link and is_safe_public_url(link):
                    out.append(FallbackHit(
                        title=t[:240],
                        url=link,
                        content=f"{t}. {desc[:500]}" if desc else t,
                        source="tech_rss",
                        published_at=pub,
                        author=name,
                    ))
        else:
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns)[:10]:
                t = _clean_ws(unescape(entry.findtext("atom:title", "", ns)))
                link = next(
                    (
                        el.get("href", "").strip()
                        for el in entry.findall("atom:link", ns)
                        if el.get("rel", "alternate") == "alternate"
                        and el.get("href")
                        and el.get("type", "text/html") in {"text/html", "application/xhtml+xml"}
                    ),
                    "",
                )
                if link:
                    try:
                        link = urljoin(feed_url, link)
                    except ValueError:
                        continue
                desc = _clean_ws(unescape(re.sub(r"<[^>]+>", " ", entry.findtext("atom:summary", "", ns) or entry.findtext("atom:content", "", ns))))
                pub = _parse_date(entry.findtext("atom:published", "", ns) or entry.findtext("atom:updated", "", ns))
                if t and link and is_safe_public_url(link):
                    out.append(FallbackHit(
                        title=t[:240],
                        url=link,
                        content=f"{t}. {desc[:500]}" if desc else t,
                        source="tech_rss",
                        published_at=pub,
                        author=name,
                    ))
        return out

    batches = await asyncio.gather(*(load_feed(n, u) for n, u in _TECH_RSS_FEEDS), return_exceptions=True)
    feeds_with_hits = [b for b in batches if isinstance(b, list)]
    combined = [hit for row in zip_longest(*feeds_with_hits) for hit in row if hit]
    if query:
        q_terms = set(_tokenize(query)) - {"news", "today", "latest", "tech", "technology"}
        if q_terms:
            combined.sort(
                key=lambda h: len(q_terms & set(_tokenize(f"{h.title} {h.content}"))),
                reverse=True,
            )
    return combined[:limit]


async def fetch_mwmbl_fallback(client, query: str, deadline: float, *, limit=8) -> list[FallbackHit]:
    """Discover public page candidates. The crawler must read them before citation."""
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query or re.search(r"@|https?://|www\.|[\r\n]", query, re.I):
        return []
    body = await _safe_get_text(
        client, "https://api.mwmbl.org/search/", {"s": query[:220]},
        timeout=min(4.0, remaining), max_bytes=400_000,
    )
    try:
        rows = json.loads(body or "[]")
    except (ValueError, RecursionError):
        return []
    if not isinstance(rows, list):
        return []

    def fragments(value):
        if isinstance(value, list):
            value = "".join(part["value"] for part in value[:100]
                            if isinstance(part, dict) and isinstance(part.get("value"), str))
        return _clean_ws(value) if isinstance(value, str) else ""

    hits = []
    seen = set()
    for row in rows[:40]:
        if not isinstance(row, dict):
            continue
        url = row.get("url")
        title = fragments(row.get("title"))[:240]
        if not title or not is_safe_public_url(url) or url in seen:
            continue
        seen.add(url)
        snippet = fragments(row.get("extract"))[:1000]
        hits.append(FallbackHit(title, url, snippet or title, "mwmbl"))
        if len(hits) >= limit:
            break
    return hits


async def fetch_searxng_fallback(
    client: httpx.AsyncClient,
    base_url: str,
    query: str,
    deadline: float,
    *,
    time_range: str | None = None,
    categories: str = "general",
    limit: int = 8,
    api_key: str | None = None,
) -> tuple[list[FallbackHit], dict]:
    """Query a configured SearXNG/TardXNG JSON endpoint with health & coverage metadata."""
    meta = {
        "configured": False,
        "ok": False,
        "status_code": None,
        "unresponsive_engines": (),
        "error": "",
    }
    root = (base_url or "").strip().rstrip("/")
    if not root or not is_safe_public_url(root) or not (query or "").strip():
        return [], meta
    meta["configured"] = True
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.5:
        return [], meta
    params = {
        "q": query.strip()[:300],
        "format": "json",
        "categories": categories if categories in {"general", "news", "science", "it"} else "general",
    }
    if time_range in {"day", "week", "month", "year"}:
        params["time_range"] = time_range
    # Allow a little more room for Render cold starts while respecting the caller deadline.
    timeout = min(10.0, remaining)
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = await asyncio.wait_for(
            client.get(f"{root}/search", params=params, headers=headers or None, timeout=timeout),
            timeout=timeout,
        )
    except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError) as error:
        meta["error"] = type(error).__name__
        logger.warning("SearXNG request failed (error_type=%s).", type(error).__name__)
        return [], meta
    meta["status_code"] = resp.status_code
    if resp.status_code in {401, 403}:
        meta["error"] = "auth"
        logger.warning("SearXNG rejected JSON search (status=%s).", resp.status_code)
        return [], meta
    if resp.status_code == 429:
        meta["error"] = "rate_limited"
        logger.warning("SearXNG rate limited JSON search (status=429).")
        return [], meta
    if resp.status_code >= 500:
        meta["error"] = "upstream"
        logger.warning("SearXNG unavailable (status=%s).", resp.status_code)
        return [], meta
    if resp.status_code != 200:
        logger.warning(
            "SearXNG rejected JSON search (status=%s, content_type=%s).",
            resp.status_code,
            (resp.headers.get("content-type") or "")[:40],
        )
        return [], meta
    content_type = (resp.headers.get("content-type") or "").lower()
    body_text = resp.text or ""
    if "json" not in content_type and not body_text.lstrip().startswith(("{", "[")):
        logger.warning("SearXNG returned non-JSON response (content_type=%s).", content_type[:40])
        return [], meta
    try:
        data = resp.json()
    except (ValueError, RecursionError):
        logger.warning("SearXNG returned invalid JSON.")
        return [], meta
    if not isinstance(data, dict):
        return [], meta
    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        return [], meta
    unresponsive = data.get("unresponsive_engines") or []
    if isinstance(unresponsive, list):
        meta["unresponsive_engines"] = tuple(
            str(item[0] if isinstance(item, list) and item else item)[:40]
            for item in unresponsive[:10]
        )
    hits: list[FallbackHit] = []
    for item in raw_results[: max(1, limit * 2)]:
        if not isinstance(item, dict):
            continue
        title = _clean_ws(str(item.get("title") or ""))
        url = str(item.get("url") or "").strip()
        content = _clean_ws(str(item.get("content") or item.get("snippet") or ""))
        if not title or not url or not is_safe_public_url(url):
            continue
        pub = _parse_date(item.get("publishedDate") or item.get("pubdate"))
        engine = _clean_ws(str(item.get("engine") or ""))[:40]
        hits.append(FallbackHit(
            title=title[:240],
            url=url,
            content=(content or title)[:1400],
            source="searxng",
            published_at=pub,
            author=engine,
        ))
        if len(hits) >= limit:
            break
    meta["ok"] = bool(hits)
    return hits, meta


async def run_fallback_providers(
    client: httpx.AsyncClient,
    query: str,
    entity: str,
    *,
    intent: str = "general",
    categories: str = "general",
    deadline: float,
    additional=(),
    on_progress=None,
) -> list[FallbackHit]:
    """Run intent-appropriate keyless public sources concurrently across diverse domains."""
    search_q = condense_search_query(query, entity, intent=intent, categories=categories)
    tasks = []
    team_info = detect_sports_team(query)
    league_info = detect_sports_league(query)
    wants_standings = bool(re.search(r"\b(?:standings?|table|points?|rank(?:ing|ings)?|top\s+of|stats?|scorers?|leaders?)\b", query, re.I))
    wants_fixtures_or_scores = bool(re.search(
        r"\b(?:next|upcoming|fixture|fixtures|schedule|schedules|match|matches|game|games|"
        r"score|scores|live|result|results|playing|winning|tonight|today|kick\s*off|race|races|grand\s+prix)\b",
        query, re.I,
    ))
    if intent == "weather":
        tasks.append(fetch_weather_fallback(client, entity or search_q, deadline))
    elif intent == "market" or detect_market_query(query) is not None or detect_market_overview_query(query) is not None:
        if detect_market_query(query) is not None:
            tasks.append(fetch_crypto_market_fallback(client, query, deadline))
        if detect_market_overview_query(query) is not None or detect_market_query(query) is None:
            tasks.append(fetch_market_overview_fallback(client, query, deadline))
        mkt_q = f"{entity or search_q} price" if detect_market_query(query) is not None else search_q
        mkt_sec = detect_news_section(query)
        tasks.append(fetch_bing_news_rss_fallback(client, mkt_q, deadline, limit=6))
        tasks.append(fetch_google_news_rss_fallback(client, mkt_q, deadline, section=mkt_sec if mkt_sec in {"crypto", "business"} else "business", limit=6))
        tasks.append(fetch_publisher_rss_fallback(client, entity or search_q, deadline, section=mkt_sec if mkt_sec in {"crypto", "business"} else "business", limit=5))
    elif record_teams(query):
        tasks.append(fetch_club_records(client, query, deadline))
        tasks.append(fetch_wikipedia_fallback(client, " ".join(record_teams(query)) + " rivalry", deadline))
    elif team_info is not None and (intent == "sports" or categories == "news" or wants_fixtures_or_scores or wants_standings):
        team_name = team_info[0]
        tasks.append(fetch_sports_team_fallback(client, query, deadline))
        if league_info is not None and wants_standings:
            tasks.append(fetch_sports_standings_fallback(client, league_info[0], deadline))
        team_q = f"{team_name} fixture schedule" if wants_fixtures_or_scores else f"{team_name} news"
        tasks.append(fetch_bing_news_rss_fallback(client, team_q, deadline, limit=6))
        tasks.append(fetch_google_news_rss_fallback(client, team_q, deadline, section="football", limit=6))
        tasks.append(fetch_publisher_rss_fallback(client, team_name, deadline, section="football", limit=6))
    elif intent == "sports" or (league_info is not None and (wants_standings or wants_fixtures_or_scores)):
        sports_sec = "football" if detect_news_section(query) == "football" else "sport"
        if league_info is not None and wants_standings:
            tasks.append(fetch_sports_standings_fallback(client, league_info[0], deadline))
        if wants_fixtures_or_scores or (league_info is None):
            tasks.append(fetch_sports_scoreboard_fallback(client, query, deadline))
        sports_q = f"{league_info[0]} {search_q}" if (league_info and league_info[0].lower() not in search_q.lower()) else (search_q or (league_info[0] if league_info else "sports scores"))
        tasks.append(fetch_bing_news_rss_fallback(client, sports_q, deadline, limit=6))
        tasks.append(fetch_google_news_rss_fallback(client, sports_q, deadline, section=sports_sec, limit=6))
        tasks.append(fetch_publisher_rss_fallback(client, league_info[0] if league_info else search_q, deadline, section=sports_sec, limit=5))
    elif re.search(r"\b(?:arxiv|preprints?|papers?|studies)\b", query, re.I):
        tasks.append(fetch_arxiv_fallback(client, entity or search_q, deadline))
        tasks.append(fetch_openalex_fallback(client, entity or search_q, deadline, limit=4))
        tasks.append(fetch_wikipedia_fallback(client, entity or search_q, deadline, limit=2))
    elif categories == "news":
        section = detect_news_section(query)
        news_q = entity or search_q
        tasks.append(fetch_bbc_rss_fallback(client, entity or "", deadline, section=section, limit=7))
        tasks.append(fetch_google_news_rss_fallback(client, entity or "", deadline, section=section, limit=7))
        tasks.append(fetch_bing_news_rss_fallback(client, news_q, deadline, limit=7))
        tasks.append(fetch_publisher_rss_fallback(client, entity or "", deadline, section=section, limit=7))
        if section == "technology":
            tasks.append(fetch_tech_rss_fallback(client, entity or "", deadline, limit=6))
            tasks.append(fetch_hn_fallback(client, entity or "tech", deadline, recent=True, limit=5))
    elif intent == "technical":
        tasks.append(fetch_stackexchange_fallback(client, search_q, deadline))
        tasks.append(fetch_github_fallback(client, entity or search_q, deadline, limit=4))
        tasks.append(fetch_package_fallback(client, query, deadline))
        if re.search(r"\b(?:js|javascript|ts|typescript|css|html|dom|http|fetch|web|browser|api|cors|svg)\b", query, re.I):
            tasks.append(fetch_mdn_fallback(client, entity or search_q, deadline, limit=3))
        tasks.append(fetch_devto_fallback(client, entity or search_q, deadline, limit=3))
        tasks.append(fetch_hn_fallback(client, entity or search_q, deadline, limit=4))
        tasks.append(fetch_wikipedia_fallback(client, entity or search_q, deadline, limit=2))
    else:
        tasks.append(fetch_wikipedia_fallback(client, entity or search_q, deadline, limit=3))
        tasks.append(fetch_duckduckgo_instant_fallback(client, search_q, deadline, limit=4))
        tasks.append(fetch_bing_news_rss_fallback(client, search_q, deadline, limit=6))
        tasks.append(fetch_yahoo_news_rss_fallback(client, search_q, deadline, limit=5))
        tasks.append(fetch_hn_fallback(client, entity or search_q, deadline, limit=5))
        if intent == "comparison":
            tasks.append(fetch_wikipedia_fallback(client, search_q, deadline, limit=2))

    tasks.extend(additional)
    if not tasks:
        return []
    # Preserve completed providers even when another feed stalls until the deadline.
    workers = [asyncio.create_task(task) for task in tasks]
    try:
        pending, hits = set(workers), []
        while pending:
            done, pending = await asyncio.wait(
                pending, timeout=max(0, deadline - asyncio.get_running_loop().time()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                break
            if on_progress:
                for task in done:
                    if not task.cancelled() and not task.exception() and isinstance(task.result(), list):
                        hits.extend(task.result())
                await on_progress(len(workers) - len(pending), len(workers), hits)
    finally:
        for worker in workers:
            if not worker.done():
                worker.cancel()
        raw_results = await asyncio.gather(*workers, return_exceptions=True)
    combined: list[FallbackHit] = []
    for batch in raw_results:
        if isinstance(batch, list):
            combined.extend(batch)
    return combined
