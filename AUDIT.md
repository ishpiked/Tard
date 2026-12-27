# Tard implementation audit

Review baseline was commit 6766213 plus the uncommitted media, retrieval and memory changes in this workspace. Line references below refer to that starting tree.

## Request flow

Telegram polling in bot.py registers the group ingestion and command handlers, chat and guest entry points, a deduplicator and a per user queue. handlers/chat.py builds the latest request inside the conversation lock. services/conversation.py and services/user.py bound earlier turns, while services/group_memory.py enforces opt in and topic boundaries. Guest Mode uses just the supplied Telegram update and a single answer or editable placeholder.

services/planner.py selects direct URLs, anchored research, or a screened public query. services/search.py orchestrates Rasp, alternate providers and search evidence. services/research.py runs concurrent discovery and linked page selection. services/crawler.py handles transport and extraction. services/reddit.py handles OAuth. services/model.py streams chat completions and runs allowed tools. services/messaging.py renders and delivers the answer. Only delivered IDs can anchor later research. Shutdown closes the shared clients and queues.

## Confirmed problems at intake

| Severity | Location | Reproduction and impact |
| --- | --- | --- |
| High | services/search.py 406, services/planner.py 455 | An individual goals follow up lacks a named league. The standing and fixture branches do not resolve a scoring metric, so general results can be accepted. |
| High | services/search.py 2357, 2424, services/crawler.py 2369 | The Reddit fallback compared a post ID against its own request URL. Direct PDFs and HTML used shared URL keyed state across readers, so a second read could lose a failure or inherit cached document content. |
| High | services/crawler.py 2726, services/search.py 2068 | No robots policy on article fetches. Denials, timeouts, bad content types and extraction errors could all trigger the same secondary fetch and end as inaccessible. |
| High | services/media.py 176, handlers/chat.py 237 | TTS chose among several voices before the answer was generated. Natural voice requests had no delivery decision. A failed synthesis lost the requested reading. |
| High | services/model.py 600, services/footage.py 19 | Native video had one provider and a retirement date. Still frames lacked timestamps and the ordinary image fallback could target unverified models. |
| Medium | services/search.py 1007, 1840 | Hostnames could count sibling subdomains independently. Multiple search angles could boost one source without independent support. |
| Medium | services/search.py 2747 | Cancelling the first search waiter cancelled a shared task even when other requests were still waiting. |
| Medium | config/settings.py 191 | The JS renderer switch never reached the crawler. The HTML parser already supported embedded metadata and hydration data. |

## Review coverage

The Python modules and tests were inventoried by syntax tree, then the affected request paths were traced in source. The repository has unittest tests and no checked in CI workflow. The health worker, runtime reload, group event queue and administrative handlers are separate from request inference. The existing PDF, photo, YouTube caption, formatting and update deduplication paths remain part of regression coverage. No secrets or user media are required for the offline checks.
