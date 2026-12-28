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

## Changes and evidence

* The planner resolves follow ups from a screened user request or the subject anchored to a particular Telegram reply. Direct links take their own path. Query profiles select sources and complementary queries, including individual league statistics. A change of topic no longer imports an unrelated quoted market result.
* A live comparison initially selected seven pages covering just FastAPI. The planner now looks for a missing side, considers registry metadata when a software ecosystem is identifiable, rejects titles comparing unrelated alternatives, and reserves space for each named subject. The final live run found both frameworks.
* A live request to the ESPN statistics API returned an access denial. The player reader uses the permitted public [ESPN scoring tables](https://www.espn.com/soccer/stats/_/league/esp.1/view/scoring) and [LaLiga player rankings](https://www.laliga.com/en-GB/stats/laliga-easports/scorers). The reader checks names, seasons, metric and counts. Disagreement blocks a definitive template answer. The completed match reader compares the teams, scores and date across the [league](https://www.laliga.com/en-GB/clubs/fc-barcelona/results) and [ESPN](https://www.espn.com/soccer/team/results/_/id/83). A plain standings request can use one complete table.
* Public discovery uses bounded waves. A repeated search hit affects relevance only. Sibling host grouping, passage similarity and same quantity checks help identify duplication and possible corroboration. A source must fit the actual model input to be eligible for a model citation. A claim still requires the right subject, time and units. A coincident number cannot establish a fact.
* Direct page reads return a local status and bypass shared content caching. Article and video redirects are checked on every hop. Protego handles robots patterns. Denials stop the fetch. Reddit uses the [OAuth data API](https://redditinc.com/policies/data-api-terms). An optional isolated renderer can supply HTML after ordinary extraction finds a thin page. No page script runs in the bot process.
* Cancellation of one public search waiter no longer cancels other waiters. Shutdown cancels and drains outstanding shared searches before closing clients. Page extraction runs outside Telegram's event loop. Requests have bounded time, page and concurrency budgets.
* Both [Super VL](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free) and [Nano Omni](https://openrouter.ai/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free) appeared with text and video input in a live call to the [OpenRouter catalog](https://openrouter.ai/api/v1/models). The registry checks both modalities and a minimum context length before using the [native video schema](https://openrouter.ai/docs/guides/overview/multimodal/videos). Only explicitly public clips are eligible. Tests remuxed an in memory MP4, checked its timestamps, simulated an unsupported format and verified that an image only catalog entry received no native video.
* The speech path separates reading, answer generation, eligibility, synthesis and delivery. The only speech model is [Groq Orpheus English](https://console.groq.com/docs/text-to-speech/orpheus) with Daniel. Tests decoded the Ogg Opus result from synthetic WAV input and simulated ambiguous Telegram delivery. Text remains available after a failed send.

## Verification on 28 December 2026

All 460 unittest tests passed in the workspace and again with the complete pinned requirements installed in an isolated temporary directory. The command was `python -B -m unittest discover -s tests` with `PYTHONDONTWRITEBYTECODE=1`. Focused runs covered the media and intelligence modules. The intelligence tests use deterministic HTTP fixtures, real extraction, ranking and link resolution. Where chat generation is needed, an extractive stand in exercises attribution. This cannot measure the quality of a live model's reasoning.

### Public HTTP measurements

Run `python -B -m unittest discover -s tests -p benchmark.py` with the same environment. This optional probe uses no Telegram or inference credentials. Each case creates a fresh client and measures the question through retrieval, prompt assembly or direct answer rendering. Shared process caches such as DNS can remain warm. Repeat times cover only the public search cache. The run used a 16 second search deadline and no Rasp or SearXNG. The table records one run, so timings are illustrative.

| Case | Cold ms | Repeat ms | Median page read ms | Publishers | Topic checks | Direct answer |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Scorer follow up | 970 | 0.02 | 669 | 2 | 2/2 | Passed |
| Named player | 733 | 0.01 | 730 | 2 | 2/2 | Passed |
| Latest Barcelona result | 5459 | 0.02 | 636 | 2 | 2/2 | Passed |
| Premier League standings | 1899 | 0.04 | n/a | 1 | 1/1 | Passed |
| Python documentation | 766 | bypass | 760 | 1 | 1/1 | Needs model |
| GitHub repository | 1231 | bypass | 1227 | 1 | 1/1 | Needs model |
| Perovskite papers | 12875 | 0.02 | 946 | 4 | 4/4 | Needs model |
| FastAPI and Litestar | 9540 | 0.05 | 1033 | 5 | 6/6 | Needs model |

All four deterministic answers met the expected content, source link and Telegram HTML checks. The comparison contained both subjects. Of 23 completed generic page reads, 20 returned full content, two were restricted and one timed out. No extraction failures were recorded in this run. Structured provider calls are included in cold time and excluded from page read statistics. Topic checks are simple text or field matches. They do not measure independent factual accuracy, and repeated domains can still have common ownership.

## Limits before deployment

No bot or model credentials were configured here. Authenticated model inference, actual Daniel audio, Telegram delivery, Reddit OAuth, a live rendering service, deployment and production traffic remain unverified. The free NVIDIA routes require the sender to exclude personal and confidential content. Removing audio cannot remove identifying information visible in a video. Availability can change after catalog discovery. Native token use is estimated, and four stills can miss events. Source access, page layout, language, moderation and provider coverage can limit retrieval. Publisher grouping uses a domain heuristic. Generic synthesis relies on the chat model to interpret evidence correctly. Operators should restrict network egress for the bot and any renderer, since validating DNS before an HTTP request does not pin the socket address.
