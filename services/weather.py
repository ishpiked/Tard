import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from config.settings import WEATHER_DEADLINE_SECONDS, WEATHER_ENABLED
from services.layouts import WeatherDay, normalize_forecast

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_SOURCES = {
    "1": "https://open-meteo.com/",
    "2": "https://www.geonames.org/",
}


@dataclass(frozen=True)
class WeatherLocation:
    name: str
    latitude: float
    longitude: float
    timezone: str
    country: str
    admin1: str = ""
    country_code: str = ""

    @property
    def display_name(self):
        parts = [self.name]
        if self.admin1 and self.admin1.casefold() != self.name.casefold():
            parts.append(self.admin1)
        if self.country:
            parts.append(self.country)
        return ", ".join(parts)


@dataclass(frozen=True)
class WeatherForecast:
    location: WeatherLocation
    retrieved_at: datetime
    days: tuple[WeatherDay, ...]


@dataclass(frozen=True)
class WeatherOutcome:
    status: str
    forecast: WeatherForecast | None = None
    locations: tuple[WeatherLocation, ...] = ()


class WeatherProviderError(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__(status)


def _location_from_record(record):
    if not isinstance(record, dict):
        return None
    name = record.get("name")
    timezone_name = record.get("timezone")
    latitude = record.get("latitude")
    longitude = record.get("longitude")
    if (
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(timezone_name, str)
        or not timezone_name.strip()
        or type(latitude) not in {int, float}
        or type(longitude) not in {int, float}
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return None
    return WeatherLocation(
        name=name.strip(),
        latitude=float(latitude),
        longitude=float(longitude),
        timezone=timezone_name.strip(),
        country=(
            record.get("country")
            if isinstance(record.get("country"), str)
            else ""
        ),
        country_code=(
            record.get("country_code")
            if isinstance(record.get("country_code"), str)
            else ""
        ),
        admin1=(
            record.get("admin1")
            if isinstance(record.get("admin1"), str)
            else ""
        ),
    )


def resolve_location(place, records):
    if not isinstance(place, str) or not place.strip():
        return "not_found", ()
    locations = tuple(
        location
        for location in (
            _location_from_record(record)
            for record in records
        )
        if location is not None
    )
    if not locations:
        return "not_found", ()

    pieces = [piece.strip().casefold() for piece in place.split(",")]
    requested_name = pieces[0]
    candidates = tuple(
        location
        for location in locations
        if location.name.casefold() == requested_name
    )
    if len(pieces) > 1:
        qualifiers = set(pieces[1:])
        candidates = tuple(
            location
            for location in candidates
            if qualifiers.intersection({
                location.admin1.casefold(),
                location.country.casefold(),
                location.country_code.casefold(),
            })
        )
    if not candidates:
        return "not_found", ()
    if len(candidates) == 1:
        return "ok", candidates

    return "ambiguous", candidates[:3]


def _provider_status(status_code):
    if status_code in {401, 403}:
        return "auth"
    if status_code == 429:
        return "rate_limited"
    if status_code >= 500:
        return "unavailable"
    return "invalid_data"


class WeatherClient:
    def __init__(self, client=None, deadline_seconds=WEATHER_DEADLINE_SECONDS):
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=deadline_seconds,
            follow_redirects=False,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=4,
                max_keepalive_connections=2,
            ),
        )
        self.deadline_seconds = deadline_seconds

    async def close(self):
        if self._owns_client:
            await self._client.aclose()

    async def forecast(self, place):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.deadline_seconds
        try:
            geocoding = await self._get_json(
                GEOCODING_URL,
                {
                    "name": place,
                    "count": 5,
                    "language": "en",
                    "format": "json",
                },
                deadline,
            )
            records = geocoding.get("results", [])
            if not isinstance(records, list):
                raise WeatherProviderError("invalid_data")
            location_status, locations = resolve_location(place, records)
            if location_status != "ok":
                return WeatherOutcome(location_status, locations=locations)
            location = locations[0]
            response = await self._get_json(
                FORECAST_URL,
                {
                    "latitude": location.latitude,
                    "longitude": location.longitude,
                    "daily": (
                        "temperature_2m_min,temperature_2m_max,"
                        "precipitation_probability_max"
                    ),
                    "forecast_days": 4,
                    "timezone": "auto",
                },
                deadline,
            )
            timezone_name = response.get("timezone")
            if not isinstance(timezone_name, str) or not timezone_name:
                raise WeatherProviderError("invalid_data")
            days = normalize_forecast(response, horizon=4)
            if len(days) != 4:
                raise WeatherProviderError("invalid_data")
            return WeatherOutcome(
                "ok",
                WeatherForecast(
                    location=WeatherLocation(
                        name=location.name,
                        latitude=location.latitude,
                        longitude=location.longitude,
                        timezone=timezone_name,
                        country=location.country,
                        admin1=location.admin1,
                        country_code=location.country_code,
                    ),
                    retrieved_at=datetime.now(timezone.utc),
                    days=days,
                ),
            )
        except WeatherProviderError as error:
            return WeatherOutcome(error.status)
        except httpx.TimeoutException:
            return WeatherOutcome("timeout")
        except httpx.RequestError:
            return WeatherOutcome("unavailable")
        except (TypeError, ValueError):
            return WeatherOutcome("invalid_data")

    async def _get_json(self, url, params, deadline):
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise WeatherProviderError("timeout")
        response = await self._client.get(
            url,
            params=params,
            timeout=remaining,
        )
        if not 200 <= response.status_code < 300:
            raise WeatherProviderError(
                _provider_status(response.status_code)
            )
        try:
            payload = response.json()
        except (ValueError, UnicodeError) as error:
            raise WeatherProviderError("invalid_data") from error
        if not isinstance(payload, dict) or payload.get("error"):
            raise WeatherProviderError("invalid_data")
        return payload


def create_weather_client():
    if not WEATHER_ENABLED:
        return None
    return WeatherClient()
