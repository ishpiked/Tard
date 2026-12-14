import unittest
from datetime import date, timedelta

import httpx

from services.weather import WeatherClient
from services.weather import resolve_location


class WeatherResolutionTests(unittest.TestCase):
    def test_ambiguous_city_requires_a_qualifier(self):
        records = [
            {
                "name": "Springfield",
                "latitude": 39.8,
                "longitude": -89.6,
                "timezone": "America/Chicago",
                "country": "United States",
                "country_code": "US",
                "admin1": "Illinois",
                "population": 100000,
            },
            {
                "name": "Springfield",
                "latitude": 42.1,
                "longitude": -72.6,
                "timezone": "America/New_York",
                "country": "United States",
                "country_code": "US",
                "admin1": "Massachusetts",
                "population": 150000,
            },
        ]

        status, choices = resolve_location("Springfield", records)
        self.assertEqual(status, "ambiguous")
        self.assertEqual(len(choices), 2)

        status, choices = resolve_location(
            "Springfield, Illinois",
            records,
        )
        self.assertEqual(status, "ok")
        self.assertEqual(choices[0].admin1, "Illinois")


class WeatherClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_forecast_uses_local_dates_and_preserves_missing_rain(self):
        dates = [
            (date.today() + timedelta(days=index)).isoformat()
            for index in range(4)
        ]
        requests = []

        def handler(request):
            requests.append(request)
            if request.url.path.endswith("/v1/search"):
                return httpx.Response(
                    200,
                    json={
                        "results": [{
                            "name": "Delhi",
                            "latitude": 28.6,
                            "longitude": 77.2,
                            "timezone": "Asia/Kolkata",
                            "country": "India",
                            "country_code": "IN",
                            "admin1": "Delhi",
                        }],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "timezone": "Asia/Kolkata",
                    "daily": {
                        "time": dates,
                        "temperature_2m_min": [8, 9, 10, 11],
                        "temperature_2m_max": [20, 21, 22, 23],
                    },
                    "daily_units": {
                        "temperature_2m_min": "°C",
                        "temperature_2m_max": "°C",
                    },
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            outcome = await WeatherClient(
                client=client,
                deadline_seconds=5,
            ).forecast("Delhi")
        finally:
            await client.aclose()

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(len(outcome.forecast.days), 4)
        self.assertEqual(outcome.forecast.location.timezone, "Asia/Kolkata")
        self.assertTrue(all(
            day.rain_chance is None
            for day in outcome.forecast.days
        ))
        self.assertEqual(len(requests), 2)


if __name__ == "__main__":
    unittest.main()
