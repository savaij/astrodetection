import json
import unittest
from math import log1p
from types import MappingProxyType
from unittest.mock import patch

import pandas as pd

from astrodetection import compute_domain_age_metrics, extract_domain_observations


class DomainAgeTests(unittest.TestCase):
    def extract(self, rows, **kwargs):
        df = pd.DataFrame(rows, columns=["urls", "date"])
        df.index = [0] * len(df)
        with patch("requests.sessions.Session.request", side_effect=AssertionError("Network access")):
            return extract_domain_observations(df, url_col="urls", date_col="date", **kwargs)

    def check_metrics(self, observations, dates, candidates, valid, mean):
        metrics = compute_domain_age_metrics(observations, MappingProxyType(dates))
        json.dumps(metrics, allow_nan=False)
        self.assertEqual(len(metrics), 3)
        for key, expected in (
            ("domain_age_candidate_pairs", candidates),
            ("domain_age_valid_pairs", valid),
        ):
            self.assertIs(type(metrics[key]), int)
            self.assertEqual(metrics[key], expected)
        if mean is None:
            self.assertIsNone(metrics["mean_log1p_domain_age_days"])
        else:
            self.assertIs(type(metrics["mean_log1p_domain_age_days"]), float)
            self.assertAlmostEqual(metrics["mean_log1p_domain_age_days"], mean)

    def test_duplicates_are_removed_only_within_the_same_row(self):
        post = (["https://example.com/a", "https://www.example.com/b"], "2025-01-01")
        retweet = (["http://example.com/a"], "2025-01-04")
        dates = {"example.com": "2025-01-01"}
        self.check_metrics(self.extract([post, retweet]), dates, 2, 2, log1p(3) / 2)
        observations = self.extract([post, retweet, retweet])
        self.check_metrics(observations, dates, 3, 3, 2 * log1p(3) / 3)

    def test_fractional_days_and_equivalent_timezones(self):
        dates = {"example.com": "2025-01-01T04:00:00+04:00"}
        for date, mean in (
            ("2025-01-01T12:00:00", log1p(0.5)),
            ("2024-12-31T19:00:00-05:00", 0.0),
        ):
            with self.subTest(date=date):
                self.check_metrics(self.extract([(["https://example.com"], date)]), dates, 1, 1, mean)

    def test_registry_suffix_and_exclusions(self):
        urls = [
            "https://news.EXAMPLE.CO.UK./article",
            "http://www.example.co.uk/",
            "https://sub.example.org/",
        ]
        observations = self.extract([(urls, None)], exclude_domains=("EXAMPLE.ORG.",))
        self.assertEqual(observations["domain"].tolist(), ["example.co.uk"])
        self.assertTrue(observations["shared_at"].isna().all())

    def test_international_domains_and_private_suffixes(self):
        urls = [
            "https://shop.BÜCHER.de.",
            "https://xn--bcher-kva.de",
            "https://b%C3%BCcher.de",
            "https://team.github.io",
            "https://other.github.io",
        ]
        observations = self.extract([(urls, None)])
        self.assertEqual(observations["domain"].tolist(), ["xn--bcher-kva.de", "github.io"])
        excluded = self.extract([(urls, None)], exclude_domains=("BÜCHER.DE.",))
        self.assertEqual(excluded["domain"].tolist(), ["github.io"])

    def test_missing_invalid_and_negative_ages_count_as_candidates(self):
        urls = ["https://example.com"]
        rows = [
            (["https://example.org"], "2025-01-01"),
            (urls, None),
            (urls, "2025-01-01"),
        ]
        dates = {"example.com": "2025-01-02"}
        self.check_metrics(self.extract(rows), dates, 3, 0, None)
        rows.extend([(urls, "invalid"), (["https://example.net"], "2025-01-01")])
        dates["example.net"] = "invalid"
        self.check_metrics(self.extract(rows), dates, 5, 0, None)

    def test_valid_timestamps_can_exceed_timedelta_range(self):
        earliest = pd.Timestamp.min
        latest = pd.Timestamp.max
        observations = self.extract([(["https://example.com"], latest)])
        days = (latest.to_pydatetime(warn=False) - earliest.to_pydatetime(warn=False)).total_seconds() / 86400
        self.check_metrics(observations, {"example.com": earliest}, 1, 1, log1p(days))

    def test_empty_and_malformed_urls(self):
        invalid_urls = [
            "ftp://example.com",
            "example.com",
            "https:///example.com",
            "https://co.uk/",
            "https://localhost/",
            "https://domain.invalid",
            "https://127.0.0.1/",
            "https://[::1]/",
            "https://[::1",
            "https://example.com:not-a-port",
            "https://example.com:99999",
            "https://bad..example.com",
            "https://invalid_host.example.com/",
            "https://exa\nmple.com",
            "https://example.com/a b",
            None,
        ]
        for rows in (
            [],
            [(invalid_urls, "2025-01-01"), (None, None), ({"https://example.com": 1}, None)],
        ):
            with self.subTest(rows=rows):
                observations = self.extract(rows)
                self.assertEqual(list(observations.columns), ["domain", "shared_at"])
                self.check_metrics(observations, {}, 0, 0, None)
