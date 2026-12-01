"""Offline domain age at the time of sharing."""

import re
from math import log1p
from typing import Iterable, Mapping, Optional
from urllib.parse import unquote, urlsplit

import idna
import pandas as pd
import tldextract
from pandas.api.types import is_list_like, is_scalar
from pandas.errors import OutOfBoundsDatetime, OutOfBoundsTimedelta


_OBSERVATION_COLUMNS = ("domain", "shared_at")
_INVALID_URL_CHARACTERS = re.compile(r"[\s\\\x00-\x1f\x7f]|%(?![0-9a-fA-F]{2})")
_EXTRACT_SUFFIX = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False
)


def _registrable_domain(hostname: str) -> Optional[str]:
    if not isinstance(hostname, str) or not hostname:
        return None

    try:
        hostname = idna.encode(hostname, uts46=True, std3_rules=True).decode("ascii")
    except idna.IDNAError:
        return None

    parts = _EXTRACT_SUFFIX(hostname.rstrip("."))
    if parts.domain and parts.suffix:
        return f"{parts.domain}.{parts.suffix}"
    return None


def _domain_from_url(url: str) -> Optional[str]:
    if _INVALID_URL_CHARACTERS.search(url):
        return None

    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or parts.netloc.count("@") > 1:
            return None
        authority = parts.netloc.rsplit("@", 1)[-1]
        if "[" in authority or "]" in authority:
            return None
        # Accessing port validates its syntax and range.
        _ = parts.port
        if parts.hostname is None:
            return None
        return _registrable_domain(unquote(parts.hostname, errors="strict"))
    except ValueError:
        return None


def extract_domain_observations(
    df: pd.DataFrame,
    *,
    url_col: str,
    date_col: str,
    exclude_domains: Iterable[str] = (),
) -> pd.DataFrame:
    """Return one observation per input row and registrable domain.

    The URL column contains lists of expanded HTTP(S) links. Output domains
    and exclusion names use lowercase IDNA ASCII and registry suffixes from
    the bundled Public Suffix List. Sharing dates, including missing values,
    are carried through for the metric calculation.
    """
    if len(df.index) == 0:
        return pd.DataFrame(columns=_OBSERVATION_COLUMNS)

    excluded = {_registrable_domain(domain) for domain in exclude_domains}
    domain_by_url = {}
    domains = []
    sharing_dates = []
    for urls, shared_at in zip(df[url_col], df[date_col]):
        if not is_list_like(urls) or isinstance(urls, Mapping):
            continue
        seen = set()
        for url in urls:
            if not isinstance(url, str):
                continue
            if url not in domain_by_url:
                domain_by_url[url] = _domain_from_url(url)
            domain = domain_by_url[url]
            if domain is None or domain in excluded or domain in seen:
                continue
            seen.add(domain)
            domains.append(domain)
            sharing_dates.append(shared_at)

    return pd.DataFrame({"domain": domains, "shared_at": sharing_dates}, dtype=object)


def _utc_timestamp(value):
    if not is_scalar(value):
        return pd.NaT
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    return timestamp if isinstance(timestamp, pd.Timestamp) else pd.NaT


def compute_domain_age_metrics(
    observations: pd.DataFrame, registration_dates: Mapping[str, object]
) -> dict:
    """Average log1p of nonnegative ages in days and report coverage.

    Registration dates are looked up by normalized domain. Both dates are
    interpreted in UTC, including dates supplied without a timezone.
    """
    candidates = len(observations)
    valid = 0
    log_age_sum = 0.0
    registered_dates = {}

    if candidates:
        for domain, shared_at in zip(observations["domain"], observations["shared_at"]):
            if domain not in registered_dates:
                registered_dates[domain] = _utc_timestamp(registration_dates.get(domain))
            registered_at = registered_dates[domain]
            shared_at = _utc_timestamp(shared_at)
            if pd.isna(registered_at) or pd.isna(shared_at) or shared_at < registered_at:
                continue

            try:
                delta = shared_at - registered_at
            except (OverflowError, OutOfBoundsDatetime, OutOfBoundsTimedelta):
                # The timestamps can be valid even when their span exceeds pandas' timedelta range.
                delta = shared_at.to_pydatetime(warn=False) - registered_at.to_pydatetime(warn=False)
            age_days = delta.total_seconds() / 86400
            log_age_sum += log1p(age_days)
            valid += 1

    return {
        "mean_log1p_domain_age_days": log_age_sum / valid if valid else None,
        "domain_age_candidate_pairs": candidates,
        "domain_age_valid_pairs": valid,
    }
