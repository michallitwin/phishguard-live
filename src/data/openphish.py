from urllib.parse import urlparse

import requests

from src.features.extractor import DomainFeatureExtractor, normalize_domain

# Official address of the free Community Feed (linked from openphish.com/phishing_feeds.html).
FEED_URL = "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"

_validator_extractor = DomainFeatureExtractor()


def fetch_phishing_urls() -> list[str]:
    """
    Fetches the latest phishing URLs from the OpenPhish feed.

    Returns:
        list[str]: A list of raw phishing URLs, without blank lines.
    """
    response = requests.get(FEED_URL, timeout=15)
    response.raise_for_status()
    return [line.strip() for line in response.text.splitlines() if line.strip()]


def extract_domain(url: str) -> str | None:
    """
    Extracts the normalized domain from a URL, without credentials or port.

    Args:
        url (str): The full URL string.

    Returns:
        str | None: The normalized domain, or None if the URL has no valid domain.
    """
    try:
        hostname = urlparse(url).hostname
    except ValueError:  # e.g. malformed IPv6 address
        return None
    domain = normalize_domain(hostname or "")
    return domain if _validator_extractor.is_valid_domain(domain) else None


def fetch_phishing_domains() -> set[str]:
    """
    Retrieves a set of unique phishing domains from the OpenPhish feed.

    Returns:
        set[str]: A collection of unique, valid phishing domains.
    """
    domains = (extract_domain(url) for url in fetch_phishing_urls())
    return {domain for domain in domains if domain is not None}
