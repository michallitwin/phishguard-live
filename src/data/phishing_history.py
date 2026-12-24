import csv
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from src.config import PHISHING_HISTORY_PATH
from src.data.openphish import extract_domain

COLUMNS = ["url", "domain", "first_seen", "source"]
SOURCE = "openphish"


class UpdateStats(NamedTuple):
    """Counts from a single history update."""
    fetched: int   # URLs in the feed
    new: int       # URLs added to the history (including rejected ones)
    rejected: int  # URLs in the feed without a valid domain
    total: int     # URLs in the history after the update


def load_history(path: Path = PHISHING_HISTORY_PATH) -> list[dict[str, str]]:
    """
    Loads the collected phishing URLs.

    Args:
        path (Path, optional): The history CSV file.

    Returns:
        list[dict[str, str]]: One dictionary per URL, or an empty list if the file does not exist yet.

    Raises:
        ValueError: If the file does not have the expected columns.
    """
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def _save_history(rows: list[dict[str, str]], path: Path) -> None:
    """Writes to a temporary file and swaps it in, so an interrupted run cannot damage the history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def update_history(urls: list[str], path: Path = PHISHING_HISTORY_PATH) -> UpdateStats:
    """
    Adds URLs that are not in the history yet. Existing rows are never changed.

    URLs without a valid domain are kept too, with an empty domain.

    Args:
        urls (list[str]): Raw URLs from the feed.
        path (Path, optional): The history CSV file.

    Returns:
        UpdateStats: Counts of fetched, new, rejected and total URLs.

    Raises:
        ValueError: If the feed is empty, which points to a problem with the source.
    """
    if not urls:
        raise ValueError("The feed is empty, history left unchanged")

    rows = load_history(path)
    known_urls = {row["url"] for row in rows}
    first_seen = datetime.now(UTC).date().isoformat()
    new = 0
    rejected = 0

    for url in urls:
        domain = extract_domain(url)
        if domain is None:
            rejected += 1
        if url not in known_urls:
            known_urls.add(url)
            rows.append({"url": url, "domain": domain or "", "first_seen": first_seen, "source": SOURCE})
            new += 1

    if new:
        _save_history(rows, path)
    return UpdateStats(fetched=len(urls), new=new, rejected=rejected, total=len(rows))
