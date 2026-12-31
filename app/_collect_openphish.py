import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PHISHING_HISTORY_PATH
from src.data.openphish import fetch_phishing_urls
from src.data.phishing_history import update_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

try:
    stats = update_history(fetch_phishing_urls())
except Exception:
    logger.exception("Collecting OpenPhish URLs failed")
    sys.exit(1)

logger.info(
    "Fetched %d URLs: %d new, %d rejected (no valid domain). History: %d URLs in %s",
    stats.fetched,
    stats.new,
    stats.rejected,
    stats.total,
    PHISHING_HISTORY_PATH,
)
