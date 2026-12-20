import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import jellyfish
import Levenshtein

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "features.json"
)

def normalize_domain(domain: str) -> str:
    """Returns the domain in the form the model was trained on.

    Strips whitespace, lowercases, and drops a leading "www." (unless that
    would leave a bare TLD, e.g. "www.com").
    """
    domain = domain.strip().lower()
    without_www = domain.removeprefix("www.")
    return without_www if "." in without_www else domain


class DomainFeatureExtractor:
    """Extracts numerical and lexical features from domain strings."""

    DOMAIN_PATTERN = re.compile(
        r"^(?=.{5,253}$)(?!-)[A-Za-z0-9-]{1,63}(?<!-)(\.(?!-)[A-Za-z0-9-]{1,63}(?<!-))+$"
    )

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        self.known_brands, self.suspicious_tlds, self.phishing_keywords = (
            self._load_config()
        )

    def is_valid_domain(self, domain: str) -> bool:
        """Checks whether a string is a plausible domain name (has a dot, valid length, no leading/trailing hyphens)."""
        return bool(self.DOMAIN_PATTERN.match(domain.strip().lower()))

    def _load_config(self) -> tuple[list[str], set[str], list[str]]:
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Config file not found: {self.config_path}"
            )
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return (
            data.get("known_brands", []),
            set(data.get("suspicious_tlds", [])),
            data.get("phishing_keywords", []),
        )
    def _domain_length(self, domain: str) -> int:
        return len(domain)

    def _count_digits(self, domain: str) -> int:
        return sum(c.isdigit() for c in domain)

    def _count_hyphens(self, domain: str) -> int:
        return domain.count("-")

    def _brand_similarity(self, domain: str) -> float:
        domain_core = domain.split(".")[0]
        if not self.known_brands:
            return 0.0
        return max(
            Levenshtein.ratio(domain_core, brand) for brand in self.known_brands
        )

    def _brand_similarity_jaro(self, domain: str) -> float:
        domain_core = domain.split(".")[0]
        if not self.known_brands:
            return 0.0
        return max(
            jellyfish.jaro_winkler_similarity(domain_core, brand) for brand in self.known_brands
        )

    def _brand_similarity_seqmatch(self, domain: str) -> float:
        domain_core = domain.split(".")[0]
        if not self.known_brands:
            return 0.0
        return max(
            SequenceMatcher(None, domain_core, brand).ratio() for brand in self.known_brands
        )

    def _brand_similarity_ngram(self, domain: str, n: int = 3) -> float:
        domain_core = domain.split(".")[0]
        if not self.known_brands:
            return 0.0

        def ngrams(s: str) -> set[str]:
            return set(s[i:i+n] for i in range(len(s) - n + 1)) or {s}

        d_grams = ngrams(domain_core)
        best = 0.0
        for brand in self.known_brands:
            b_grams = ngrams(brand)
            union = len(d_grams | b_grams)
            score = len(d_grams & b_grams) / union if union else 0.0
            best = max(best, score)
        return best

    def _has_suspicious_tld(self, domain: str) -> int:
        domain = domain.lower()
        return 1 if any(domain == t or domain.endswith("." + t) for t in self.suspicious_tlds) else 0

    def _keyword_count(self, domain: str) -> int:
        return sum(1 for kw in self.phishing_keywords if kw in domain)

    def extract(self, domain: str) -> dict[str, Any]:
        """Extracts all features for a given domain."""
        return {
            "length": self._domain_length(domain),
            "digits": self._count_digits(domain),
            "hyphens": self._count_hyphens(domain),
            "brand_sim": round(self._brand_similarity(domain), 4),
            # Exploratory brand-similarity variants: compared in the EDA notebook,
            # not used by the production model (see config/model_config.json).
            "brand_sim_jaro": round(self._brand_similarity_jaro(domain), 4),
            "brand_sim_seqmatch": round(self._brand_similarity_seqmatch(domain), 4),
            "brand_sim_ngram": round(self._brand_similarity_ngram(domain), 4),
            "suspicious_tld": self._has_suspicious_tld(domain),
            "keywords": self._keyword_count(domain),
        }


_extractor = DomainFeatureExtractor()


def extract_features(domain: str) -> dict[str, Any]:
    """Helper function for backward compatibility with existing pipeline."""
    return _extractor.extract(domain)