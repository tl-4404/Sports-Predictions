"""Canonical NFL artifact paths, independent of the working directory."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
FIXTURES_DIR = DATA_DIR / "fixtures"
OUTPUT_DIR = DATA_DIR / "outputs"
