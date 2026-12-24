import hashlib
import requests
from pathlib import Path

BASE_URL = "https://sabbar.com"
SITEMAP_URL = f"{BASE_URL}/ar/jobs/sitemaps/job-details.xml"

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PAGES_DIR = RAW_DIR / "pages"


def download_page(url, session):
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.content


def download_sitemap(session):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / "sitemap.xml"

    if not path.exists():
        path.write_bytes(download_page(SITEMAP_URL, session))

    return path


def download_job(url, session):
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    filename = hashlib.sha256(url.encode()).hexdigest()
    path = PAGES_DIR / f"{filename}.html"

    if path.exists():
        return path.read_bytes(), True

    content = download_page(url, session)
    path.write_bytes(content)

    return content, False
