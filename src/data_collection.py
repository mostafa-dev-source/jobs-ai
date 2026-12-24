import json
import time
import random
import requests
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from urllib.parse import unquote
from pathlib import Path
from bs4 import BeautifulSoup

from download import RAW_DIR, download_sitemap, download_job


def extract_job_urls(sitemap_path):
    root = ET.parse(sitemap_path).getroot()

    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}

    urls = [
        loc.text.strip() for loc in root.findall("sm:url/sm:loc", namespace) if loc.text
    ]

    return list(dict.fromkeys(urls))


def find_job_posting(data):
    if isinstance(data, list):
        for item in data:
            job = find_job_posting(item)
            if job:
                return job

    elif isinstance(data, dict):
        types = data.get("@type", [])

        if isinstance(types, str):
            types = [types]

        if "JobPosting" in types:
            return data

        if "@graph" in data:
            return find_job_posting(data["@graph"])

    return None


def extract_job_posting(soup):
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.get_text())
            job = find_job_posting(data)

            if job:
                return job

        except json.JSONDecodeError:
            continue

    return None


def extract_requirements(main):
    for heading in main.find_all("h2"):
        if heading.get_text(strip=True) == "متطلبات الوظيفة":
            requirements = heading.find_next_sibling()

            if requirements and requirements.name == "ul":
                return [
                    li.get_text(" ", strip=True) for li in requirements.find_all("li")
                ]

    return []


def extract_summary_card(main):
    metadata = {}

    for row in main.select(".job-details-summary-row"):
        icon = row.select_one(".job-details-info-icon")
        value = row.select_one(".job-details-summary-value")

        if icon and value:
            src = icon.get("src", "")
            key = Path(src.split("?")[0]).stem

            if key:
                metadata[key] = value.get_text(" ", strip=True)

    return metadata


def extract_metadata_table(main):
    metadata = {}

    for row in main.select(".job-details-meta-table tr"):
        cells = row.find_all("td", recursive=False)

        if len(cells) == 3:
            key = cells[1].get_text(" ", strip=True)
            value = cells[2].get_text(" ", strip=True)

            metadata[key] = value

    return metadata


def extract_html_data(soup):
    main = soup.select_one("section#main")

    if main is None:
        return None

    description = main.select_one("div.desc")

    return {
        "description_html": (description.decode_contents() if description else None),
        "requirements": extract_requirements(main),
        "summary_card": extract_summary_card(main),
        "metadata_table": extract_metadata_table(main),
        "main_text": main.get_text("\n", strip=True),
    }


def extract_job(html, url):
    soup = BeautifulSoup(html, "html.parser")

    job = extract_job_posting(soup)

    if not job:
        raise ValueError("JobPosting not found")

    if not job.get("title"):
        raise ValueError("Job title not found")

    job["html_data"] = extract_html_data(soup)
    job["source_url"] = url

    job["extracted_at"] = datetime.now(timezone.utc).isoformat()

    return job


def collect_jobs(urls, session):
    jobs = []
    failed = []
    seen_ids = set()

    for i, url in enumerate(urls, start=1):
        print(f"[{i}/{len(urls)}] {unquote(url)}")

        try:
            html, cached = download_job(url, session)

            if not cached:
                time.sleep(2)

            job = extract_job(html, url)

            job_id = job.get("identifier", {}).get("value")

            if job_id and job_id in seen_ids:
                print("Duplicate job ID")
                continue

            if job_id:
                seen_ids.add(job_id)

            jobs.append(job)

            print("Collected" + (" from cache" if cached else ""))

        except requests.HTTPError as error:
            failed.append({"source_url": url, "error": str(error)})

            if error.response.status_code in (403, 429):
                print("Access restricted. Stopping collection.")
                break

            time.sleep(2)

        except (requests.RequestException, ValueError) as error:
            failed.append({"source_url": url, "error": str(error)})

            print(f"Failed: {error}")
            time.sleep(2)

    return jobs, failed


def save_json(data, filename):
    path = RAW_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    print(f"Saved: {path}")


def main():
    with requests.Session() as session:
        sitemap_path = download_sitemap(session)
        urls = extract_job_urls(sitemap_path)

        print(f"Unique job URLs: {len(urls):,}")

        sample = random.Random(42).sample(urls, min(200, len(urls)))

        jobs, failed = collect_jobs(sample, session)

        save_json(jobs, "raw_jobs_enriched.json")
        save_json(failed, "failed_jobs.json")

        print(f"Collected jobs: {len(jobs)}")
        print(f"Failed jobs: {len(failed)}")


if __name__ == "__main__":
    main()
