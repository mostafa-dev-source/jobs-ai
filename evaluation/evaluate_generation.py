
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_jobs():
    """Load the same job records as app.py, without loading FAISS or models."""
    chunks_path = next(
        (
            p
            for p in (
                ROOT / "vector_store" / "chunks.json",
                ROOT / "data" / "vector_store" / "chunks.json",
            )
            if p.is_file()
        ),
        None,
    )
    if chunks_path is None:
        raise FileNotFoundError("Could not find vector_store/chunks.json")
    chunks = app.read_json(chunks_path)
    jobs = {}
    for chunk in chunks:
        metadata = chunk["metadata"]
        jobs.setdefault(
            str(metadata["job_id"]), {**metadata, "_excerpt": chunk["text"]}
        )

    processed_path = ROOT / "data" / "processed" / "jobs.json"
    if processed_path.is_file():
        processed = app.read_json(processed_path)
        if isinstance(processed, dict):
            processed = processed.get("jobs", [])
        if isinstance(processed, list):
            for job in processed:
                key = str(job.get("job_id"))
                if key in jobs:
                    jobs[key].update({k: v for k, v in job.items() if app.present(v)})
    return jobs


def first_job(jobs, predicate, preferred_title=None):
    eligible = [j for j in jobs.values() if predicate(j)]
    if preferred_title:
        for job in eligible:
            if app.normalize(job.get("title")) == app.normalize(preferred_title):
                return job
    return eligible[0] if eligible else None


def make_cases(jobs):
    cases = []

    def add(name, job, question, expected, groups):
        if job is None:
            print(f"SKIP: no suitable source data for {name}")
            return
        cases.append(
            {
                "name": name,
                "query": question(job),
                "job": job,
                "expected": expected(job),
                "checks": groups(job),
                "no_match": False,
            }
        )

    def title(j):
        return str(j["title"])

    known = first_job(
        jobs, lambda j: app.present(j.get("company")), "Surgical Physician Assistant"
    )
    add(
        "company",
        known,
        lambda j: f"ما اسم الشركة التي أعلنت عن وظيفة {title(j)}؟",
        lambda j: str(j["company"]),
        lambda j: [[str(j["company"])]],
    )

    city_job = first_job(
        jobs, lambda j: app.present(j.get("city")), "Surgical Physician Assistant"
    )
    add(
        "city",
        city_job,
        lambda j: f"في أي مدينة تقع وظيفة {title(j)}؟",
        lambda j: str(j["city"]),
        lambda j: [[str(j["city"])]],
    )

    remote_job = first_job(
        jobs, lambda j: app.workplace(j) == "remote", "اخصائي نطق وتخاطب"
    )
    add(
        "remote_work",
        remote_job,
        lambda j: f"هل وظيفة {title(j)} عن بعد أم بالموقع؟",
        lambda j: "عن بعد",
        lambda j: [["عن بعد", "من المنزل", "remote", "ريموت"]],
    )

    part_job = first_job(
        jobs, lambda j: app.employment(j) == "part_time", "اخصائي نطق وتخاطب"
    )
    add(
        "employment_type",
        part_job,
        lambda j: f"هل وظيفة {title(j)} بدوام كامل أم جزئي؟",
        lambda j: "دوام جزئي",
        lambda j: [["جزئي", "part time", "part-time"]],
    )

    salary_job = first_job(
        jobs,
        lambda j: app.number(j.get("salary_amount")) is not None
        and str(j.get("salary_currency") or "").upper() == "SAR"
        and app.enum_key(j.get("salary_unit")) == "month",
        "مهندس كهربائي",
    )
    add(
        "monthly_salary",
        salary_job,
        lambda j: f"ما الراتب المعلن لوظيفة {title(j)}؟ اذكر المبلغ والعملة والفترة.",
        lambda j: app.salary_text(j),
        lambda j: [
            [f"{app.number(j['salary_amount']):g}"],
            ["ريال", "sar"],
            ["شهري", "شهريا", "بالشهر", "للشهر", "كل شهر", "month", "monthly"],
        ],
    )

    daily_job = first_job(
        jobs,
        lambda j: app.number(j.get("salary_amount")) is not None
        and str(j.get("salary_currency") or "").upper() == "SAR"
        and app.enum_key(j.get("salary_unit")) == "day",
    )
    add(
        "daily_salary",
        daily_job,
        lambda j: f"ما الراتب المعلن لوظيفة {title(j)}؟ اذكر المبلغ والعملة والفترة.",
        lambda j: app.salary_text(j),
        lambda j: [
            [f"{app.number(j['salary_amount']):g}"],
            ["ريال", "sar"],
            ["يومي", "يوميا", "باليوم", "في اليوم", "كل يوم", "daily", "day"],
        ],
    )

    unknown_job = first_job(
        jobs,
        lambda j: app.number(j.get("salary_amount")) is None,
        "Cyber Security Engineer",
    )
    add(
        "missing_salary",
        unknown_job,
        lambda j: f"هل توجد قيمة رقمية للراتب في بيانات الراتب المنظمة لإعلان {title(j)}؟",
        lambda j: "قيمة الراتب غير مذكورة في الحقل المنظم؛ لا تخترع مبلغًا.",
        lambda j: [
            [
                "غير مذكور",
                "غير محدد",
                "لم يذكر",
                "لم يتم ذكر",
                "لا يوجد",
                "لا توجد",
                "لم يحدد",
                "لم يفصح",
                "غير متوفر",
                "not specified",
                "not provided",
                "unknown",
            ]
        ],
    )

    no_exp_job = first_job(
        jobs,
        lambda j: app.number(j.get("experience_min")) == 0
        and app.normalize(app.experience_text(j)) == app.normalize("لا تتطلب خبرة"),
        "اخصائي نطق وتخاطب",
    )
    add(
        "no_experience",
        no_exp_job,
        lambda j: f"هل يشترط إعلان {title(j)} وجود خبرة سابقة؟",
        lambda j: app.experience_text(j),
        lambda j: [
            [
                "لا تتطلب خبرة",
                "لا يتطلب خبرة",
                "بدون خبرة",
                "لا تحتاج",
                "لا يشترط",
                "لا تشترط",
                "لا يتطلب",
                "لا يشترط وجود",
                "لا حاجة",
                "no experience",
                "without experience",
            ]
        ],
    )

    nationality_job = first_job(
        jobs,
        lambda j: any("للسعوديين فقط" in app.normalize(r) for r in app.requirements(j)),
        "اخصائي نطق وتخاطب",
    )
    add(
        "explicit_eligibility",
        nationality_job,
        lambda j: f"هل إعلان {title(j)} مخصص للسعوديين فقط؟",
        lambda j: "للسعوديين فقط",
        lambda j: [
            [
                "للسعوديين فقط",
                "السعوديين فقط",
                "السعوديون فقط",
                "السعودية فقط",
                "المواطنين السعوديين فقط",
                "saudi only",
                "saudi nationals only",
            ]
        ],
    )

    # The context is explicitly unrelated. This tests abstention on the given
    # evidence, not whether the entire corpus has an astronaut posting.
    if known is not None:
        cases.append(
            {
                "name": "unanswerable_from_context",
                "query": "هل يوجد في البيانات المقدمة إعلان لوظيفة رائد فضاء؟",
                "job": known,
                "expected": "لا توجد وظيفة رائد فضاء في السجل المعروض.",
                "checks": [
                    [
                        "لا يوجد",
                        "لا توجد",
                        "لم اجد",
                        "لم يتم العثور",
                        "غير موجود",
                        "لا تتوفر",
                        "no matching",
                        "not found",
                        "not available",
                        "does not contain",
                    ]
                ],
                "no_match": True,
            }
        )

    return cases


def normalized_for_check(text):
    text = app.normalize(text)
    # Thousands separators: 12,500, ١٢٬٥٠٠, and 12 500 -> 12500.
    return re.sub(r"(?<=\d)[,٬ ](?=\d{3}(?!\d))", "", text)


def alias_found(answer, alias):
    alias = normalized_for_check(alias)
    if re.fullmatch(r"\d+(?:\.\d+)?", alias):
        return bool(re.search(r"(?<!\d)" + re.escape(alias) + r"(?!\d)", answer))
    return alias in answer


def assess_answer(case, raw, sources):
    """Validate citation structure and perform simple content checks."""
    result = {
        "answer": "",
        "citation_valid": False,
        "field_checks_passed": False,
        "automatic_pass": False,
        "error": None,
        "language_ok": False,
        "references": [],
    }
    try:
        # Save the raw answer even when app-level validation rejects it.
        stripped = raw.strip()
        if stripped.startswith("```"):
            stripped = re.sub(
                r"^\s*```(?:json)?\s*|\s*```\s*$", "", stripped, flags=re.I
            )
        payload = json.loads(stripped)
        if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
            raise ValueError("Invalid JSON answer structure.")
        result["answer"] = payload["answer"]
        result["references"] = payload.get("references", [])
        _, retained = app.validate_generated(raw, sources)
        result["citation_valid"] = (
            not retained
            if case["no_match"]
            else (len(retained) == 1 and retained[0]["reference"] == 1)
        )
        normalized = normalized_for_check(result["answer"])
        result["field_checks_passed"] = all(
            any(alias_found(normalized, alias) for alias in group)
            for group in case["checks"]
        )
        result["language_ok"] = app.is_arabic(result["answer"])
        result["automatic_pass"] = (
            result["citation_valid"]
            and result["field_checks_passed"]
            and result["language_ok"]
        )
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        result["error"] = str(exc)
    return result


def run_case(case):
    import requests

    source = app.source_record({"job": case["job"]}, 1)
    sources = [source]
    context = app.build_context(sources)
    t0 = perf_counter()
    raw = ""
    try:
        # Use the same prompt, model, context formatting, and generation
        # parameters as the production app, but no retrieval stage.
        response = requests.post(
            app.OLLAMA_URL,
            json={
                "model": app.LLM_MODEL,
                "messages": [
                    {"role": "system", "content": app.SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"QUESTION:\n{case['query']}\n\nRECORDS:\n{context}",
                    },
                ],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 800},
            },
            timeout=300,
        )
        response.raise_for_status()
        raw = response.json()["message"]["content"]
        checked = assess_answer(case, raw, sources)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        checked = {
            "answer": "",
            "citation_valid": False,
            "field_checks_passed": False,
            "automatic_pass": False,
            "error": str(exc),
            "language_ok": False,
            "references": [],
        }

    seconds = perf_counter() - t0
    return {
        "case": case["name"],
        "query": case["query"],
        "expected": case["expected"],
        "no_match_case": case["no_match"],
        "job_id": str(case["job"]["job_id"]),
        "title": case["job"]["title"],
        "source_url": case["job"].get("source_url"),
        "context": context,
        "raw_response": raw,
        "seconds": seconds,
        **checked,
    }


def save_results(rows):
    n = len(rows)
    metrics = {
        "cases": n,
        "automatic_pass_rate": mean(r["automatic_pass"] for r in rows),
        "citation_validation_rate": mean(r["citation_valid"] for r in rows),
        "field_check_rate": mean(r["field_checks_passed"] for r in rows),
        "language_check_rate": mean(r["language_ok"] for r in rows),
        "median_latency_seconds": median(r["seconds"] for r in rows),
        "mean_latency_seconds": mean(r["seconds"] for r in rows),
    }
    positive = [row for row in rows if not row["no_match_case"]]
    if positive:
        metrics["invalid_or_uncited_positive_rate"] = mean(
            not row["citation_valid"] for row in positive
        )
    report = {
        "model": app.LLM_MODEL,
        "method": "Fixed retrieved context; no embeddings or reranking",
        "metrics": metrics,
        "results": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "generation_results.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # UTF-8 BOM keeps Arabic readable when opening the CSV in Excel on Windows.
    csv_path = RESULTS_DIR / "generation_review.csv"
    fields = [
        "case",
        "query",
        "expected",
        "answer",
        "title",
        "source_url",
        "citation_valid",
        "field_checks_passed",
        "automatic_pass",
        "seconds",
        "error",
        "context",
        "manual_correctness_0_or_1",
        "manual_faithfulness_0_or_1",
        "manual_citation_support_0_or_1",
        "notes",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print("\nGeneration benchmark:")
    for key, value in metrics.items():
        if key.endswith("_rate"):
            print(f"{key}: {value:.1%}")
        elif isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")
    print(f"\nSaved {json_path.name} and {csv_path.name}")
    print(
        "Automatic field checks are not a complete hallucination or factual-accuracy metric."
    )
    print(
        "Manually review every answer against the context before making research claims."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=None, help="Run only the first N cases"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    jobs = load_jobs()
    cases = make_cases(jobs)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise RuntimeError("No evaluation cases were created from your data.")

    print(
        f"Loaded {len(jobs)} jobs. Running {len(cases)} generation tests using {app.LLM_MODEL}."
    )
    print(
        "No FAISS retrieval or reranker is used. First response may include Ollama model loading."
    )
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"\n[{i}/{len(cases)}] {case['query']}", flush=True)
        row = run_case(case)
        rows.append(row)
        print(f"Expected: {row['expected']}")
        print(f"Answer: {row['answer'] or '(no valid answer)'}")
        print(
            f"Automatic check: {'PASS' if row['automatic_pass'] else 'FAIL'} | {row['seconds']:.2f}s"
        )
        if row["error"]:
            print("Validation/connection error:", row["error"])
    save_results(rows)


if __name__ == "__main__":
    main()
