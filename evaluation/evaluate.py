

import argparse
import json
import re
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

# Support both module invocation and running the script directly.
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# A positive case succeeds when at least one known relevant job is retrieved.
# Titles must exist in the saved dataset; absent targets are reported and skipped.
CASES = [
    # Exact titles
    {"query": "Surgical Physician Assistant", "title": "Surgical Physician Assistant"},
    {"query": "Cyber Security Engineer", "title": "Cyber Security Engineer"},
    {"query": "Lead Full Stack Developer", "title": "Lead Full Stack Developer"},
    {"query": "BI Developer Incorta", "title": "BI Developer Incorta"},
    {
        "query": "DevOps & Automation Developer",
        "title": "DevOps & Automation Developer",
    },
    {"query": "مهندس معماري", "title": "مهندس معماري"},
    {"query": "مبرمج تطبيقات", "title": "مبرمج تطبيقات"},
    {"query": "فني أجهزة طبية", "title": "فني أجهزة طبية"},
    # Cross-lingual queries
    {
        "query": "أبحث عن وظيفة مساعد طبيب جراحي",
        "title": "Surgical Physician Assistant",
    },
    {
        "query": "أبحث عن وظيفة مهندس أمن سيبراني في الرياض",
        "title": "Cyber Security Engineer",
        "city": "الرياض",
    },
    {
        "query": "أبحث عن وظيفة مطور ويب متكامل في الرياض",
        "title": "Lead Full Stack Developer",
        "city": "الرياض",
    },
    {"query": "أبحث عن وظيفة مطور ذكاء أعمال", "title": "BI Developer Incorta"},
    {
        "query": "أبحث عن وظيفة مطور أنظمة الأتمتة وDevOps",
        "title": "DevOps & Automation Developer",
    },
    {
        "query": "أبحث عن وظيفة مدير حسابات العملاء في جدة",
        "title": "Account Manager",
        "city": "جدة",
    },
    {
        "query": "أبحث عن وظيفة مشرف موارد بشرية في جدة",
        "title": "HR Supervisor",
        "city": "جدة",
    },
    {"query": "أبحث عن وظيفة مشرف أمن", "title": "Security Supervisor"},
    {
        "query": "أبحث عن وظيفة محضر طلبات في بريدة",
        "title": "order picker",
        "city": "بريدة",
    },
    # Arabic semantic and location queries
    {
        "query": "أبحث عن وظيفة مبرمج تطبيقات في المدينة المنورة",
        "title": "مبرمج تطبيقات",
        "city": "المدينة المنورة",
    },
    {
        "query": "أبحث عن عمل في الهندسة المعمارية في الرياض",
        "title": "مهندس معماري",
        "city": "الرياض",
    },
    {
        "query": "أبحث عن وظيفة مهندس كهربائي في الجبيل",
        "title": "مهندس كهربائي",
        "city": "الجبيل",
    },
    {
        "query": "أبحث عن وظيفة في علاج اضطرابات النطق والتخاطب",
        "title": "اخصائي نطق وتخاطب",
    },
    {
        "query": "أبحث عن وظيفة في صيانة المعدات الطبية في القطيف",
        "title": "فني أجهزة طبية",
        "city": "القطيف",
    },
    {"query": "أبحث عن وظيفة نادل في الجبيل", "title": "نادل", "city": "الجبيل"},
    {
        "query": "أبحث عن عمل في مجال التسويق في الرياض",
        "title": "أخصائي تسويق",
        "city": "الرياض",
    },
    {
        "query": "أبحث عن وظيفة مندوب مبيعات في أبها",
        "title": "مندوب مبيعات",
        "city": "أبها",
    },
    {"query": "أبحث عن وظيفة في مجال الهندسة المدنية", "title": "مهندس مدني"},
    # Provisional no-match cases (review against the dataset)
    {"query": "أبحث عن وظيفة رائد فضاء في الرياض", "title": None},
    {"query": "أبحث عن وظيفة طبيب أسنان في اليابان", "title": None},
    {"query": "أبحث عن وظيفة مهندس تعدين في نيوزيلندا", "title": None},
    {"query": "أبحث عن وظيفة مدرب تنانين على كوكب المريخ", "title": None},
]


class Timed:
    """Wrap only the methods used by retrieval, without changing their outputs."""

    def __init__(self, resource, method, stats, name):
        self.resource = resource
        self.method = method
        self.stats = stats
        self.name = name

    def __getattr__(self, key):
        original = getattr(self.resource, key)
        if key != self.method:
            return original

        def call(*args, **kwargs):
            started = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.stats[self.name] = self.stats.get(self.name, 0.0) + (
                    perf_counter() - started
                )

        return call


def timed_resources(resources, stats):
    index, chunks, jobs, model, reranker = resources
    return (
        Timed(index, "search", stats, "faiss"),
        chunks,
        jobs,
        Timed(model, "encode", stats, "embedding"),
        Timed(reranker, "predict", stats, "reranking"),
    )


def gold_ids(case, jobs):
    if case["title"] is None:
        return set()
    return {
        str(j["job_id"])
        for j in jobs.values()
        if app.normalize(j.get("title")) == app.normalize(case["title"])
        and (
            not case.get("city")
            or app.normalize(j.get("city")) == app.normalize(case["city"])
        )
    }


def evaluate_retrieval(case, resources, candidate_k):
    jobs = resources[2]
    targets = gold_ids(case, jobs)
    filters, role, metadata_only = app.parse_query(case["query"], jobs)
    if metadata_only:
        raise ValueError("A semantic benchmark case was routed as metadata-only.")

    stats = {}
    profiled = timed_resources(resources, stats)
    t0 = perf_counter()
    results = app.retrieve(
        case["query"], profiled, filters, role, top_k=5, candidate_k=candidate_k
    )
    elapsed = perf_counter() - t0

    ids = [str(r["job"]["job_id"]) for r in results]
    ranks = [i for i, jid in enumerate(ids, 1) if jid in targets]
    return {
        "query": case["query"],
        "role": role,
        "candidate_k": candidate_k,
        "expected_title": case["title"],
        "known_target_ids": sorted(targets),
        "hit": bool(ranks) if targets else None,
        "reciprocal_rank": 1 / ranks[0] if ranks else (0.0 if targets else None),
        "no_match_correct": not ids if case["title"] is None else None,
        "seconds": elapsed,
        "embedding_seconds": stats.get("embedding", 0.0),
        "faiss_seconds": stats.get("faiss", 0.0),
        "reranking_seconds": stats.get("reranking", 0.0),
        "results": [
            {
                "job_id": str(r["job"]["job_id"]),
                "title": r["job"].get("title"),
                "city": r["job"].get("city"),
                "rerank_score": float(r["rerank_score"]),
            }
            for r in results
        ],
    }


def print_summary(rows, candidate_k):
    positive = [r for r in rows if r["hit"] is not None]
    negative = [r for r in rows if r["no_match_correct"] is not None]
    hit = mean(int(r["hit"]) for r in positive) if positive else None
    mrr = mean(r["reciprocal_rank"] for r in positive) if positive else None
    negative_accuracy = (
        mean(int(r["no_match_correct"]) for r in negative) if negative else None
    )

    print(f"\nCandidates: {candidate_k}")
    if hit is not None:
        print(
            f"Known-target Hit@5: {hit:.1%} ({sum(r['hit'] for r in positive)}/{len(positive)})"
        )
        print(f"MRR@5: {mrr:.3f}")
    if negative_accuracy is not None:
        print(f"No-match rejection: {negative_accuracy:.1%}")
    print(f"Median retrieval latency: {median(r['seconds'] for r in rows):.2f}s")
    print(f"Mean embedding time: {mean(r['embedding_seconds'] for r in rows):.3f}s")
    print(f"Mean FAISS time: {mean(r['faiss_seconds'] for r in rows):.3f}s")
    print(f"Mean reranking time: {mean(r['reranking_seconds'] for r in rows):.2f}s")
    return {
        "candidate_k": candidate_k,
        "hit_at_5": hit,
        "mrr_at_5": mrr,
        "no_match_accuracy": negative_accuracy,
        "median_retrieval_seconds": median(r["seconds"] for r in rows),
    }


def evaluate_metadata(resources):
    jobs = resources[2]
    # Independent predicates, rather than calling app.matches_filters as gold.
    cases = [
        ("هل توجد وظائف عن بعد؟", lambda j: j.get("workplace") == "remote"),
        ("أبحث عن وظيفة بدون خبرة", lambda j: j.get("experience_min") == 0),
        (
            "أبحث عن وظيفة براتب أكثر من 10000 ريال",
            lambda j: (app.number(j.get("salary_amount")) or 0) > 10000
            and j.get("salary_currency") == "SAR"
            and j.get("salary_unit") == "month",
        ),
    ]
    rows = []
    for query, expected in cases:
        gold = {str(j["job_id"]) for j in jobs.values() if expected(j)}
        t0 = perf_counter()
        answer, sources, method, warning = app.generate_answer(query, resources)
        seconds = perf_counter() - t0
        returned = [str(s["job"]["job_id"]) for s in sources]
        reported_count = re.search(r"\*\*(\d+)\*\*", answer)
        count_ok = (
            (int(reported_count.group(1)) == len(gold)) if reported_count else not gold
        )
        passed = (
            count_ok
            and method == "metadata"
            and len(returned) == min(len(gold), app.TOP_K)
            and len(set(returned)) == len(returned)
            and set(returned).issubset(gold)
        )
        rows.append(
            {
                "query": query,
                "expected_matches": len(gold),
                "returned": len(returned),
                "passed": passed,
                "seconds": seconds,
                "answer": answer,
            }
        )
        print(
            f"{'PASS' if passed else 'FAIL'} | {query} | expected {len(gold)}, shown {len(returned)} | {seconds:.3f}s"
        )
    return rows


def evaluate_generation(query, resources, candidate_k):
    stats = {}
    profiled = timed_resources(resources, stats)
    original_retrieve = app.retrieve
    retrieval_time = 0.0

    def retrieve(*args, **kwargs):
        nonlocal retrieval_time
        kwargs["candidate_k"] = candidate_k
        started = perf_counter()
        try:
            return original_retrieve(*args, **kwargs)
        finally:
            retrieval_time += perf_counter() - started

    t0 = perf_counter()
    with patch.object(app, "retrieve", retrieve):
        answer, sources, method, warning = app.generate_answer(query, profiled)
    total = perf_counter() - t0
    result = {
        "query": query,
        "candidate_k": candidate_k,
        "total_seconds": total,
        "retrieval_seconds": retrieval_time,
        "generation_and_overhead_seconds": max(0.0, total - retrieval_time),
        "answer": answer,
        "method": method,
        "warning": warning,
        "source_titles": [s["job"]["title"] for s in sources],
    }
    print(
        f"End-to-end: {total:.2f}s | retrieval: {retrieval_time:.2f}s | generation/overhead: {total-retrieval_time:.2f}s"
    )
    print("Answer mode:", method)
    print(answer)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, nargs="+", default=[25])
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()
    if any(k < 1 for k in args.candidates):
        parser.error("candidate counts must be positive")

    print("Loading models once ...", flush=True)
    started = perf_counter()
    resources = app.load_resources()
    index, chunks, jobs, model, reranker = resources
    load_seconds = perf_counter() - started
    print(f"Loaded {len(jobs)} jobs in {load_seconds:.2f}s")

    active = []
    for case in CASES:
        if case["title"] is not None and not gold_ids(case, jobs):
            print(f"SKIP: target not present: {case['title']} | {case['query']}")
        else:
            active.append(case)
    if not active:
        raise RuntimeError("No valid benchmark queries.")

    # Warm the models before comparing steady-state retrieval latency.
    print("Warming up the embedding model and reranker ...", flush=True)
    model.encode(["query: وظيفة"], normalize_embeddings=True)
    reranker.predict([("وظيفة", "إعلان وظيفة")])

    report = {
        "model_loading_seconds": load_seconds,
        "jobs": len(jobs),
        "retrieval": [],
        "summaries": [],
        "metadata": [],
        "generation": [],
    }

    for k in args.candidates:
        rows = []
        for case in active:
            print(f"\n[{k}] {case['query']}", flush=True)
            row = evaluate_retrieval(case, resources, k)
            rows.append(row)
            print(
                f"Retrieval: {row['seconds']:.2f}s | reranking: {row['reranking_seconds']:.2f}s"
            )
            for r in row["results"]:
                print(f"  {r['rerank_score']:.4f} | {r['title']} | {r['city']}")
            if row["hit"] is not None:
                print("Known target found:", row["hit"])
            else:
                print("No-match rejected:", row["no_match_correct"])
        report["retrieval"].extend(rows)
        report["summaries"].append(print_summary(rows, k))

    print("\nMetadata checks:")
    report["metadata"] = evaluate_metadata(resources)

    # Compare candidates having the same measured seed-query quality as the baseline.
    baseline = report["summaries"][0]
    comparable = [
        r
        for r in report["summaries"]
        if baseline["hit_at_5"] is not None
        and r["hit_at_5"] == baseline["hit_at_5"]
        and r["mrr_at_5"] >= baseline["mrr_at_5"]
        and r["no_match_accuracy"] >= baseline["no_match_accuracy"]
    ]
    best = (
        min(comparable, key=lambda r: r["median_retrieval_seconds"])
        if comparable
        else baseline
    )
    if len(report["summaries"]) > 1:
        print(
            f"\nFastest candidate setting preserving measured baseline quality: {best['candidate_k']}"
        )
    else:
        print(f"\nEvaluated candidate setting: {best['candidate_k']}")
    print(
        "This is provisional; review returned jobs and expand the labeled test set before changing the production setting."
    )

    if not args.skip_generation:
        query = next(
            (case["query"] for case in active if case["title"] is not None), None
        )
        if query:
            print("\nMeasuring full answer (including Ollama) ...", flush=True)
            report["generation"].append(
                evaluate_generation(query, resources, best["candidate_k"])
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "evaluation_results.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out}")
    print(
        "Hit@5 and MRR use known target labels only; this is not exhaustive relevance accuracy."
    )


if __name__ == "__main__":
    main()
