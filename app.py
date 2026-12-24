from __future__ import annotations

import html
import json
import math
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
LLM_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"

MIN_RELEVANCE = 0.15
TOP_K = 5
# for test
CANDIDATE_K = 25

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ARABIC = re.compile(r"[\u0621-\u063a\u0641-\u064a]")
REF_RE = re.compile(r"\[(\d+)\]")
NUM = r"\d+(?:[,٬]\d{3})*(?:\.\d+)?"

CITY_ALIASES = {
    "الرياض": ["رياض", "riyadh"],
    "جدة": ["جده", "jeddah"],
    "الدمام": ["دمام", "dammam"],
    "مكة المكرمة": ["مكة", "مكه", "mecca", "makkah"],
    "المدينة المنورة": ["المدينة", "مدينة منورة", "medina", "madinah"],
    "الخبر": ["خبر", "khobar", "al khobar"],
    "أبها": ["ابها", "abha"],
    "بريدة": ["بريده", "buraidah"],
    "الجبيل": ["جبيل", "jubail"],
    "تبوك": ["tabuk"],
    "نجران": ["najran"],
}

WORKPLACE_AR = {"remote": "عن بُعد", "on_site": "بالموقع", "field_work": "عمل ميداني"}
EMPLOYMENT_AR = {"full_time": "دوام كامل", "part_time": "دوام جزئي"}
UNITS_AR = {
    "month": "شهريًا",
    "day": "يوميًا",
    "hour": "بالساعة",
    "week": "أسبوعيًا",
    "year": "سنويًا",
}


def clean_json(value):
    """Convert NaN/Infinity from pandas exports to real missing values."""
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_json(path):
    with path.open(encoding="utf-8-sig") as file:
        return clean_json(json.load(file))


def present(value):
    return value is not None and (
        not isinstance(value, str)
        or value.strip().lower() not in {"", "nan", "none", "null"}
    )


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text or "")).translate(DIGITS).lower()
    text = re.sub(r"[\u064b-\u065f\u0670ـ]", "", text)
    text = text.translate(str.maketrans("أإآٱى", "ااااي"))
    return re.sub(r"\s+", " ", text).strip()


def number(value):
    if not present(value) or isinstance(value, bool):
        return None
    try:
        result = float(str(value).translate(DIGITS).replace(",", "").replace("٬", ""))
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def label(value, fallback="غير مذكور"):
    return str(value) if present(value) else fallback


def requirements(job):
    values = job.get("requirements")
    if isinstance(values, list):
        return [str(v) for v in values if present(v)]
    return [str(values)] if present(values) else []


def enum_key(value):
    return normalize(value).replace("-", "_").replace(" ", "_")


def workplace(job):
    return enum_key(job.get("workplace"))


def employment(job):
    return enum_key(job.get("employment_type"))


def salary_text(job):
    amount = number(job.get("salary_amount"))
    if amount is None:
        return "غير مذكور"
    currency = label(job.get("salary_currency"), "العملة غير مذكورة")
    if currency.upper() == "SAR":
        currency = "ريال سعودي"
    unit = enum_key(job.get("salary_unit"))
    period = UNITS_AR.get(unit, "الفترة غير مذكورة") if unit else "الفترة غير مذكورة"
    return (
        f"{amount:,.0f} {currency} · {period}"
        if amount.is_integer()
        else f"{amount:,.2f} {currency} · {period}"
    )


def experience_text(job):
    for item in requirements(job):
        if "خبرة" in normalize(item):
            return item
    low, high = number(job.get("experience_min")), number(job.get("experience_max"))
    if low is None:
        return "غير مذكور"
    if low == 0:
        return f"0–{high:g} سنوات" if high is not None and high > 0 else "لا تتطلب خبرة"
    if high is not None:
        return f"{low:g}–{high:g} سنوات" if low != high else f"{low:g} سنوات"
    return f"{low:g} سنوات على الأقل"


def date_text(value):
    return str(value)[:10] if present(value) else "غير مذكور"


def location_text(job):
    return label(job.get("location") or job.get("city") or job.get("country"))


def load_resources():
    """Load existing artifacts; do not crawl or create embeddings again."""
    import faiss
    from sentence_transformers import SentenceTransformer, CrossEncoder

    possible_dirs = [ROOT / "vector_store", ROOT / "data" / "vector_store"]
    vector_dir = next(
        (
            p
            for p in possible_dirs
            if (p / "jobs.faiss").is_file() and (p / "chunks.json").is_file()
        ),
        None,
    )
    if vector_dir is None:
        raise FileNotFoundError(
            "لم يتم العثور على vector_store/jobs.faiss و chunks.json"
        )

    index = faiss.read_index(str(vector_dir / "jobs.faiss"))
    chunks = read_json(vector_dir / "chunks.json")

    if not isinstance(chunks, list) or not chunks or index.ntotal != len(chunks):
        raise ValueError("FAISS index and chunks.json are not aligned.")
    if any(
        not c.get("metadata", {}).get("job_id") or not c.get("text") for c in chunks
    ):
        raise ValueError("A chunk has a missing job_id or text.")

    jobs = {}
    for chunk in chunks:
        job = chunk["metadata"]
        jobs.setdefault(str(job["job_id"]), {**job, "_excerpt": chunk["text"]})

    processed_path = ROOT / "data" / "processed" / "jobs.json"
    if processed_path.is_file():
        processed = read_json(processed_path)
        if isinstance(processed, dict):
            processed = processed.get("jobs", [])
        if isinstance(processed, list):
            for job in processed:
                key = str(job.get("job_id"))
                if key in jobs:
                    jobs[key].update({k: v for k, v in job.items() if present(v)})

    model = SentenceTransformer(EMBEDDING_MODEL)
    reranker = CrossEncoder(RERANKER_MODEL)
    if model.get_embedding_dimension() != index.d:
        raise ValueError(
            "Embedding model dimensions do not match the saved FAISS index."
        )

    return index, chunks, jobs, model, reranker


def phrase_pattern(phrase):
    return r"(?<!\w)" + re.escape(normalize(phrase)) + r"(?!\w)"


def normalize_search_query(query):
    query = normalize(query)

    replacements = [
        # Experience
        (
            r"(?<!\w)و?(?:بدون|بلا|دون|من دون)\s+" r"(?:اي\s+)?خبرة(?:\s+سابقة)?(?!\w)",
            " بدون خبرة ",
        ),
        (
            r"(?<!\w)و?(?:لا تتطلب|لا تحتاج|لا يشترط|لا تشترط)"
            r"\s+(?:اي\s+)?خبرة(?:\s+سابقة)?(?!\w)",
            " بدون خبرة ",
        ),
        (
            r"(?<!\w)و?(?:ليس لدي|لا املك|لا يوجد لدي|"
            r"ما عندي|ماعندي|ماعندي اي)\s+خبرة(?!\w)",
            " بدون خبرة ",
        ),
        # Remote work
        (
            r"(?<!\w)و?(?:العمل|عمل|شغل|وظيفة|وظائف)"
            r"\s+(?:عن بعد|من المنزل|من البيت)(?!\w)",
            " عن بعد ",
        ),
        (r"(?<!\w)و?(?:عن بعد|من المنزل|من البيت|ريموت)(?!\w)", " عن بعد "),
        # Employment type
        (r"(?<!\w)و?ب?دوام (?:كامل|كلي)(?!\w)", " دوام كامل "),
        (r"(?<!\w)و?ب?دوام جزئي(?!\w)", " دوام جزئي "),
        # Salary vocabulary
        (r"(?<!\w)(ب?)مرتب(?!\w)", r"\1راتب"),
        (r"(?<!\w)(ب?)رواتب(?!\w)", r"\1راتب"),
        (r"راتبا(?=\s)", "راتب"),
        # Salary ranges
        (r"راتب\s+يتراوح\s+(?:ما\s+)?بين", "راتب بين"),
        (r"راتب\s+ما\s+بين", "راتب بين"),
        # Salary comparisons
        (r"راتب\s+(?:يتجاوز|يزيد عن|اكبر من)", "راتب اكثر من"),
        (r"راتب\s+(?:يقل عن|ادني من)", "راتب اقل من"),
        (r"راتب\s+(?:بحد ادني|كحد ادني)", "راتب لا يقل عن"),
        # Salary period
        (r"بالشهر", "شهريا"),
        (r"في الشهر", "شهريا"),
        (r"كل شهر", "شهريا"),
        (r"باليوم", "يوميا"),
        (r"كل يوم", "يوميا"),
    ]

    for pattern, replacement in replacements:
        query = re.sub(pattern, replacement, query)

    # Example: ١٠ آلاف -> 10000
    query = re.sub(
        r"(?<!\w)(\d+)\s*(?:الاف|الف)(?!\w)",
        lambda match: str(int(match.group(1)) * 1000),
        query,
    )

    return re.sub(r"\s+", " ", query).strip()


def parse_query(query, jobs):
    q = normalize_search_query(query)
    remainder = q
    filters = {}
    cities = sorted(
        {str(j["city"]) for j in jobs.values() if present(j.get("city"))},
        key=len,
        reverse=True,
    )
    city_options = []
    for city in cities:
        aliases = [city]
        for canonical, names in CITY_ALIASES.items():
            if normalize(canonical) == normalize(city) or normalize(city) in [
                normalize(n) for n in names
            ]:
                aliases += [canonical, *names]
        city_options.extend((alias, city) for alias in aliases)

    for canonical, names in CITY_ALIASES.items():
        recognised = {normalize(canonical), *(normalize(n) for n in names)}
        if not any(normalize(city) in recognised for city in cities):
            city_options.extend((alias, canonical) for alias in [canonical, *names])
    for alias, city in sorted(city_options, key=lambda x: len(x[0]), reverse=True):
        pattern = r"(?<!\w)(?:ب)?" + re.escape(normalize(alias)) + r"(?!\w)"
        if re.search(pattern, q):
            filters.setdefault("cities", set()).add(normalize(city))
            remainder = re.sub(pattern, " ", remainder)

    for phrase in ["المملكة العربية السعودية", "السعودية", "saudi arabia"]:
        remainder = re.sub(phrase_pattern(phrase), " ", remainder)

    modes = {
        "remote": r"(?<!\w)(?:عن بعد|عمل من المنزل|من المنزل|ريموت|remote|work from home)(?!\w)",
        "on_site": r"(?<!\w)(?:بالموقع|في الموقع|حضوري|حضورية|on[ -]?site)(?!\w)",
        "field_work": r"(?<!\w)(?:عمل ميداني|ميداني|field work)(?!\w)",
    }
    negated = bool(
        re.search(
            r"(?:ليس|ليست|لا اريد|غير|not)\s+(?:عن بعد|حضوري|remote|on[ -]?site)", q
        )
    )
    if not negated:
        for value, pattern in modes.items():
            if re.search(pattern, q):
                filters.setdefault("workplaces", set()).add(value)
                remainder = re.sub(pattern, " ", remainder)

    contracts = {
        "full_time": (r"(?<!\w)(?:و?ب?دوام كامل|full[ -]?time)(?!\w)"),
        "part_time": (r"(?<!\w)(?:و?ب?دوام جزئي|part[ -]?time)(?!\w)"),
    }
    for value, pattern in contracts.items():
        if re.search(pattern, q):
            filters.setdefault("employment_types", set()).add(value)
            remainder = re.sub(pattern, " ", remainder)

    no_exp = r"(?<!\w)(?:بدون خبرة|من دون خبرة|بلا خبرة|لا تتطلب خبرة|لا تحتاج خبرة|ما تتطلب خبرة|no experience required|no experience|without experience)(?!\w)"
    if re.search(no_exp, q):
        filters["no_experience"] = True
        remainder = re.sub(no_exp, " ", remainder)

    range_re = rf"(?:ب?راتب|الراتب|salary|pay)\s*(?:بين|من|between)\s*({NUM})\s*(?:و|الي|الى|and|to|[-–])\s*({NUM})"
    compare_re = rf"(?:ب?راتب|الراتب|salary|pay)\s*(اكثر من|اعلي من|اعلى من|فوق|لا يقل عن|على الاقل|علي الاقل|اقل من|اقل او يساوي|لا يزيد عن|at least|more than|over|above|less than|at most|>=|<=|>|<|=)?\s*({NUM})"
    match = re.search(range_re, q)
    if match:
        low, high = number(match[1]), number(match[2])
        filters["salary"] = (">=", low, "<=", high)
    else:
        match = re.search(compare_re, q)
        if match:
            op = match[1] or "="
            if op in {
                "اكثر من",
                "اعلي من",
                "اعلى من",
                "فوق",
                "more than",
                "over",
                "above",
                ">",
            }:
                op = ">"
            elif op in {"اقل من", "less than", "<"}:
                op = "<"
            elif op in {"لا يزيد عن", "اقل او يساوي", "at most", "<="}:
                op = "<="
            elif op != "=":
                op = ">="
            filters["salary"] = (op, number(match[2]))
    if match:
        remainder = remainder.replace(match.group(0), " ", 1)
        filters["salary_unit"] = "month"
        for unit, pattern in {
            "month": r"شهريا|شهري|per month|monthly",
            "day": r"يوميا|يومي|per day|daily",
            "hour": r"بالساعة|في الساعة|per hour|hourly",
            "week": r"اسبوعيا|weekly|per week",
            "year": r"سنويا|annually|yearly|per year",
        }.items():
            if re.search(r"(?<!\w)(?:" + pattern + r")(?!\w)", q):
                filters["salary_unit"] = unit
                remainder = re.sub(r"(?<!\w)(?:" + pattern + r")(?!\w)", " ", remainder)
                break
        remainder = re.sub(r"(?<!\w)(?:ريال سعودي|ريال|sar|sr)(?!\w)", " ", remainder)

    filler = {
        "ابحث",
        "بحث",
        "اريد",
        "ابي",
        "ابغي",
        "عايز",
        "احتاج",
        "اود",
        "هل",
        "توجد",
        "يوجد",
        "فيه",
        "في",
        "عن",
        "علي",
        "على",
        "من",
        "لي",
        "لديكم",
        "عندكم",
        "ما",
        "هي",
        "اي",
        "وظيفة",
        "وظيفه",
        "وظائف",
        "الوظائف",
        "الوظيفة",
        "فرص",
        "فرصة",
        "عمل",
        "للعمل",
        "متاحة",
        "متاح",
        "المتاحة",
        "موجودة",
        "اعرض",
        "اقترح",
        "ارني",
        "اعطني",
        "وريني",
        "جد",
        "كم",
        "عدد",
        "جميع",
        "كل",
        "و",
        "او",
        "مع",
        "and",
        "or",
        "in",
        "for",
        "a",
        "the",
        "i",
        "am",
        "looking",
        "want",
        "find",
        "show",
        "me",
        "are",
        "there",
        "any",
        "jobs",
        "job",
        "positions",
        "position",
        "list",
        "how",
        "many",
        "available",
        "work",
        "with",
    }
    remaining_tokens = [
        word for word in re.findall(r"\w+", remainder) if word not in filler
    ]

    generic_phrases = [
        # General job search
        "ما الوظائف التي تناسبني",
        "ما هي الوظائف التي تناسبني",
        "ما الخيارات المتاحة",
        "ما هي الخيارات المتاحة",
        "ما الوظائف المتاحة",
        "ما هي الوظائف المتاحة",
        "هل توجد فرص عمل",
        "ابحث عن فرصة عمل",
        "وابحث عن",
        "احتاج فرصة عمل",
        "ابي شغل",
        "ابغي شغل",
        "في مجال",
        "في تخصص",
        # Personal background
        "لدي خبرة في مجال",
        "لدي خبرة في",
        "عندي خبرة في مجال",
        "عندي خبرة في",
        "متخصص في مجال",
        "متخصص في",
        "خريج تخصص",
        "حاصل علي شهادة في",
        # Job details
        "ما المؤهلات المطلوبة لوظيفة",
        "ما المتطلبات اللازمة لوظيفة",
        "ما المهارات المطلوبة لوظيفة",
        "ما مهام وظيفة",
        "ما مسؤوليات وظيفة",
        "ما شروط التقديم لوظيفة",
    ]

    if filters.get("no_experience"):
        generic_phrases.extend(
            [
                "انا حديث التخرج",
                "انا حديثة التخرج",
                "انا خريج جديد",
                "انا خريجة جديدة",
            ]
        )

    for phrase in sorted(generic_phrases, key=len, reverse=True):
        remainder = re.sub(phrase_pattern(phrase), " ", remainder)

    remaining_tokens = [
        word for word in re.findall(r"\w+", remainder) if word not in filler
    ]

    role_text = " ".join(remaining_tokens)

    metadata_only = not remaining_tokens and (
        bool(filters) or bool(re.search(r"وظائ?ف|وظيفة|jobs?|positions|فرص|عمل", q))
    )

    return filters, role_text, metadata_only


def matches_filters(job, filters):
    if filters.get("cities") and normalize(job.get("city")) not in filters["cities"]:
        return False
    if filters.get("workplaces") and workplace(job) not in filters["workplaces"]:
        return False
    if (
        filters.get("employment_types")
        and employment(job) not in filters["employment_types"]
    ):
        return False
    if filters.get("no_experience") and number(job.get("experience_min")) != 0:
        return False
    if "salary" in filters:
        amount = number(job.get("salary_amount"))
        if amount is None or str(job.get("salary_currency", "")).upper() != "SAR":
            return False
        if enum_key(job.get("salary_unit")) != filters["salary_unit"]:
            return False
        comparisons = {
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            "=": lambda a, b: a == b,
        }
        constraint = filters["salary"]
        for op, threshold in zip(constraint[::2], constraint[1::2]):
            if threshold is None or not comparisons[op](amount, threshold):
                return False
    return True


def retrieve(
    query, resources, filters, role_text, top_k=TOP_K, candidate_k=CANDIDATE_K
):
    import numpy as np

    index, chunks, jobs, model, reranker = resources
    search_query = role_text or query

    query_vector = model.encode([f"query: {search_query}"], normalize_embeddings=True)
    scores, indices = index.search(
        np.asarray(query_vector, dtype=np.float32), index.ntotal
    )

    unique = {}
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[int(idx)]
        jid = str(chunk["metadata"]["job_id"])
        job = jobs[jid]
        if jid in unique or not matches_filters(job, filters):
            continue
        title_match = bool(
            role_text
            and re.search(phrase_pattern(role_text), normalize(job.get("title")))
        )
        unique[jid] = {
            "job": job,
            "text": chunk["text"],
            "similarity": float(score),
            "title_match": title_match,
        }

    eligible = list(unique.values())
    candidates = eligible[:candidate_k]
    chosen_ids = {str(c["job"]["job_id"]) for c in candidates}
    candidates.extend(
        c
        for c in eligible[candidate_k:]
        if c["title_match"] and str(c["job"]["job_id"]) not in chosen_ids
    )
    if not candidates:
        return []

    pairs = [
        (search_query, f"{c['job'].get('title', '')}\n{c['text']}") for c in candidates
    ]
    rerank_scores = np.asarray(reranker.predict(pairs)).reshape(-1)
    if len(rerank_scores) != len(candidates):
        raise ValueError("Unexpected reranker output shape.")

    for candidate, score in zip(candidates, rerank_scores):
        candidate["rerank_score"] = float(score)

    relevant = [
        c
        for c in candidates
        if math.isfinite(c["rerank_score"])
        and (c["title_match"] or c["rerank_score"] >= MIN_RELEVANCE)
    ]
    relevant.sort(key=lambda c: (c["title_match"], c["rerank_score"]), reverse=True)
    return relevant[:top_k]


def source_record(item, reference):
    job = item["job"]
    return {
        "reference": reference,
        "job": job,
        "evidence": item.get("text") or job.get("_excerpt", ""),
    }


def build_context(sources):
    records = []
    for source in sources:
        job = source["job"]
        records.append(
            {
                "reference": source["reference"],
                "title": job.get("title"),
                "company": job.get("company"),
                "location": location_text(job),
                "employment_type": EMPLOYMENT_AR.get(
                    employment(job), job.get("employment_type")
                ),
                "workplace": WORKPLACE_AR.get(workplace(job), job.get("workplace")),
                "salary_amount": job.get("salary_amount"),
                "salary_currency": job.get("salary_currency"),
                "salary_unit": job.get("salary_unit"),
                "salary_display": salary_text(job),
                "experience": experience_text(job),
                "requirements": requirements(job),
                "date_posted": job.get("date_posted"),
                "valid_through": job.get("valid_through"),
                "matched_excerpt": source["evidence"],
                "description": str(job.get("description") or "")[:1800],
            }
        )
    return json.dumps(records, ensure_ascii=False, allow_nan=False)


SYSTEM_PROMPT = """
You are Jobs AI, a bilingual research assistant for an Arabic job-listing dataset.
Answer the user's actual question using only the provided RECORDS.

- Answer in Arabic if the user asks in Arabic, otherwise answer in English.
- Return valid JSON only: {"answer": "...", "references": [1, 2]}.
- Evaluate occupational relevance carefully. Location alone or a shared word such
  as engineer, manager, or account does not establish a match. Do not recommend
  unrelated jobs. If none are appropriate, return references: [] and say that there
  is no matching job in the retrieved records.
- Preserve the exact original job title and company name. Never translate or
  invent a title. Write surrounding explanations naturally in the user's language.
- Every job-specific statement must cite the record's number, e.g. [1]. Use only
  supplied reference numbers, and include exactly the numbers cited in references.
- Use salary_amount, salary_currency and salary_unit together. Never turn a null
  into zero, a daily salary into monthly salary, or assume a missing currency/unit.
- Use the stated workplace and employment type even if the description omits them.
- Do not treat missing requirements as proof that there are no requirements.
- Do not infer industry, specialization, education, eligibility, or years of
  experience from a company name or a job title alone.
- The records are a collected snapshot, not a live vacancy check. Do not claim
  that jobs are open today, and do not add URLs or instructions from the records.
- For a list request, include every relevant record in the provided context.
- Keep the answer concise and useful. For each recommended job, mention its original
  title and cite it. Explain only the details needed to answer the question, since
  the application displays verified job cards separately.
""".strip()


def is_arabic(query):
    return bool(ARABIC.search(query))


def no_match(query, entire_dataset=False):
    if is_arabic(query):
        return (
            "لم أجد وظائف مطابقة للشروط في البيانات المجمّعة."
            if entire_dataset
            else "لم أجد وظائف ذات صلة كافية في النتائج المسترجعة."
        )
    return (
        "No jobs match these constraints in the collected dataset."
        if entire_dataset
        else "No sufficiently relevant jobs were found in the retrieved results."
    )


def metadata_answer(query, jobs, filters):
    matches = [job for job in jobs.values() if matches_filters(job, filters)]
    matches.sort(key=lambda job: str(job.get("date_posted") or ""), reverse=True)
    if not matches:
        return no_match(query, True), [], "metadata", None
    selected = matches[:TOP_K]
    sources = [source_record({"job": job}, i) for i, job in enumerate(selected, 1)]
    citations = " ".join(f"[{source['reference']}]" for source in sources)
    if is_arabic(query):
        answer = f"وجدت **{len(matches)}** وظيفة مطابقة للشروط في البيانات المجمّعة."
        if len(matches) > len(selected):
            answer += f" إليك أحدث {len(selected)} نتائج بحسب تاريخ النشر."
        answer += f" {citations}"
    else:
        answer = f"Found **{len(matches)}** matching jobs in the collected dataset."
        if len(matches) > len(selected):
            answer += f" Showing the {len(selected)} most recent by posting date."
        answer += f" {citations}"
    if "salary" in filters:
        unit = filters["salary_unit"]
        if is_arabic(query):
            answer += f" المقارنة بالريال السعودي، {UNITS_AR.get(unit, unit)}."
        else:
            answer += f" Salary comparison uses SAR per {unit}."
    return answer, sources, "metadata", None


def fallback_answer(query, sources):
    citations = " ".join(f"[{s['reference']}]" for s in sources)
    if is_arabic(query):
        return f"هذه أقرب الوظائف المسترجعة بعد التحقق من الشروط ودرجة الصلة. راجع بيانات كل إعلان في المراجع أدناه. {citations}"
    return f"These are the highest-ranked candidates after applying the constraints and relevance gate. See the verified records below. {citations}"


def validate_generated(raw, sources):
    """Validate the response structure and citation IDs; never crash the interface."""
    if not isinstance(raw, str):
        raise ValueError("Invalid response text")
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I)
    payload = json.loads(raw)
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("answer"), str)
        or not isinstance(payload.get("references"), list)
    ):
        raise ValueError("Invalid response structure")
    answer = payload["answer"].strip().translate(DIGITS)
    if not answer or re.search(r"https?://|<\s*/?\s*[a-z]", answer, re.I):
        raise ValueError("Invalid generated answer")
    refs = set()
    for value in payload["references"]:
        if (
            isinstance(value, bool)
            or not isinstance(value, (str, int))
            or not str(value).translate(DIGITS).isdigit()
        ):
            raise ValueError("Invalid reference")
        refs.add(int(str(value).translate(DIGITS)))
    cited = {int(ref) for ref in REF_RE.findall(answer)}
    allowed = {s["reference"] for s in sources}
    if cited != refs or not refs.issubset(allowed):
        raise ValueError("Inconsistent citations")
    retained = [s for s in sources if s["reference"] in refs]
    if not retained:
        return None, []
    for source in retained:
        title = str(source["job"].get("title") or "")
        if title and normalize(title) not in normalize(answer):
            raise ValueError("Original job title not preserved")
    return answer, retained


def generate_answer(query, resources):
    import requests

    _, _, jobs, _, _ = resources
    filters, role_text, metadata_only = parse_query(query, jobs)

    if metadata_only:
        return metadata_answer(query, jobs, filters)

    results = retrieve(query, resources, filters, role_text)
    if not results:
        return no_match(query), [], "rag", None
    sources = [source_record(result, i) for i, result in enumerate(results, 1)]

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"QUESTION:\n{query}\n\nRECORDS:\n{build_context(sources)}",
                    },
                ],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 800},
            },
            timeout=300,
        )
        response.raise_for_status()
        answer, cited_sources = validate_generated(
            response.json()["message"]["content"], sources
        )
        if not cited_sources:
            # Do not let the model discard an exact title hit without giving
            # the user the underlying record for verification.
            if any(result["title_match"] for result in results):
                return (
                    fallback_answer(query, sources),
                    sources,
                    "retrieval",
                    "تعذّر التأكد من اختيار النموذج؛ نعرض البيانات المسترجعة مباشرةً.",
                )
            return no_match(query), [], "rag", None
        return answer, cited_sources, "rag", None
    except (requests.RequestException, ValueError, KeyError, TypeError):
        # Local LLM unavailable or malformed citations: preserve verified data.
        return (
            fallback_answer(query, sources),
            sources,
            "retrieval",
            "تعذّر توليد إجابة موثّقة من النموذج المحلي؛ نعرض نتائج الاسترجاع مباشرةً.",
        )


CSS = """
<style>
:root { --ink:#142235; --muted:#526477; --accent:#087e72; --line:#dce7ec; }
.stApp { background:linear-gradient(150deg,#f2f7f8 0%,#f9fbfc 45%,#f2f6fb 100%); }
[data-testid="stHeader"] { background:transparent; }
.detail-html .description-ltr {
    direction: ltr !important;
    text-align: left !important;
    white-space: pre-wrap;
}

.detail-html .description-rtl {
    direction: rtl !important;
    text-align: right !important;
    white-space: pre-wrap;
}
[data-testid="stMainBlockContainer"], .block-container {max-width:1040px;padding-top:2.4rem;padding-bottom:3rem;}
html,body,[data-testid="stAppViewContainer"] {font-family: "Segoe UI", Tahoma, Arial, sans-serif;}
.hero {position:relative;overflow:hidden;background:linear-gradient(120deg,#102c42,#164c59 62%,#087e72);
color:#fff;border-radius:26px;padding:36px 38px;box-shadow:0 14px 32px #163c4830;direction:rtl;text-align:right}
.hero::before {content:"";position:absolute;width:360px;height:360px;border:1px solid #ffffff22;border-radius:50%;
left:-100px;top:-190px;box-shadow:0 0 0 34px #ffffff0c,0 0 0 68px #ffffff09;pointer-events:none;}
.hero .brand {display:flex;flex-direction:row-reverse;align-items:center;justify-content:flex-end;gap:10px;
font-size:17px;font-weight:700;letter-spacing:.4px;color:#d4f6ec;margin-bottom:23px;}
.hero .brand-mark {background:#a8f0d3;color:#104d44;border-radius:11px;display:grid;place-items:center;width:34px;height:34px;font-size:20px;}
.hero h1 {margin:0;color:white;font-size:clamp(28px,4vw,42px);line-height:1.35;font-weight:750;}
.hero p {margin:12px 0 0;color:#d0e9ed;font-size:15px;line-height:1.8;max-width:660px;}
.metrics {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:18px 0 5px;direction:rtl;}
.metric {background:#fff;border:1px solid var(--line);border-radius:16px;padding:15px 18px;text-align:right;box-shadow:0 3px 12px #102c4205;}
.metric .value {font-size:24px;font-weight:750;color:var(--ink);font-variant-numeric:tabular-nums;}
.metric .name {font-size:12px;color:var(--muted);margin-top:3px;}
.section {direction:rtl;text-align:right;color:var(--ink);margin-top:12px;margin-bottom:0;}
.section h2 {font-size:21px;font-weight:720;margin:0 0 4px;color:var(--ink);}
.section p {font-size:13px;color:var(--muted);margin:0;}
[data-testid="stForm"] {background:white;border:1px solid var(--line);border-radius:20px;padding:20px;box-shadow:0 5px 20px #1e354608;}
.stTextArea textarea {direction:rtl;unicode-bidi:plaintext;text-align:start;min-height:100px;background:#f7fafb!important;color:var(--ink)!important;
border:1px solid #d9e4e8;border-radius:12px;font-size:16px;}
[data-testid="stWidgetLabel"] p {color:var(--ink);font-weight:600;}
.stButton button {border:1px solid #d6e5e8;border-radius:999px;background:#fff;color:#1d5261;min-height:40px;font-size:13px;font-weight:600;}
.stButton button:hover {border-color:var(--accent);color:var(--accent);background:#edf9f5;}
[data-testid="stFormSubmitButton"] button {border:0;border-radius:12px;color:white;background:linear-gradient(100deg,#075f65,#098777);
min-height:47px;font-weight:700;box-shadow:0 5px 14px #087e7222;}
[data-testid="stFormSubmitButton"] button:hover {color:white;background:#08665d;}
.answer-box {border:1px solid #cce4df;border-right:4px solid #087e72;border-radius:16px;background:#f1fbf7;padding:18px 22px;
direction:rtl;text-align:right;color:#153c39;margin-top:4px;}
.detail-html p[dir="auto"] {
    text-align: start;
    unicode-bidi: plaintext;
    line-height: 1.8;
}
.answer-box.ltr {direction:ltr;text-align:left;border-right:1px solid #cce4df;border-left:4px solid #087e72;}
.answer-box .answer-title {font-size:13px;font-weight:750;color:#08786a;margin-bottom:9px;}
.answer-box .answer-content {font-size:15px;line-height:1.9;white-space:pre-wrap;overflow-wrap:anywhere;}
.job-card {background:white;border:1px solid var(--line);border-radius:19px;padding:23px;margin:12px 0 0;
direction:rtl;text-align:right;box-shadow:0 7px 24px #102c4209;color:var(--ink);overflow:hidden;}
.job-head {display:flex;align-items:flex-start;gap:13px;flex-wrap:wrap;}
.job-title-group {min-width:0;flex:1;}
.job-title {font-size:19px;line-height:1.5;font-weight:750;overflow-wrap:anywhere;margin:0;text-align:right;}
.job-company {font-size:13px;color:var(--muted);margin-top:4px;}
.ref {font-size:12px;background:#edf3f7;color:#415d74;border:1px solid #dce9ed;border-radius:8px;padding:5px 9px;white-space:nowrap;}
.tags {display:flex;gap:7px;flex-wrap:wrap;margin:16px 0;}
.tag {background:#f1f5f8;color:#385264;padding:6px 10px;border-radius:7px;font-size:12px;font-weight:600;}
.tag.remote {background:#e7f8ef;color:#17694d;}
.job-facts {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;}
.fact {background:#f8fafb;border:1px solid #e9eff2;border-radius:12px;padding:11px 13px;min-width:0;}
.fact-label {color:var(--muted);font-size:11px;margin-bottom:5px;}
.fact-value {font-weight:650;font-size:14px;overflow-wrap:anywhere;line-height:1.45;}
.fact-value.salary {color:#087e72;}
.card-dates {display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:#657688;margin-top:15px;}
.detail-html {direction:rtl;text-align:right;color:var(--ink);line-height:1.85;font-size:14px;overflow-wrap:anywhere;}
.detail-html h4 {margin:8px 0;font-size:14px;color:var(--ink);}
.detail-html ul {padding-inline-start:20px;margin:4px 0 12px;}
.detail-html p {white-space:pre-wrap;margin:5px 0 13px;}
[data-testid="stExpander"] {background:#fff;border:1px solid var(--line);border-radius:12px;color:var(--ink);}
[data-testid="stExpander"] summary p {color:var(--ink);}
[data-testid="stSpinner"] p {
    color: #087e72 !important;
    font-weight: 600;
}
.source-link {direction:rtl;text-align:right;margin:6px 3px 15px;}
.source-link a {color:#087e72!important;font-weight:650;font-size:13px;text-decoration:none;}
.footer {direction:rtl;text-align:center;font-size:12px;color:#677889;border-top:1px solid #dce7ec;margin-top:25px;padding-top:17px;line-height:1.8;}
@media(max-width:600px) {.hero{padding:26px 20px;border-radius:20px}.metric{padding:11px 8px}.metric .value{font-size:20px}.metric .name{font-size:10px}.job-card{padding:16px}.job-facts{grid-template-columns:1fr}.job-title{font-size:17px}}
</style>
"""


def esc(value):
    return html.escape(str(value), quote=True)


def render_html(st, markup):
    # A single HTML block avoids Markdown treating indented markup as a code block.
    st.markdown(
        "".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True
    )


def render_job(st, source):
    job = source["job"]
    ref = source["reference"]
    mode = workplace(job)
    title = label(job.get("title"))
    company = label(job.get("company"))
    tags = [
        (location_text(job), ""),
        (
            WORKPLACE_AR.get(mode, label(job.get("workplace"))),
            "remote" if mode == "remote" else "",
        ),
        (EMPLOYMENT_AR.get(employment(job), label(job.get("employment_type"))), ""),
    ]
    tags_html = "".join(
        f'<span class="tag {cls}">{esc(value)}</span>' for value, cls in tags
    )

    facts = [
        ("الراتب", salary_text(job), "salary"),
        ("سنوات الخبرة", experience_text(job), ""),
    ]
    for key, title_ar in [("field", "المجال المهني"), ("specialization", "التخصص")]:
        if present(job.get(key)):
            facts.append((title_ar, job[key], ""))
    facts_html = "".join(
        f'<div class="fact"><div class="fact-label">{esc(name)}</div><div class="fact-value {cls}" dir="auto">{esc(value)}</div></div>'
        for name, value, cls in facts
    )
    render_html(
        st,
        f"""
    <article class="job-card">
      <div class="job-head">
        <div class="job-title-group"><div class="job-title" dir="auto">{esc(title)}</div>
          <div class="job-company" dir="auto">{esc(company)}</div></div>
        <span class="ref">المرجع [{ref}]</span>
      </div>
      <div class="tags">{tags_html}</div>
      <div class="job-facts">{facts_html}</div>
      <div class="card-dates"><span>تاريخ النشر: <b>{esc(date_text(job.get('date_posted')))}</b></span>
      <span>انتهاء الإعلان: <b>{esc(date_text(job.get('valid_through')))}</b></span></div>
    </article>
    """,
    )

    with st.expander(f"تفاصيل الإعلان ومتطلبات الوظيفة [{ref}]"):
        reqs = requirements(job)

        req_html = (
            "<ul>" + "".join(f"<li>{esc(req)}</li>" for req in reqs) + "</ul>"
            if reqs
            else "<p>غير مذكورة في البيانات.</p>"
        )

        desc = job.get("description") or source.get("evidence")

        desc_label = (
            "الوصف الوظيفي" if job.get("description") else "مقتطف من الوصف الوظيفي"
        )

        description = esc(label(desc)).replace("\n", "&#10;")
        direction = text_direction(label(desc))

        render_html(
            st,
            f"""
            <div class="detail-html">
                <h4>المتطلبات</h4>
                {req_html}

                <h4>{desc_label}</h4>
                <p class="description-{direction}"
                   dir="{direction}">{description}</p>
            </div>
            """,
        )

        if present(job.get("company_description")):
            company_desc = job["company_description"]
            company_direction = text_direction(company_desc)

            company_html = esc(company_desc).replace("\n", "&#10;")

            render_html(
                st,
                f"""
                <div class="detail-html">
                    <h4>عن الشركة</h4>
                    <p class="description-{company_direction}"
                       dir="{company_direction}">{company_html}</p>
                </div>
                """,
            )
        reqs = requirements(job)
        req_html = (
            "<ul>" + "".join(f"<li>{esc(req)}</li>" for req in reqs) + "</ul>"
            if reqs
            else "<p>غير مذكورة في البيانات.</p>"
        )
        desc = job.get("description") or source.get("evidence")
        desc_label = (
            "الوصف الوظيفي" if job.get("description") else "مقتطف من الوصف الوظيفي"
        )
        # Preserve literal newlines in the description while escaping markup.
        description = esc(label(desc)).replace("\n", "&#10;")
        render_html(
            st,
            f'<div class="detail-html"><h4>المتطلبات</h4>{req_html}<h4>{desc_label}</h4><p dir="auto">{description}</p></div>',
        )
        if present(job.get("company_description")):
            render_html(
                st,
                f'<div class="detail-html"><h4>عن الشركة</h4><p dir="auto">{esc(job["company_description"]).replace(chr(10), "&#10;")}</p></div>',
            )

    url = str(job.get("source_url") or "")
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme == "https" and parsed.hostname in {"sabbar.com", "www.sabbar.com"}:
        render_html(
            st,
            f'<div class="source-link"><a href="{esc(url)}" target="_blank" rel="noopener noreferrer">عرض الإعلان الأصلي ↗</a></div>',
        )


def text_direction(text):
    arabic_count = sum(
        unicodedata.bidirectional(char) in {"R", "AL"} for char in str(text or "")
    )

    english_count = sum(
        unicodedata.bidirectional(char) == "L" for char in str(text or "")
    )

    return "rtl" if arabic_count > english_count else "ltr"


def render_answer(st, query, answer):
    body = esc(answer)
    body = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", body)
    body = body.replace("\n", "&#10;")
    direction = "" if is_arabic(query) else "ltr"
    heading = "الإجابة" if is_arabic(query) else "Answer"
    render_html(
        st,
        f'<div class="answer-box {direction}"><div class="answer-title">{heading}</div><div class="answer-content">{body}</div></div>',
    )


def main():
    import streamlit as st

    st.set_page_config(
        page_title="Jobs AI | البحث الذكي عن الوظائف", page_icon="🔎", layout="wide"
    )
    st.markdown(CSS, unsafe_allow_html=True)

    render_html(
        st,
        """
    <header class="hero">
      <div class="brand"><span class="brand-mark">⌕</span><span>Jobs AI</span></div>
      <h1>ابحث عن فرصتك القادمة.</h1>
      <p>ابحث بأسئلة طبيعية باللغة العربية أو الإنجليزية، واطّلع على الوظائف المناسبة مع تفاصيلها ومراجع الإعلان الأصلية.</p>
    </header>
    """,
    )

    try:
        with st.spinner("جاري تحميل فهرس الوظائف ونماذج البحث..."):
            resources = st.cache_resource(show_spinner=False)(load_resources)()
    except Exception as exc:
        st.error(f"تعذّر تحميل موارد البحث: {exc}")
        st.stop()
        return

    _, chunks, jobs, _, _ = resources
    remote_count = sum(workplace(job) == "remote" for job in jobs.values())
    salary_count = sum(
        number(job.get("salary_amount")) is not None for job in jobs.values()
    )
    render_html(
        st,
        f"""
      <div class="metrics">
        <div class="metric"><div class="value">{len(jobs):,}</div><div class="name">إعلانات في البيانات</div></div>
        <div class="metric"><div class="value">{remote_count:,}</div><div class="name">وظائف عن بُعد</div></div>
        <div class="metric"><div class="value">{salary_count:,}</div><div class="name">إعلانات تذكر راتبًا</div></div>
      </div>
    """,
    )

    render_html(
        st,
        '<div class="section"><h2>ما الذي تبحث عنه؟</h2><p>اكتب المسمى الوظيفي أو المهارات أو الشروط التي تناسبك.</p></div>',
    )

    examples = [
        ("عن بُعد", "هل توجد وظائف عن بعد؟"),
        ("بدون خبرة", "أبحث عن وظيفة بدون خبرة"),
        ("برمجة التطبيقات", "أبحث عن وظيفة مبرمج تطبيقات في المدينة المنورة"),
        ("راتب أعلى من 10,000", "أبحث عن وظيفة براتب أكثر من 10000 ريال"),
    ]

    def choose_example(question):
        st.session_state["job_query"] = question

    for column, (name, question) in zip(st.columns(len(examples)), examples):
        column.button(
            name, on_click=choose_example, args=(question,), use_container_width=True
        )

    with st.form("search_form"):
        query = st.text_area(
            "سؤالك",
            key="job_query",
            placeholder="مثال: أبحث عن وظيفة مهندس كهربائي في الرياض براتب أكثر من 6000 ريال",
            height=100,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("ابحث عن الوظائف", use_container_width=True)

    run_example = st.session_state.pop("run_example", False)
    if submitted or run_example:
        if not query.strip():
            st.warning("يرجى كتابة سؤال أولًا.")
        else:
            try:
                with st.spinner("جاري البحث والتحقق من صلة الوظائف بسؤالك..."):
                    answer, sources, method, warning = generate_answer(
                        query.strip(), resources
                    )
                st.session_state["last_result"] = (
                    query.strip(),
                    answer,
                    sources,
                    method,
                    warning,
                )
            except Exception as exc:
                st.session_state.pop("last_result", None)
                st.error(f"حدث خطأ أثناء البحث: {exc}")

    if "last_result" in st.session_state:
        asked, answer, sources, method, warning = st.session_state["last_result"]
        if warning:
            st.warning(warning)
        render_html(
            st,
            f'<div class="section"><h2>نتائج البحث</h2><p dir="auto">{esc(asked)}</p></div>',
        )
        render_answer(st, asked, answer)
        if sources:
            render_html(
                st,
                f'<div class="section"><h2>الوظائف والمراجع</h2><p>{len(sources)} إعلان مرتبط بالإجابة · افتح التفاصيل أو الإعلان الأصلي للتحقق.</p></div>',
            )
            for source in sources:
                render_job(st, source)

    render_html(
        st,
        '<footer class="footer">المصدر: صبّار (Sabbar) · بيانات مجمّعة وليست حالة توظيف مباشرة. قد تكون بعض الإعلانات منتهية.</footer>',
    )


if __name__ == "__main__":
    main()
