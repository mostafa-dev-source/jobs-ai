import pytest
import app

# Sample job metadata

ARABIC_JOBS = {
    "1": {
        "city": "الرياض",
        "workplace": "remote",
        "employment_type": "part_time",
        "experience_min": 0,
        "salary_amount": 8000,
        "salary_currency": "SAR",
        "salary_unit": "month",
    },
    "2": {
        "city": "الرياض",
        "workplace": "on_site",
        "employment_type": "full_time",
        "experience_min": 2,
        "salary_amount": 12000,
        "salary_currency": "SAR",
        "salary_unit": "month",
    },
    "3": {
        "city": "جدة",
        "workplace": "remote",
        "employment_type": "full_time",
        "experience_min": 0,
        "salary_amount": 6000,
        "salary_currency": "SAR",
        "salary_unit": "month",
    },
    "4": {
        "city": "جدة",
        "workplace": "on_site",
        "employment_type": "full_time",
        "experience_min": 5,
        "salary_amount": 10000,
        "salary_currency": "SAR",
        "salary_unit": "month",
    },
    "5": {
        "city": "الرياض",
        "workplace": "remote",
        "employment_type": "part_time",
        "experience_min": 0,
        "salary_amount": 500,
        "salary_currency": "SAR",
        "salary_unit": "day",
    },
    "6": {
        "city": None,
        "workplace": "remote",
        "employment_type": "part_time",
        "experience_min": 0,
        "salary_amount": 9000,
        "salary_currency": "SAR",
        "salary_unit": "month",
    },
}


# Basic metadata tests


def test_arabic_normalization():
    assert app.normalize("عَن بُعد") == "عن بعد"


def test_arabic_numbers():
    assert app.number("١٠٬٠٠٠") == 10000


def test_missing_salary():
    assert app.salary_text({"salary_amount": None}) == "غير مذكور"


def test_remote_filter():
    filters = {"workplaces": {"remote"}}

    assert app.matches_filters({"workplace": "remote"}, filters)

    assert not app.matches_filters({"workplace": "on_site"}, filters)


def test_experience_filter():
    filters = {"no_experience": True}

    assert app.matches_filters({"experience_min": 0}, filters)

    assert not app.matches_filters({"experience_min": 5}, filters)

    assert not app.matches_filters({"experience_min": None}, filters)


def test_salary_filter():
    filters = {"salary": (">", 10000), "salary_unit": "month"}

    job = {"salary_amount": 12500, "salary_currency": "SAR", "salary_unit": "month"}

    assert app.matches_filters(job, filters)

    job["salary_amount"] = 10000
    assert not app.matches_filters(job, filters)

    job["salary_amount"] = 12500
    job["salary_unit"] = "day"

    assert not app.matches_filters(job, filters)


def test_query_parsing():
    filters, role, metadata_only = app.parse_query(
        "أبحث عن وظيفة مهندس برمجيات في الرياض", ARABIC_JOBS
    )

    assert role == "مهندس برمجيات"
    assert filters["cities"] == {"الرياض"}
    assert not metadata_only


# Advanced Arabic query tests


@pytest.mark.parametrize(
    "query, expected",
    [
        ("أبحث عن وظيفة عن بُعد بدون خبرة في الرياض براتب أكثر من ٧٠٠٠ ريال", {"1"}),
        ("أريد وظيفة بدوام جزئي عن بعد في الرياض", {"1", "5"}),
        ("أبحث عن وظيفة بدوام كامل في جدة", {"3", "4"}),
        ("وظائف في جدة أو الرياض براتب بين ٦٠٠٠ و١٠٠٠٠ ريال", {"1", "3", "4"}),
        ("أبحث عن وظيفة في جدة براتب أقل من ١٠٠٠٠ ريال", {"3"}),
        ("أبحث عن وظيفة براتب أكثر من ١٠٬٠٠٠ ريال شهريًا", {"2"}),
        ("أبحث عن وظيفة براتب أكثر من ٣٠٠ ريال يوميًا", {"5"}),
        ("أبحث عن وظيفة بالرياض براتب ١٢٠٠٠ ريال", {"2"}),
        ("أبحث عن وظيفة بدون خبرة وبدوام كامل", {"3"}),
        ("أبحث عن وظيفة في تبوك", set()),
        ("أبحث عن وظيفة عن بعد براتب لا يقل عن ٨٠٠٠ ريال", {"1", "6"}),
    ],
)
def test_advanced_arabic_queries(query, expected):
    filters, role, metadata_only = app.parse_query(query, ARABIC_JOBS)

    actual = {
        job_id
        for job_id, job in ARABIC_JOBS.items()
        if app.matches_filters(job, filters)
    }

    assert metadata_only
    assert actual == expected


# Complex search intent


def test_complex_arabic_subject():
    query = (
        "أبحث عن وظيفة مهندس برمجيات في الرياض " "بدوام كامل وبراتب أكثر من ١٠٠٠٠ ريال"
    )

    filters, role, metadata_only = app.parse_query(query, ARABIC_JOBS)

    assert role == "مهندس برمجيات"
    assert filters["cities"] == {"الرياض"}
    assert filters["employment_types"] == {"full_time"}
    assert filters["salary"] == (">", 10000)
    assert not metadata_only
