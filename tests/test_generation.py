import json
import pytest
import app


def get_sources():
    return [
        {
            "reference": 1,
            "job": {
                "job_id": "1",
                "title": "Software Developer",
                "company": "Example Company",
                "salary_amount": None,
                "source_url": "https://sabbar.com/ar/jobs/example"
            },
            "evidence": "Software development"
        }
    ]


def test_valid_citation():
    response = json.dumps({
        "answer": "[1] Software Developer",
        "references": [1]
    })

    answer, sources = app.validate_generated(
        response, get_sources()
    )

    assert "[1]" in answer
    assert len(sources) == 1


def test_invalid_citation():
    response = json.dumps({
        "answer": "[9] Software Developer",
        "references": [9]
    })

    with pytest.raises(ValueError):
        app.validate_generated(response, get_sources())


def test_inconsistent_citations():
    response = json.dumps({
        "answer": "[1] Software Developer",
        "references": []
    })

    with pytest.raises(ValueError):
        app.validate_generated(response, get_sources())


def test_invented_job_title():
    response = json.dumps({
        "answer": "[1] Data Scientist",
        "references": [1]
    })

    with pytest.raises(ValueError):
        app.validate_generated(response, get_sources())


def test_invalid_json():
    with pytest.raises(ValueError):
        app.validate_generated(
            "Invalid response",
            get_sources()
        )


def test_no_matching_answer():
    response = json.dumps({
        "answer": "لا توجد وظائف مطابقة",
        "references": []
    })

    answer, sources = app.validate_generated(
        response, get_sources()
    )

    assert answer is None
    assert sources == []


def test_missing_salary_in_context():
    context = json.loads(
        app.build_context(get_sources())
    )

    assert context[0]["salary_amount"] is None
    assert context[0]["salary_display"] == "غير مذكور"