import json
import requests
import pytest
import app

from contextlib import nullcontext


@pytest.fixture
def resources():
    job = {
        "job_id": "1",
        "title": "Software Developer",
        "company": "Example Company",
        "city": "الرياض",
        "location": "الرياض",
        "workplace": "remote",
        "employment_type": "full_time",
        "experience_min": 0,
        "salary_amount": 8000,
        "salary_currency": "SAR",
        "salary_unit": "month",
        "requirements": ["لا تتطلب خبرة"],
        "source_url": "https://sabbar.com/ar/jobs/example",
    }

    return None, [], {"1": job}, None, None


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": self.content}}


def mock_retrieve(query, resources, *args, **kwargs):
    return [
        {
            "job": resources[2]["1"],
            "text": "Software development",
            "title_match": True,
            "rerank_score": 0.95,
        }
    ]


# Successful RAG workflow


def test_successful_search(monkeypatch, resources):
    monkeypatch.setattr(app, "retrieve", mock_retrieve)

    response = json.dumps(
        {"answer": "[1] Software Developer براتب 8000 ريال سعودي.", "references": [1]}
    )

    monkeypatch.setattr(
        requests, "post", lambda *args, **kwargs: FakeResponse(response)
    )

    answer, sources, method, warning = app.generate_answer(
        "أبحث عن وظيفة مطور برمجيات", resources
    )

    assert method == "rag"
    assert len(sources) == 1
    assert "[1]" in answer
    assert warning is None


# No matching jobs


def test_empty_search_results(monkeypatch, resources):
    monkeypatch.setattr(app, "retrieve", lambda *args, **kwargs: [])

    def unexpected_request(*args, **kwargs):
        pytest.fail("Ollama should not be called")

    monkeypatch.setattr(requests, "post", unexpected_request)

    answer, sources, method, warning = app.generate_answer(
        "أبحث عن وظيفة رائد فضاء", resources
    )

    assert sources == []
    assert "لم أجد" in answer


# Ollama connection failure


def test_ollama_connection_failure(monkeypatch, resources):
    monkeypatch.setattr(app, "retrieve", mock_retrieve)

    def connection_failure(*args, **kwargs):
        raise requests.ConnectionError("Ollama unavailable")

    monkeypatch.setattr(requests, "post", connection_failure)

    answer, sources, method, warning = app.generate_answer(
        "أبحث عن وظيفة مطور برمجيات", resources
    )

    assert method == "retrieval"
    assert len(sources) == 1
    assert warning is not None


# Invalid LLM response


def test_invalid_model_response(monkeypatch, resources):
    monkeypatch.setattr(app, "retrieve", mock_retrieve)

    monkeypatch.setattr(
        requests, "post", lambda *args, **kwargs: FakeResponse("Invalid JSON")
    )

    answer, sources, method, warning = app.generate_answer(
        "أبحث عن وظيفة مطور برمجيات", resources
    )

    assert method == "retrieval"
    assert len(sources) == 1
    assert warning is not None


# Metadata-only queries


def test_metadata_only_search(monkeypatch, resources):

    def unexpected_call(*args, **kwargs):
        pytest.fail("Retrieval and Ollama should not be called")

    monkeypatch.setattr(app, "retrieve", unexpected_call)
    monkeypatch.setattr(requests, "post", unexpected_call)

    answer, sources, method, warning = app.generate_answer(
        "هل توجد وظائف عن بعد؟", resources
    )

    assert method == "metadata"
    assert len(sources) == 1
    assert sources[0]["job"]["workplace"] == "remote"


# Original source preservation


def test_original_source(monkeypatch, resources):
    monkeypatch.setattr(app, "retrieve", mock_retrieve)

    response = json.dumps({"answer": "[1] Software Developer", "references": [1]})

    monkeypatch.setattr(
        requests, "post", lambda *args, **kwargs: FakeResponse(response)
    )

    answer, sources, method, warning = app.generate_answer(
        "Software Developer", resources
    )

    assert sources[0]["job"]["source_url"] == ("https://sabbar.com/ar/jobs/example")


# Safe HTML rendering


def test_safe_html_rendering(resources):

    class FakeStreamlit:
        def __init__(self):
            self.content = []

        def markdown(self, content, **kwargs):
            self.content.append(content)

        def expander(self, label):
            return nullcontext()

    job = resources[2]["1"].copy()
    job["description"] = "<script>unsafe code</script>"

    source = {"reference": 1, "job": job, "evidence": ""}

    ui = FakeStreamlit()

    app.render_job(ui, source)

    rendered = "".join(ui.content)

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
