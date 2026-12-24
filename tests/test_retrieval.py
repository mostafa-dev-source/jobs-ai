import numpy as np
import app


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0]])


class FakeIndex:
    ntotal = 3

    def search(self, vector, k):
        scores = np.array([[0.95, 0.90, 0.85]])
        indices = np.array([[0, 1, 2]])

        return scores, indices


class FakeReranker:
    def predict(self, pairs):
        return [
            0.95 if "Software Developer" in text else 0.01
            for _, text in pairs
        ]


def get_resources():
    jobs = {
        "1": {
            "job_id": "1",
            "title": "Software Developer",
            "city": "الرياض"
        },
        "2": {
            "job_id": "2",
            "title": "مهندس معماري",
            "city": "جدة"
        }
    }

    chunks = [
        {
            "metadata": jobs["1"],
            "text": "Software development"
        },
        {
            "metadata": jobs["1"],
            "text": "Programming skills"
        },
        {
            "metadata": jobs["2"],
            "text": "Architectural design"
        }
    ]

    return (
        FakeIndex(),
        chunks,
        jobs,
        FakeModel(),
        FakeReranker()
    )


def test_relevant_retrieval():
    results = app.retrieve(
        "Software Developer",
        get_resources(),
        filters={},
        role_text="software developer"
    )

    assert len(results) == 1
    assert results[0]["job"]["job_id"] == "1"


def test_duplicate_prevention():
    results = app.retrieve(
        "Software Developer",
        get_resources(),
        filters={},
        role_text="software developer"
    )

    job_ids = [r["job"]["job_id"] for r in results]

    assert len(job_ids) == len(set(job_ids))


def test_location_filter():
    results = app.retrieve(
        "Software Developer",
        get_resources(),
        filters={"cities": {"الرياض"}},
        role_text="software developer"
    )

    assert results
    assert all(
        r["job"]["city"] == "الرياض"
        for r in results
    )


def test_no_matching_jobs():
    results = app.retrieve(
        "Software Developer",
        get_resources(),
        filters={"cities": {"تبوك"}},
        role_text="software developer"
    )

    assert results == []