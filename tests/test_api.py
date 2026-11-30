"""Tests for the read-only API. We fill a database by hand, then call the app in-process."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sweepr import store
from sweepr.api import create_app
from sweepr.classify import Classification
from sweepr.supervisor import AttemptResult


def attempt(number, failure=None):
    return AttemptResult(
        attempt=number,
        classification=Classification(failure, failure or "exited 0"),
        exit_code=1 if failure else 0,
        killed_by=None,
        last_step=10,
        last_checkpoint=None,
        duration_s=1.5,
        log_path=Path(f"runs/x/attempt-{number}.log"),
    )


@pytest.fixture
def db_path(tmp_path):
    """A sweep with one healed run, one failed run, and one run still being retried."""
    path = tmp_path / "sweepr.db"
    db = store.connect(path)
    sweep_id = store.start_sweep(db, "demo", tmp_path, total_runs=4)

    healed = store.start_run(db, sweep_id, "run-001", {"batch_size": 64})
    store.save_attempt(db, healed, ["python", "train.py", "--bs", "64"], attempt(1, "OOM"))
    store.save_attempt(db, healed, ["python", "train.py", "--bs", "32"], attempt(2))
    store.finish_run(db, healed, "succeeded", {"batch_size": 32}, reason="succeeded")

    failed = store.start_run(db, sweep_id, "run-002", {"batch_size": 64})
    store.save_attempt(db, failed, ["python", "train.py"], attempt(1, "NAN"))
    store.finish_run(db, failed, "failed", {"batch_size": 64}, "NAN", "NAN: retrying won't help")

    retrying = store.start_run(db, sweep_id, "run-003", {"batch_size": 64})
    store.save_attempt(db, retrying, ["python", "train.py"], attempt(1, "HUNG"))
    db.close()
    return path


@pytest.fixture
def client(db_path):
    return TestClient(create_app(db_path))


def test_list_sweeps_has_the_counts(client):
    response = client.get("/api/sweeps")
    assert response.status_code == 200
    [sweep] = response.json()
    assert sweep["name"] == "demo"
    assert sweep["total_runs"] == 4
    assert sweep["runs_started"] == 3
    assert sweep["succeeded"] == 1
    assert sweep["failed"] == 1
    assert sweep["finished_at"] is None


def test_sweep_detail_nests_attempts_inside_runs(client):
    sweep = client.get("/api/sweeps/1").json()
    healed, failed, retrying = sweep["runs"]

    assert healed["status"] == "succeeded"
    assert healed["params"] == {"batch_size": 32}  # params are JSON, not a string
    assert [a["failure"] for a in healed["attempts"]] == ["OOM", None]
    assert healed["attempts"][1]["command"] == ["python", "train.py", "--bs", "32"]

    assert failed["status"] == "failed"
    assert failed["failure"] == "NAN"

    # Still "running" in the database, but an attempt already failed.
    assert retrying["status"] == "retrying"


def test_unknown_sweep_is_a_404(client):
    response = client.get("/api/sweeps/99")
    assert response.status_code == 404


def test_no_database_yet_means_no_sweeps(tmp_path):
    client = TestClient(create_app(tmp_path / "runs" / "sweepr.db"))
    assert client.get("/api/sweeps").json() == []


def test_the_api_has_no_write_routes(client):
    assert client.post("/api/sweeps").status_code == 405  # 405: method not allowed
    assert client.delete("/api/sweeps/1").status_code == 405


def test_serves_the_page_next_to_the_api(db_path, tmp_path):
    page = tmp_path / "dist"
    page.mkdir()
    (page / "index.html").write_text("<h1>Sweepr</h1>")
    client = TestClient(create_app(db_path, page))
    assert "Sweepr" in client.get("/").text
    assert client.get("/api/sweeps").status_code == 200  # still reaches the API
