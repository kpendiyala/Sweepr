"""Read-only web API over the run history, and the dashboard page that uses it.

    GET /api/sweeps        recent sweeps, each with its run counts
    GET /api/sweeps/{id}   one sweep with its runs, and each run's attempts

The API only reads `runs/sweepr.db`. The supervisor stays the only program that writes to it,
so the dashboard can never change or break a sweep. SQLite's WAL mode (see store.connect)
lets this server read while a sweep is writing.

FastAPI and uvicorn are an optional install (`pip install -e ".[dashboard]"`), so the
supervisor itself still needs nothing but PyYAML.
"""

import json
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from sweepr import store


def create_app(db_path: str | Path, static_dir: str | Path | None = None) -> FastAPI:
    """Build the app. `static_dir` is the built dashboard page (dashboard/dist), if any."""
    app = FastAPI(title="Sweepr", description="Read-only view of Sweepr's run history")

    # Every request opens its own connection and closes it at the end. Opening a SQLite file
    # takes well under a millisecond, and a sqlite3 connection shouldn't be shared between
    # the threads FastAPI runs these functions on.

    @app.get("/api/sweeps")
    def sweeps() -> list[dict]:
        with closing(store.connect(db_path)) as db:
            return [dict(row) for row in store.list_sweeps(db)]

    @app.get("/api/sweeps/{sweep_id}")
    def sweep_detail(sweep_id: int) -> dict:
        with closing(store.connect(db_path)) as db:
            sweep = store.get_sweep(db, sweep_id)
            if sweep is None:
                raise HTTPException(status_code=404, detail=f"no sweep with id {sweep_id}")
            runs = store.list_runs(db, sweep_id)
            attempts = store.list_attempts(db, sweep_id)
        return {**dict(sweep), "runs": combine(runs, attempts)}

    # Mounted last, so the /api routes above are matched first. html=True serves
    # index.html for "/".
    if static_dir is not None and Path(static_dir).is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="dashboard")
    return app


def combine(runs: list, attempts: list) -> list[dict]:
    """Put each run's attempts inside it, the shape the page wants to draw."""
    attempts_by_run = {}  # run name -> list of attempt dicts
    for row in attempts:
        attempt = {
            "number": row["number"],
            "failure": row["failure"],
            "reason": row["reason"],
            "exit_code": row["exit_code"],
            "last_step": row["last_step"],
            "duration_s": row["duration_s"],
            "command": json.loads(row["command"]),
        }
        attempts_by_run.setdefault(row["run"], []).append(attempt)

    result = []
    for row in runs:
        run_attempts = attempts_by_run.get(row["name"], [])
        result.append(
            {
                "name": row["name"],
                "status": display_status(row["status"], run_attempts),
                "failure": row["failure"],
                "reason": row["reason"],
                "params": json.loads(row["params"]),
                "attempts": run_attempts,
            }
        )
    return result


def display_status(status: str, attempts: list[dict]) -> str:
    """The database says "running" for a run still in progress. If one of its attempts has
    already failed, the supervisor is retrying it, which is worth showing on its own."""
    if status == "running" and any(attempt["failure"] for attempt in attempts):
        return "retrying"
    return status
