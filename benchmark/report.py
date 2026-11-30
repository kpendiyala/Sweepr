"""Turn one sweep in runs/sweepr.db into the recovery numbers for the README.

    python benchmark/report.py            # the newest sweep
    python benchmark/report.py 3          # sweep 3
    python benchmark/report.py --runs-dir other/runs

"Without Sweepr" is worked out from the same sweep: a run counts as a success there only if
its first attempt succeeded, because without a supervisor nobody retries it.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path

from sweepr import store
from sweepr.classify import CODE_BUG, NAN

NEVER_RETRY = {NAN, CODE_BUG}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_id", nargs="?", type=int, help="default: the newest sweep")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    with closing(store.connect(Path(args.runs_dir) / "sweepr.db")) as db:
        sweep_id = args.sweep_id
        if sweep_id is None:
            newest = store.list_sweeps(db, limit=1)
            if not newest:
                print("no sweeps yet: run supervise sweep benchmark/benchmark.yaml")
                return 1
            sweep_id = newest[0]["id"]
        sweep = store.get_sweep(db, sweep_id)
        runs = store.list_runs(db, sweep_id)
        attempts = store.list_attempts(db, sweep_id)

    first_attempt = {}  # run name -> the failure label of its first attempt (None = success)
    total_seconds = 0.0
    for row in attempts:
        if row["number"] == 1:
            first_attempt[row["run"]] = row["failure"]
        total_seconds += row["duration_s"]

    succeeded = [run for run in runs if run["status"] == "succeeded"]
    first_try = [run for run in runs if first_attempt.get(run["name"], "?") is None]
    hit_failure = [run for run in runs if first_attempt.get(run["name"]) is not None]
    # Recoverable: the first failure was one a retry can fix (OOM, NODE_FAILURE, HUNG, UNKNOWN).
    recoverable = [run for run in hit_failure if first_attempt[run["name"]] not in NEVER_RETRY]
    recovered = [run for run in recoverable if run["status"] == "succeeded"]
    hopeless = [run for run in hit_failure if first_attempt[run["name"]] in NEVER_RETRY]
    wasted = sum(run["attempts"] - 1 for run in hopeless)  # retries spent on NAN or CODE_BUG

    print(f"Sweep {sweep_id} ({sweep['name']}): {len(runs)} runs, {len(attempts)} attempts")
    print()
    print("| | Without Sweepr | With Sweepr |")
    print("| --- | --- | --- |")
    print(f"| Runs that succeeded | {len(first_try)}/{len(runs)} | {len(succeeded)}/{len(runs)} |")
    print(f"| Runs that hit a failure | {len(hit_failure)} | {len(hit_failure)} |")
    print(
        f"| Recoverable failures that recovered | 0/{len(recoverable)} | "
        f"{len(recovered)}/{len(recoverable)} ({percent(recovered, recoverable)}) |"
    )
    print(f"| Retries spent on NaN or code bugs | - | {wasted} |")
    # Without a supervisor, every failed run waits for a person. With it, only the runs that
    # gave up do (and the webhook says which ones).
    needs_person = [run for run in runs if run["status"] == "failed"]
    print(f"| Runs left for a person | {len(hit_failure)} | {len(needs_person)} |")
    print()
    print(f"Total training time across attempts: {total_seconds:.0f} s")
    gave_up = [run for run in recoverable if run["status"] != "succeeded"]
    for run in gave_up:
        params = json.loads(run["params"])
        print(f"  gave up: {run['name']} {run['reason']} ({params})")
    return 0


def percent(part: list, whole: list) -> str:
    if not whole:
        return "n/a"
    return f"{100 * len(part) / len(whole):.0f}%"


if __name__ == "__main__":
    raise SystemExit(main())
