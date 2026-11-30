// The whole dashboard: a list of sweeps on the left, the selected sweep's runs on the right.

import { useState } from "react";

import { Attempt, Run, SweepDetail, SweepSummary, usePoll } from "./api";

export default function App() {
  const sweeps = usePoll<SweepSummary[]>("/api/sweeps");
  const [chosenId, setChosenId] = useState<number | null>(null);

  // Until someone clicks a sweep, show the newest one (the API lists newest first).
  let selectedId = chosenId;
  if (selectedId === null && sweeps.data && sweeps.data.length > 0) {
    selectedId = sweeps.data[0].id;
  }
  const detail = usePoll<SweepDetail>(selectedId === null ? null : `/api/sweeps/${selectedId}`);

  const error = sweeps.error ?? detail.error;
  return (
    <div className="page">
      <header>
        <h1>Sweepr</h1>
        <span className="muted">updates every 2 seconds</span>
      </header>
      {error && <p className="error">Can't reach the API ({error}). Is `supervise dashboard` running?</p>}
      <div className="layout">
        <nav>
          {sweeps.data && sweeps.data.length === 0 && (
            <p className="muted">No sweeps yet. Start one with `supervise sweep`.</p>
          )}
          {sweeps.data?.map((sweep) => (
            <button
              key={sweep.id}
              className={sweep.id === selectedId ? "sweep selected" : "sweep"}
              onClick={() => setChosenId(sweep.id)}
            >
              <strong>
                #{sweep.id} {sweep.name}
              </strong>
              <span className="muted">{sweep.started_at}</span>
              <span>
                {sweep.succeeded} ok · {sweep.failed} failed · {sweep.runs_started}/{sweep.total_runs}
                {sweep.finished_at === null && " · not finished"}
              </span>
            </button>
          ))}
        </nav>
        <main>{detail.data && <SweepView sweep={detail.data} />}</main>
      </div>
    </div>
  );
}

function SweepView({ sweep }: { sweep: SweepDetail }) {
  const runs = sweep.runs;
  const succeeded = runs.filter((run) => run.status === "succeeded");
  const healed = succeeded.filter((run) => run.attempts.length > 1);
  const retrying = runs.filter((run) => run.status === "retrying");
  const failed = runs.filter((run) => run.status === "failed");
  const waiting = sweep.total_runs - runs.length;

  return (
    <>
      <h2>
        #{sweep.id} {sweep.name}
      </h2>
      <p className="muted">
        started {sweep.started_at}
        {sweep.finished_at ? `, finished ${sweep.finished_at}` : ", not finished"} · {sweep.folder}
      </p>
      <div className="stats">
        <Stat label="succeeded" value={succeeded.length} kind="ok" />
        <Stat label="healed by a retry" value={healed.length} kind="ok" />
        <Stat label="retrying" value={retrying.length} kind="warn" />
        <Stat label={failedLabel(failed)} value={failed.length} kind="bad" />
        {waiting > 0 && <Stat label="waiting" value={waiting} kind="plain" />}
      </div>
      <table>
        <thead>
          <tr>
            <th>Run</th>
            <th>Status</th>
            <th>Attempts</th>
            <th>Params</th>
            <th>Why it ended</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <RunRow key={run.name} run={run} />
          ))}
        </tbody>
      </table>
    </>
  );
}

function Stat({ label, value, kind }: { label: string; value: number; kind: string }) {
  return (
    <div className={`stat ${kind}`}>
      <span className="value">{value}</span>
      <span>{label}</span>
    </div>
  );
}

/** "failed (NAN 2, CODE_BUG 1)": the failure labels say whether a person is needed. */
function failedLabel(failed: Run[]): string {
  const counts: Record<string, number> = {};
  for (const run of failed) {
    const label = run.failure ?? "UNKNOWN";
    counts[label] = (counts[label] ?? 0) + 1;
  }
  const parts = Object.entries(counts).map(([label, count]) => `${label} ${count}`);
  return parts.length > 0 ? `failed (${parts.join(", ")})` : "failed";
}

function RunRow({ run }: { run: Run }) {
  const [open, setOpen] = useState(false);
  const inProgress = run.status === "running" || run.status === "retrying";
  const params = Object.entries(run.params)
    .map(([name, value]) => `${name}=${value}`)
    .join(" ");

  return (
    <>
      <tr className="run" onClick={() => setOpen(!open)} title="Click for each attempt">
        <td className="nowrap">{run.name}</td>
        <td className="nowrap">
          <span className={`badge ${run.status}`}>
            {run.status}
            {run.failure && ` ${run.failure}`}
          </span>
        </td>
        <td className="nowrap">
          {run.attempts.map((attempt) => (
            <AttemptChip key={attempt.number} attempt={attempt} />
          ))}
          {inProgress && <span className="chip pending">…</span>}
        </td>
        <td className="mono">{params}</td>
        <td>{run.reason}</td>
      </tr>
      {open &&
        run.attempts.map((attempt) => (
          <tr key={attempt.number} className="attempt">
            <td className="nowrap">attempt {attempt.number}</td>
            <td>{attempt.failure ?? "succeeded"}</td>
            <td>
              {attempt.duration_s.toFixed(1)} s
              {attempt.last_step !== null && `, step ${attempt.last_step}`}
            </td>
            <td colSpan={2}>
              {attempt.reason}
              <div className="mono command">$ {attempt.command.join(" ")}</div>
            </td>
          </tr>
        ))}
    </>
  );
}

function AttemptChip({ attempt }: { attempt: Attempt }) {
  const ok = attempt.failure === null;
  return (
    <span className={ok ? "chip ok" : "chip bad"} title={attempt.reason ?? ""}>
      {ok ? "✓" : attempt.failure}
    </span>
  );
}
