// What the read-only API returns (see src/sweepr/api.py), and a hook that polls it.

import { useEffect, useState } from "react";

// GET /api/sweeps
export type SweepSummary = {
  id: number;
  name: string;
  started_at: string;
  finished_at: string | null; // null while running, or if it was interrupted
  total_runs: number;
  runs_started: number;
  succeeded: number;
  failed: number;
};

export type Attempt = {
  number: number;
  failure: string | null; // null if this attempt succeeded
  reason: string | null;
  exit_code: number | null;
  last_step: number | null;
  duration_s: number;
  command: string[];
};

export type RunStatus = "running" | "retrying" | "succeeded" | "failed" | "interrupted";

export type Run = {
  name: string;
  status: RunStatus;
  failure: string | null;
  reason: string | null;
  params: Record<string, unknown>;
  attempts: Attempt[];
};

// GET /api/sweeps/{id}
export type SweepDetail = {
  id: number;
  name: string;
  folder: string;
  total_runs: number;
  started_at: string;
  finished_at: string | null;
  runs: Run[];
};

/**
 * Fetch `path` now and again every `everyMs`, and return the latest answer.
 *
 * Polling is the simplest way to see a sweep change: the server stays a plain
 * request/response API, and the runs only change every few seconds anyway.
 * Pass null to fetch nothing (for example, while no sweep is selected).
 */
export function usePoll<T>(path: string | null, everyMs = 2000) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setData(null); // don't show the old sweep's runs while the new one loads
    if (path === null) return;
    const url: string = path;
    let cancelled = false; // set when the path changes or the page closes

    async function load() {
      try {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
        const body = (await response.json()) as T;
        if (!cancelled) {
          setData(body);
          setError(null);
        }
      } catch (e) {
        if (!cancelled) setError(String(e));
      }
    }

    load();
    const timer = setInterval(load, everyMs);
    // React runs this when `path` changes or the component goes away: stop polling,
    // and ignore any answer that arrives late for the old path.
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [path, everyMs]);

  return { data, error };
}
