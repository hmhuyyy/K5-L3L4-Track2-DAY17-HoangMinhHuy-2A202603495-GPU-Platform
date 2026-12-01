"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue- and cold-start-aware autoscaling policy.

    Estimates arrival rate and ramp trend from queue conservation, projects
    backlog across the cold-start horizon while accounting for in-flight
    starting workers, and applies cold-start-aware scale-down stabilization.
    """
    cap = max(1e-6, float(obs.capacity))
    cold = max(0.0, float(obs.cold_s))
    cur = obs.ready + obs.starting

    # 1. Estimate instantaneous arrival rate via queue conservation:
    #    arrivals ≈ served + Δwaiting
    prev_t = mem.get("prev_t")
    if prev_t is None or obs.t <= prev_t:
        dt = float(DECIDE_EVERY)
        lam_inst = float(obs.running) + obs.waiting / dt
        lam_ewma = lam_inst
        slope_ewma = 0.0
    else:
        dt = float(obs.t - prev_t)
        prev_w = mem["prev_waiting"]
        prev_r = mem["prev_ready"]
        d_wait = (obs.waiting - prev_w) / dt
        if obs.waiting > 0:
            avg_served = max(float(obs.running), 0.5 * (prev_r + obs.ready) * cap)
            lam_inst = max(0.0, avg_served + d_wait)
        elif prev_w > 0:
            # Queue drained during the interval; current running reflects true arrivals.
            lam_inst = max(0.0, float(obs.running))
        else:
            lam_inst = max(0.0, float(obs.running))

        prev_lam = mem["lam_ewma"]
        alpha = 0.65 if lam_inst >= prev_lam else 0.35
        lam_ewma = alpha * lam_inst + (1.0 - alpha) * prev_lam

        raw_slope = (lam_ewma - prev_lam) / dt
        prev_slope = mem.get("slope_ewma", 0.0)
        slope_ewma = 0.5 * raw_slope + 0.5 * prev_slope

    # 2. Track approximate ready-at timestamps for workers we launched (avoid double-counting).
    launches: list[float] = [rt for rt in mem.get("launches", []) if rt > obs.t]
    while len(launches) < obs.starting:
        launches.append(obs.t + 0.5 * cold)
    if len(launches) > obs.starting:
        launches = launches[: obs.starting]

    # 3. Project demand and headroom across the cold-start horizon.
    #    Longer cold starts require lower target utilisation (more proactive headroom)
    #    and stronger ramp lookahead so new workers arrive before queues explode.
    lookahead = min(cold, 25.0)
    lam_proj = max(lam_ewma, lam_inst * 0.9) + max(0.0, slope_ewma) * lookahead
    rho = max(0.62, min(0.85, 0.85 - 0.005 * cold))

    # Steady-state workers needed to sustain projected arrival rate with headroom
    steady_need = math.ceil(lam_proj / (cap * rho)) if lam_proj > 0 else MIN_WORKERS

    # Estimate remaining backlog at t + cold if we keep only current (ready + starting) workers
    sim_horizon = max(float(DECIDE_EVERY), min(cold, 40.0))
    steps = max(1, int(round(sim_horizon)))
    proj_wait = float(obs.waiting)
    for s in range(1, steps + 1):
        ts = obs.t + s
        r_at = obs.ready + sum(1 for rt in launches if rt <= ts)
        proj_wait = max(0.0, proj_wait + lam_proj - r_at * cap)

    # Extra workers to drain backlog that existing+starting workers won't clear in time
    drain_horizon = max(float(DECIDE_EVERY), 8.0)
    if obs.waiting > 0:
        backlog_rate = max(obs.waiting / drain_horizon, proj_wait / drain_horizon)
        raw_need = math.ceil((lam_proj + backlog_rate) / cap)
        # If current ready+starting will already drain the backlog well before a new
        # worker can even wake up, avoid launching workers that arrive to an empty queue.
        if proj_wait <= 0.0 and cur >= steady_need:
            raw_need = min(raw_need, cur)
    else:
        raw_need = steady_need

    raw_need = max(MIN_WORKERS, min(MAX_WORKERS, max(steady_need, raw_need)))

    # 4. Scale-down stabilization: never scale down with active queue, and hold peak
    #    recommendation over a cooldown window proportional to cold start.
    down_window = max(10.0, min(30.0, 0.6 * cold + 10.0))
    hist: list[tuple[float, int]] = mem.setdefault("recs", [])
    hist.append((obs.t, raw_need))
    hist = [(t, d) for t, d in hist if obs.t - t <= down_window]
    mem["recs"] = hist

    desired = raw_need
    if desired < cur:
        if obs.waiting > 0:
            desired = cur
        else:
            desired = max(d for _, d in hist)

    desired = max(MIN_WORKERS, min(MAX_WORKERS, int(desired)))

    # Update memory for next interval
    if desired > cur:
        launches.extend([obs.t + cold] * (desired - cur))
    elif desired < cur:
        drop = cur - desired
        k = min(drop, len(launches))
        if k > 0:
            launches = launches[: len(launches) - k]

    mem["prev_t"] = obs.t
    mem["prev_waiting"] = obs.waiting
    mem["prev_ready"] = obs.ready
    mem["lam_ewma"] = lam_ewma
    mem["slope_ewma"] = slope_ewma
    mem["launches"] = launches
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
