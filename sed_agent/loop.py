#!/usr/bin/env python3
"""Decision-loop spine for the SED auto-research agent.

It does the MECHANICAL parts (state detection, ledger I/O, the mandatory smoke
gate, detached launch, per-run reports). It does NOT decide what to change —
that's the LLM/human's job (read STRATEGY.md). Each wake:

    python loop.py status        # what's happening? (read-only, safe anytime)
    python loop.py ingest        # run finished -> analyze + verdict -> ledger + reports/<id>.md
    # ...decider reads the report, fills section 五, writes a `planned` entry,
    #    commits the single change on a branch...
    python loop.py launch        # smoke-gate the change, then detached-launch training
    python loop.py report [id]   # regenerate a report (default: last finished entry)
    python loop.py reclaim <id>  # eval-crashed run whose ckpt survives: re-run test only

Safety enforced here so instruction-drift can't skip it: never two runs at once,
never launch a dirty tree, never launch without passing `--fast_dev_run`, never
launch a plan missing its hypothesis/prediction.

    python loop.py --selftest    # pure-logic check, no GPU/process
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent                       # runLogs/, exp/, confs/, train_pretrained.py live here
LEDGER = HERE / "ledger.jsonl"
REPORTS = HERE / "reports"

# result-half fields that ingest merges from analyze() into the ledger entry
MERGE_KEYS = ("status", "crash_reason", "log", "exp_dir", "objective", "metrics", "per_class",
              "weakest_classes", "val_curve_stats", "verdict", "delta", "recoverable")


# ---------- pure helpers (covered by --selftest) ----------
def read_ledger(path=LEDGER):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def write_ledger(entries, path=LEDGER):
    Path(path).write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n")


def current_best(entries, exclude=None):
    done = [e for e in entries if e.get("objective") is not None and e.get("id") != exclude]
    if not done:
        return None
    b = max(done, key=lambda e: e["objective"])
    return b["id"], b["objective"]


def running_entry(entries):
    return next((e for e in entries if e.get("status") == "running"), None)


def latest_planned(entries):
    p = [e for e in entries if e.get("status") == "planned"]
    return max(p, key=lambda e: e["id"]) if p else None


def parent_objective(entries, entry):
    for e in entries:
        if e["id"] == entry.get("parent") and e.get("objective") is not None:
            return e["objective"]
    b = current_best(entries, exclude=entry.get("id"))  # never compare an entry to itself
    return b[1] if b else None


def validate_plan(entry):
    for f in ("hypothesis", "prediction", "one_variable"):
        if not entry.get(f) or entry[f] in ("unknown", None):
            return f"plan {entry['id']} is missing a real '{f}' (STRATEGY: write it BEFORE the run)"
    return None


def merge_result(entry, r):
    """analyze() result -> ledger entry; never clobber a known exp_dir with None."""
    for k in MERGE_KEYS:
        if k == "exp_dir" and r.get(k) is None:
            continue
        entry[k] = r.get(k)
    return entry


# ---------- side effects ----------
def gpu_busy():
    return subprocess.run(["pgrep", "-f", "train_pretrained.py"],
                          capture_output=True).returncode == 0


def git(*args):
    return subprocess.run(["git", *args], cwd=RECIPE, capture_output=True, text=True)


def find_ckpt(exp_dir):
    """Newest .ckpt — layouts differ across runs (version_N/*.ckpt or checkpoints/)."""
    if not exp_dir:
        return None
    d = RECIPE / exp_dir
    cands = list(d.glob("*.ckpt")) + list(d.glob("checkpoints/*.ckpt"))
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def smoke_gate():
    print("smoke gate: python train_pretrained.py --fast_dev_run ...")
    try:
        s = subprocess.run(["python", "train_pretrained.py", "--fast_dev_run"],
                           cwd=RECIPE, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        sys.exit("refuse: smoke run timed out (30 min) — investigate before burning GPU-days.")
    if s.returncode != 0:
        sys.exit(f"refuse: smoke run FAILED — do not burn GPU-days on it.\n{s.stderr[-1500:]}")


def detach(cmd, log_rel):
    """Detached launch that outlives this process / the Claude session."""
    (RECIPE / "runLogs").mkdir(exist_ok=True)
    f = open(RECIPE / log_rel, "w")
    subprocess.Popen(cmd, cwd=RECIPE, stdout=f, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)


def write_report(entry, entries):
    from analyze_run import render_report
    REPORTS.mkdir(exist_ok=True)
    p = REPORTS / f"{entry['id']}.md"
    p.write_text(render_report(entry, entries))
    return p


# ---------- commands ----------
def cmd_status(_):
    entries = read_ledger()
    best = current_best(entries)
    print(f"best: {best[0]} obj={best[1]:.4f}" if best else "best: (none yet)")
    for e in entries:  # reclaim opportunities, only when a ckpt actually survives
        if e.get("recoverable") and e.get("objective") is None and e.get("status") != "running":
            ck = find_ckpt(e.get("exp_dir"))
            if ck:
                print(f"RECLAIMABLE {e['id']} (died at eval: {e.get('crash_reason')}, ckpt: {ck.name})"
                      f" -> fix the eval bug, commit, then: python loop.py reclaim {e['id']}")
    run = running_entry(entries)
    if run:
        if gpu_busy():
            print(f"RUNNING {run['id']} (GPU busy) -> reschedule wake, do nothing.")
        else:
            print(f"FINISHED {run['id']} (GPU idle) -> python loop.py ingest")
    else:
        print("IDLE -> write a `planned` entry (hypothesis+prediction), commit the change "
              "on a branch, then: python loop.py launch")


def cmd_ingest(_):
    from analyze_run import analyze
    entries = read_ledger()
    run = running_entry(entries)
    if not run:
        print("nothing running to ingest.")
        return
    if gpu_busy():
        print(f"{run['id']} still running (GPU busy) — not finished.")
        return
    log = RECIPE / run["log"]
    if not log.exists():
        print(f"log {log} missing — can't ingest.")
        return
    r = analyze(log, run.get("exp_dir"), parent_objective(entries, run), 0.01)
    merge_result(run, r)
    run["outcome"] = None  # decider fills after judging (report section 五)
    write_ledger(entries)
    p = write_report(run, entries)
    print(f"ingested {run['id']}: status={run['status']} obj={run['objective']} "
          f"verdict={run['verdict']} delta={run['delta']}")
    print(f"report -> {p.relative_to(RECIPE)}")
    print("NOW: read the report, apply STRATEGY 五關卡, fill 第五節 + ledger `outcome`, then plan next.")


def cmd_launch(_):
    entries = read_ledger()
    if running_entry(entries) or gpu_busy():
        sys.exit("refuse: a run is already active (one GPU, one run).")
    plan = latest_planned(entries)
    if not plan:
        sys.exit("refuse: no `planned` entry. Write one (hypothesis+prediction) first.")
    if err := validate_plan(plan):
        sys.exit(f"refuse: {err}")
    if git("status", "--porcelain").stdout.strip():
        sys.exit("refuse: working tree dirty — commit the change on its branch first (reproducibility).")

    smoke_gate()
    log = f"runLogs/{datetime.now():%Y%m%d_%H%M%S}.log"
    detach(["python", "train_pretrained.py"], log)
    plan["status"] = "running"
    plan["log"] = log
    plan["branch"] = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    write_ledger(entries)
    print(f"launched {plan['id']} on branch {plan['branch']} -> {log} (detached, 2-3 days).")


def cmd_report(a):
    entries = read_ledger()
    e = (next((x for x in entries if x["id"] == a.arg), None) if a.arg
         else next((x for x in reversed(entries) if x.get("status") not in ("planned", "running")), None))
    if not e:
        sys.exit(f"no entry to report{' for id ' + a.arg if a.arg else ''}.")
    print(f"report -> {write_report(e, entries).relative_to(RECIPE)}")


def cmd_reclaim(a):
    if not a.arg:
        sys.exit("usage: python loop.py reclaim <exp-id> [--ckpt path]")
    entries = read_ledger()
    e = next((x for x in entries if x["id"] == a.arg), None)
    if not e:
        sys.exit(f"no such entry: {a.arg}")
    if e.get("objective") is not None:
        sys.exit(f"{a.arg} already has a score — nothing to reclaim.")
    if running_entry(entries) or gpu_busy():
        sys.exit("refuse: a run is already active (one GPU, one run).")
    if git("status", "--porcelain").stdout.strip():
        sys.exit("refuse: working tree dirty — commit the eval fix first.")
    ckpt = Path(a.ckpt) if a.ckpt else find_ckpt(e.get("exp_dir"))
    if not ckpt or not ckpt.exists():
        sys.exit(f"refuse: no checkpoint found under {e.get('exp_dir')} — score is unrecoverable (死帳).")
    if not e.get("recoverable"):
        print(f"WARN: {a.arg} died mid-training ({e.get('crash_reason')}) — "
              "reclaimed score is a lower bound, not a fair comparison.")
    print(f"NOTE: this run died of `{e.get('crash_reason')}`. If that eval bug isn't fixed, "
          "it will crash again — smoke gate exercises the eval path but is not a guarantee.")
    smoke_gate()
    log = f"runLogs/{datetime.now():%Y%m%d_%H%M%S}_reclaim_{e['id']}.log"
    detach(["python", "train_pretrained.py", "--test_from_checkpoint", str(ckpt)], log)
    e["reclaimed_from"] = e.get("crash_reason")
    e["ckpt"] = str(ckpt)
    e["status"] = "running"
    e["log"] = log
    write_ledger(entries)
    print(f"reclaim launched for {e['id']} from {ckpt.name} -> {log} (test only; ingest when done).")


def _selftest():
    L = [
        {"id": "exp-007", "status": "completed", "objective": 1.177, "parent": "exp-006"},
        {"id": "exp-008", "status": "planned", "parent": "exp-007",
         "hypothesis": "brakes weak", "prediction": ">=1.19", "one_variable": "brakes aug"},
    ]
    assert current_best(L) == ("exp-007", 1.177)
    assert current_best(L, exclude="exp-007") is None
    assert running_entry(L) is None
    assert latest_planned(L)["id"] == "exp-008"
    assert parent_objective(L, L[1]) == 1.177
    # an entry never compares to itself: sole completed entry has no parent objective
    assert parent_objective(L, L[0]) is None
    assert validate_plan(L[1]) is None
    assert "hypothesis" in validate_plan(dict(L[1], hypothesis="unknown"))
    L2 = L + [{"id": "exp-009", "status": "running", "parent": "exp-007", "log": "x.log"}]
    assert running_entry(L2)["id"] == "exp-009"
    # merge: exp_dir=None must not clobber a known dir
    e = {"id": "exp-006", "exp_dir": "exp/2024_baseline/version_5"}
    merge_result(e, {k: None for k in MERGE_KEYS})
    assert e["exp_dir"] == "exp/2024_baseline/version_5" and e["objective"] is None
    # ledger round-trips through disk unchanged
    import tempfile
    p = Path(tempfile.mktemp(suffix=".jsonl"))
    write_ledger(L, p)
    assert read_ledger(p) == L
    p.unlink()
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", nargs="?", choices=["status", "ingest", "launch", "report", "reclaim"])
    ap.add_argument("arg", nargs="?", help="exp-id (for report/reclaim)")
    ap.add_argument("--ckpt", help="explicit checkpoint path (reclaim)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.cmd:
        ap.error("give a command: status | ingest | launch | report | reclaim  (or --selftest)")
    {"status": cmd_status, "ingest": cmd_ingest, "launch": cmd_launch,
     "report": cmd_report, "reclaim": cmd_reclaim}[a.cmd](a)


if __name__ == "__main__":
    main()
