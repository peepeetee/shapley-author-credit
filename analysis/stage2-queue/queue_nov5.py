"""Overnight queue, Nov 5 2026 (started about 04:55 UTC, everything must end by 12:50 UTC).

1. run8c: an independently trained base model (base seed 1) and its own fine-tuning batches (seed offset 100),
   8 authors, 6 runs, then heldout.py (similarity, influence functions, LoGra) and hypotheses.py --held.
2. run12x (a copy of run12): one more 12-author training run at a time (seeds 6, 7, ...), started only when its
   estimated finish is before SEEDS_END. A run still going at SEEDS_END + 15 min is stopped and utility.pt restored.

    python -u queue_nov5.py >> queue_nov5.log 2>&1
State (what finished, how long it took) is appended to queue_nov5.state.jsonl.
"""
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

UTC = dt.timezone.utc
END = dt.datetime(2026, 11, 5, 12, 50, tzinfo=UTC)
SEEDS_END = END - dt.timedelta(minutes=40)  # leaves time for hypotheses.py on 12+ runs, figures and copying
HERE = Path(__file__).parent
PY = sys.executable
STATE = HERE / "queue_nov5.state.jsonl"


def now():
    return dt.datetime.now(UTC)


def log(msg):
    print(f"[{now():%H:%M:%SZ}] {msg}", flush=True)


def record(**kw):
    with STATE.open("a") as f:
        f.write(json.dumps({"time": now().isoformat(), **kw}) + "\n")


def game_running():
    out = subprocess.run(["tasklist"], capture_output=True, text=True).stdout
    return "WorldOfWarships" in out


def run(args, log_name, kill_at=None):
    start = time.time()
    with open(HERE / log_name, "a") as f:
        p = subprocess.Popen([PY, "-u", *args], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if kill_at is not None and now() > kill_at:
                p.kill()
                p.wait()
                return None, time.time() - start
            time.sleep(15)
    return p.returncode, time.time() - start


def seeds_in(run_dir):
    f = HERE / run_dir / "utility.pt"
    return len(torch.load(f)["held_out"]) if f.exists() else 0


def main():
    log("queue start")
    # 1. Independent replication of the 8-author stage
    if seeds_in("run8c") < 6:
        code, secs = run(["coalitions.py", "data.pt", "run8c", "--authors", "8", "--base-steps", "10000",
                          "--temperature", "0.7", "--base-seed", "1", "--seed-offset", "100", "--at-once", "16"],
                         "run8c.log", kill_at=END - dt.timedelta(minutes=30))
        record(step="run8c coalitions", code=code, seconds=round(secs), game=game_running())
        log(f"run8c coalitions: code {code}, {secs / 60:.1f} min")
    if seeds_in("run8c") == 6 and not (HERE / "run8c" / "methods_held.pt").exists():
        code, secs = run(["heldout.py", "data.pt", "run8c"], "run8c.log")
        record(step="run8c heldout", code=code, seconds=round(secs))
        log(f"run8c heldout: code {code}, {secs / 60:.1f} min")
    if (HERE / "run8c" / "methods_held.pt").exists() and not (HERE / "run8c" / "results_held.json").exists():
        code, secs = run(["hypotheses.py", "data.pt", "run8c", "--held"], "run8c.log")
        record(step="run8c hypotheses", code=code, seconds=round(secs))
        log(f"run8c hypotheses: code {code}, {secs / 60:.1f} min")

    # 2. More 12-author training runs, one at a time
    last = None
    while True:
        have = seeds_in("run12x")
        game = game_running()
        # 53 min per run with the GPU to itself (run12.log); sharing it with the game roughly halves throughput
        estimate = 55 * 60 if not game else max(last or 0, 102 * 60)
        finish = now() + dt.timedelta(seconds=estimate)
        if finish > SEEDS_END:
            log(f"stop: {have} runs in run12x; the next would end about {finish:%H:%MZ}, after {SEEDS_END:%H:%MZ}"
                f" (game running: {game})")
            record(step="seeds stopped", runs=have, game=game, estimate_min=round(estimate / 60))
            break
        backup = HERE / "run12x" / "utility.backup.pt"
        shutil.copy(HERE / "run12x" / "utility.pt", backup)
        log(f"run12x: starting run {have} (estimate {estimate / 60:.0f} min, game running: {game})")
        code, secs = run(["coalitions.py", "data.pt", "run12x", "--base-steps", "10000", "--temperature", "0.7",
                          "--at-once", "16", "--seeds", str(have + 1)], "run12x.log",
                         kill_at=SEEDS_END + dt.timedelta(minutes=15))
        if code is None or code != 0 or seeds_in("run12x") != have + 1:
            shutil.copy(backup, HERE / "run12x" / "utility.pt")
            log(f"run12x run {have}: {'stopped at the deadline' if code is None else f'failed, code {code}'};"
                " utility.pt restored")
            record(step=f"run12x seed {have}", code=code, seconds=round(secs), restored=True)
            break
        last = secs
        record(step=f"run12x seed {have}", code=code, seconds=round(secs), game=game, game_after=game_running())
        log(f"run12x run {have}: {secs / 60:.1f} min")
    log("queue done")


if __name__ == "__main__":
    main()
