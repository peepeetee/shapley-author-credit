"""Run the rerun's steps on the Windows laptop, one after another, and stop at a deadline (Dec 9, 2026).

    python rerun\\run_laptop.py --deadline 11:30

The work folder is the folder above this file's folder. It holds code\\ (model.py, coalitions.py, credit.py),
rerun\\ (this file, rerun.py, loo_rerun.py, summary.py), data11.pt and runs\\.
Steps, in order:
  1. 3M model, 256 context: seed 0, all coalitions (the base model is trained first, 20,000 steps)
  2. 3M: 50 fresh leave-one-out runs, then a summary
  3. a second 3M seed if it fits before the deadline; if not, the 0.8M, 64-context baseline
     (2 seeds and 50 leave-one-out runs) if that fits; then summaries
Every step saves as it goes, so running this again carries on where it stopped. At the deadline the running
step is stopped. While this runs, Windows is asked not to go to sleep; the request ends with the process.
"""
import argparse
import datetime
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BIG = {"CREDIT_LAYERS": "6", "CREDIT_HEADS": "6", "CREDIT_DIM": "192", "CREDIT_CTX": "256"}
SMALL = {"CREDIT_LAYERS": "4", "CREDIT_HEADS": "4", "CREDIT_DIM": "128", "CREDIT_CTX": "64"}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--deadline", required=True, help="local time to stop at, as HH:MM (today)")
p.add_argument("--at-once", type=int, default=8, help="3M coalitions trained together (8 GB of GPU memory)")
p.add_argument("--loo-runs", type=int, default=50)
p.add_argument("--device", default="cuda")
p.add_argument("--sets", default="32+32@0.7,128+128@0.7")
p.add_argument("--extra", default="", help="extra arguments for rerun.py (for testing this script)")
p.add_argument("--big", default="", help="replace the 3M size, as layers,heads,dim,ctx (for testing this script)")
args = p.parse_args()
if args.big:
    BIG = dict(zip(BIG, args.big.split(",")))
hour, minute = (int(v) for v in args.deadline.split(":"))
DEADLINE = datetime.datetime.now().replace(hour=hour, minute=minute, second=0, microsecond=0)
R3, R08 = "runs/3M-ctx256-11a-laptop", "runs/0.8M-ctx64-11a-laptop"
(HERE / "runs").mkdir(exist_ok=True)


def say(text):
    line = f"[{datetime.datetime.now():%m-%d %H:%M}] {text}"
    print(line, flush=True)
    with open(HERE / "runs" / "queue.log", "a") as f:
        f.write(line + "\n")


def left():
    return (DEADLINE - datetime.datetime.now()).total_seconds()


def run(name, sizes, script, *arguments, out=None, timed=True):
    """Run one step. Returns True if it finished, False if it failed three times or the deadline came.
    timed=False lets a short step (a summary) run past the deadline."""
    env = dict(os.environ, PYTHONPATH=str(HERE / "code"), PYTHONUNBUFFERED="1", **sizes)
    for attempt in (1, 2, 3):
        if timed and left() <= 0:
            say(f"deadline reached before: {name}")
            return False
        say(f"start: {name} (try {attempt})")
        target = open(HERE / out, "w") if out else None
        process = subprocess.Popen([sys.executable, "-u", str(HERE / "rerun" / script), *arguments], cwd=HERE, env=env,
                                   stdout=target, stderr=subprocess.STDOUT if out else None)
        while process.poll() is None:
            if timed and left() <= 0:
                process.terminate()
                process.wait()
                say(f"stopped at the deadline: {name} (what it saved so far is kept)")
                return False
            time.sleep(5)
        if target:
            target.close()
        if process.returncode == 0:
            say(f"done: {name}")
            return True
        say(f"exit code {process.returncode}: {name}")
        time.sleep(10)
    say(f"FAILED three times: {name}")
    return False


def seconds_each(run_folder):
    """Seconds per coalition, from the run's last progress line."""
    found = re.findall(r"coalitions, ([0-9.]+) s each", (HERE / run_folder / "log.txt").read_text())
    return float(found[-1]) if found else None


def coalitions(run_folder):
    found = re.findall(r"(\d+) coalitions, sets", (HERE / run_folder / "log.txt").read_text())
    return int(found[-1])


def summary(sizes, run_folder, file):
    if run("summary of " + run_folder, sizes, "summary.py", "data11.pt", run_folder, out=f"{run_folder}/{file}", timed=False):
        say(f"wrote {run_folder}/{file}")


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # no idle sleep while this runs
    say(f"deadline {DEADLINE:%m-%d %H:%M}; {left() / 3600:.1f} h from now")
    extra = args.extra.split()
    big = ["data11.pt", R3, "--sets", args.sets, "--at-once", str(args.at_once), "--device", args.device, *extra]
    small = ["data11.pt", R08, "--sets", "32+32@0.7", "--base-steps", "10000", "--at-once", "64",
             "--device", args.device, *extra]
    if not run("3M seed 0", BIG, "rerun.py", *big, "--seeds", "1"):
        return say("seed 0 is not finished, so there is nothing to summarise yet")
    run(f"3M, {args.loo_runs} leave-one-out runs", BIG, "loo_rerun.py", "data11.pt", R3, "--runs", str(args.loo_runs),
        "--device", args.device)
    summary(BIG, R3, "summary-seed0.txt")

    each = seconds_each(R3)
    seed_time = coalitions(R3) * each * 1.05 if each else float("inf")
    say(f"a 3M seed takes about {seed_time / 3600:.2f} h here; {left() / 3600:.2f} h left")
    if seed_time + 900 < left():
        if run("3M seed 1", BIG, "rerun.py", *big, "--seeds", "2"):
            summary(BIG, R3, "summary-2seeds.txt")
    else:
        say("a second 3M seed does not fit before the deadline")
    if left() <= 1800:
        say("less than half an hour left, so the 0.8M baseline is not started")
    elif run("0.8M baseline, 2 seeds", SMALL, "rerun.py", *small, "--seeds", "2"):
        run(f"0.8M baseline, {args.loo_runs} leave-one-out runs", SMALL, "loo_rerun.py", "data11.pt", R08,
            "--runs", str(args.loo_runs), "--device", args.device)
        summary(SMALL, R08, "summary.txt")
    say("all steps done or the deadline reached")


if __name__ == "__main__":
    main()
