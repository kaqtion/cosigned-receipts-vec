"""Wait until a phase of a running tuned_run chain finishes, stop the chain, and start a new one.

Used 28 Nov 2026 to run the filtered-Beta A3 cells (a3f) before the ablations. tuned_run is resumable, so
ablation jobs that the old chain had started but not finished are simply run again by the new one.

    python tools/switch_chain.py <manager pid> <phase to wait for> <new phases...>
"""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "tuned_run.log"
COOL_LOG = ROOT / "results" / "tuned_run_cooldown.log"


def say(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def main() -> None:
    manager, wait_for, phases = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    say(f"waiting for '{wait_for}: finished' in {LOG.name}, then stop {manager} and run {' '.join(phases)}")
    while f"{wait_for}: finished" not in LOG.read_text(encoding="utf-8", errors="replace"):
        time.sleep(10)
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(manager)], capture_output=True)
    say(f"stopped {manager}")
    time.sleep(20)  # let the old cooldown watcher see the manager is gone
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"switched: old chain stopped after {wait_for}; new chain {' '.join(phases)}\n")
        log.flush()
        new = subprocess.Popen([sys.executable, "-u", "-m", "experiments.tuned_run", *phases], cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT,
                               env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    say(f"new manager {new.pid}")
    with open(COOL_LOG, "a", encoding="utf-8") as cl:
        cool = subprocess.Popen([sys.executable, "-u", str(ROOT / "tools" / "cooldown.py"), str(new.pid)],
                                cwd=ROOT, stdout=cl, stderr=subprocess.STDOUT)
    say(f"cooldown watcher {cool.pid}")
    new.wait()
    say(f"new chain exited with {new.returncode}")


if __name__ == "__main__":
    main()
