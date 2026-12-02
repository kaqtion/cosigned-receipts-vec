"""Duty-cycle a running experiment so the CPU can cool: run WORK_S, freeze the workers for REST_S, repeat.

Freezing (NtSuspendProcess) changes nothing in the results - the simulation does not read the
clock - only when it finishes. Stops by itself when the experiment's manager process exits, and
always unfreezes the workers on the way out.

Usage: python cooldown.py <manager pid> [work minutes] [rest minutes]
Unfreeze by hand, if this script is ever killed mid-rest: python cooldown.py <manager pid> resume
"""
import ctypes
import subprocess
import sys
import time
from datetime import datetime

ntdll = ctypes.WinDLL("ntdll")
kernel32 = ctypes.WinDLL("kernel32")
PROCESS_SUSPEND_RESUME = 0x0800
SYNCHRONIZE = 0x00100000


def children(parent: int) -> list:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          f"(Get-CimInstance Win32_Process -Filter 'ParentProcessId={parent}').ProcessId"],
                         capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]


def alive(pid: int) -> bool:
    h = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not h:
        return False
    still = kernel32.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT: still running
    kernel32.CloseHandle(h)
    return still


def apply(pids: list, suspend: bool) -> None:
    fn = ntdll.NtSuspendProcess if suspend else ntdll.NtResumeProcess
    for pid in pids:
        h = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, pid)
        if h:
            fn(h)
            kernel32.CloseHandle(h)


def log(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def main() -> int:
    manager = int(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "resume":
        apply(children(manager), False)
        log("resumed")
        return 0
    if len(sys.argv) > 2 and sys.argv[2] == "pause":
        pids = children(manager)
        apply(pids, True)
        log(f"paused: froze {len(pids)} workers (undo: cooldown.py {manager} resume)")
        return 0
    work_s = float(sys.argv[2] if len(sys.argv) > 2 else 10) * 60
    rest_s = float(sys.argv[3] if len(sys.argv) > 3 else 2) * 60
    log(f"duty cycle on manager {manager}: {work_s / 60:.0f} min work, {rest_s / 60:.0f} min rest")
    frozen: list = []
    try:
        while alive(manager):
            end = time.time() + work_s
            while time.time() < end and alive(manager):
                time.sleep(5)
            if not alive(manager):
                break
            frozen = children(manager)
            apply(frozen, True)
            log(f"resting: froze {len(frozen)} workers")
            time.sleep(rest_s)
            apply(frozen, False)
            frozen = []
            log("working: resumed")
    finally:
        if frozen:
            apply(frozen, False)
            log("resumed on exit")
    log("experiment finished; duty cycle stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
