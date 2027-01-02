#!/usr/bin/env python3
"""Freezes this experiment's trainers (SIGSTOP) while less than 8 GB of disk is free and continues them at 12 GB (owner: don't let the disk fill up).

    disk_guard.py         runs until run_all.sh ends it

It continues only trainers it froze, and only on AC power, so it never undoes the battery watcher's pause. Nothing is deleted."""
import os, pathlib, shutil, signal, subprocess, time

LOW, ENOUGH = 8 * 2**30, 12 * 2**30
name = pathlib.Path(__file__).resolve().parent.name
frozen = set()


def output(*command): return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def trainers():
    """The app processes themselves, known by executable: caffeinate's command line names the app too."""
    app = {line.split(None, 1)[0] for line in output("/bin/ps", "-axww", "-o", "pid=,comm=").splitlines() if line.endswith("/MacOS/DrewsChessMachine")}
    rows = (line.split(None, 2) for line in output("/bin/ps", "-axww", "-o", "pid=,stat=,command=").splitlines())
    return {int(pid): stat for pid, stat, command in rows if pid in app and "--replay-corpus" in command and f"/{name}-" in command}


while True:
    free, running = shutil.disk_usage(pathlib.Path.home()).free, trainers()
    frozen &= running.keys()
    if free < LOW:
        for pid in [p for p, stat in running.items() if not stat.startswith("T")]:
            os.kill(pid, signal.SIGSTOP)
            frozen.add(pid)
            print(f"{time.strftime('%F %T')} {free / 2**30:.1f} GB free: froze trainer {pid}", flush=True)
    elif frozen and free >= ENOUGH and "AC Power" in output("/usr/bin/pmset", "-g", "batt"):
        for pid in frozen:
            os.kill(pid, signal.SIGCONT)
            print(f"{time.strftime('%F %T')} {free / 2**30:.1f} GB free: continued trainer {pid}", flush=True)
        frozen = set()
    time.sleep(30)
