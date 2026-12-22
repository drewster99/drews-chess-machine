#!/usr/bin/env python3
"""Pauses DCM training while the Mac runs on battery and continues it on AC power (owner order 2026-12-22).

    nohup /usr/bin/python3 scripts/pause_training_on_battery.py [--allow <out-model file name> ...] </dev/null >/dev/null 2>&1 &

--allow names a run the owner said may train on battery, by its --out-model's file name; every other trainer still pauses.

A pause freezes the trainer where it is (SIGSTOP) and SIGCONT continues it, so no step is lost, no save is made and no new
lineage segment starts, however often the power changes. It covers every trainer process, including ones started while on
battery; probes, the Lichess bot and an interactive app are left alone. Only trainers this script paused are continued, so
one stopped by hand stays stopped.

What a pause costs:
- The step it lands in is timed by wall clock, so the pause counts into that step's `ms=` and into the file's
  cum_train_step_sec. The log gives each pause's length, to subtract.
- A paused trainer keeps its memory, and a Mac that shuts down loses the steps since the last save.

State (what is paused now) and log: pause_training_on_battery.{json,log} in the app's OpsScripts folder. If this script is
stopped during a pause the trainers stay paused; starting it again picks them up from the state file.
"""
import datetime, fcntl, json, os, pathlib, re, signal, subprocess, sys, time

FOLDER = pathlib.Path.home() / "Library/Application Support/DrewsChessMachine/OpsScripts"
EXECUTABLE = "/MacOS/DrewsChessMachine"
TRAINS = re.compile(r"\s--(replay-corpus|train-vs-uci|train)(\s|$)")
OUT_MODEL = re.compile(r"--out-model .*?/([^/\s]+\.safetensors)(?:\s|$)")
POLL_SECONDS = 10


def power_source():
    """'AC Power' or 'Battery Power'; anything else (a UPS, unreadable output) is returned as is and changes nothing."""
    out = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"drawing from '([^']+)'", out)
    return m[1] if m else f"unreadable: {out[:80]!r}"


def processes(columns):
    out = subprocess.run(["/bin/ps", "-axww", "-o", columns], capture_output=True, text=True, check=True, env={"LC_ALL": "C"}).stdout
    return [line.strip() for line in out.splitlines()]


def trainers():
    """{pid: (start time, stopped?, command)}. The start time tells a trainer from a later process with the same pid.

    A trainer is known by its executable, not by its command line: a shell or caffeinate whose arguments name the app's
    path must never be frozen."""
    app = {line.split(None, 1)[0] for line in processes("pid=,comm=") if line.endswith(EXECUTABLE)}
    row = re.compile(r"(\d+)\s+(\w{3} \w{3}\s+\d+ [\d:]+ \d{4})\s+(\S+)\s+(.*)")
    rows = [m.groups() for m in map(row.match, processes("pid=,lstart=,stat=,command=")) if m]
    return {int(p): (start, stat.startswith("T"), cmd) for p, start, stat, cmd in rows if p in app and TRAINS.search(cmd)}


class Pauser:
    def __init__(self, folder, allowed=()):
        self.allowed = set(allowed)
        self.state_path, self.log_path = folder / "pause_training_on_battery.json", folder / "pause_training_on_battery.log"
        self.paused = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.power = None

    def log(self, text):
        with open(self.log_path, "a") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {text}\n")

    def save(self):
        temporary = self.state_path.with_suffix(".json.new")
        temporary.write_text(json.dumps(self.paused, indent=1))
        os.replace(temporary, self.state_path)

    def tick(self, power, running):
        if power != self.power:
            self.log(f"power: {power}")
            self.power = power
        if power == "Battery Power":
            for pid, (start, stopped, command) in running.items():
                name = OUT_MODEL.search(command)
                if stopped or (name and name[1] in self.allowed):
                    continue
                # Recorded before the signal: a crash in between leaves a record of a running trainer, which is harmless.
                self.paused[str(pid)] = {"start": start, "since": time.time(), "name": name[1] if name else command[-80:]}
                self.save()
                os.kill(pid, signal.SIGSTOP)
                self.log(f"paused pid {pid} {self.paused[str(pid)]['name']}")
        elif power == "AC Power":
            for pid, record in list(self.paused.items()):
                if int(pid) in running and running[int(pid)][0] == record["start"]:
                    os.kill(int(pid), signal.SIGCONT)
                    self.log(f"continued pid {pid} {record['name']} after {time.time() - record['since']:.0f} s")
                else:
                    self.log(f"pid {pid} {record['name']} ended while paused")
                del self.paused[pid]
                self.save()


def main():
    flags, allowed = sys.argv[1::2], sys.argv[2::2]
    if len(flags) != len(allowed) or set(flags) - {"--allow"}:
        sys.exit(__doc__)
    lock = open(FOLDER / "pause_training_on_battery.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("already running")
    pauser = Pauser(FOLDER, allowed)
    pauser.log(f"watching, pid {os.getpid()}" + (f"; may train on battery: {', '.join(allowed)}" if allowed else ""))
    while True:
        try:
            pauser.tick(power_source(), trainers())
        except (OSError, subprocess.SubprocessError) as error:  # e.g. a trainer that ended between the listing and the signal
            pauser.log(f"error: {error!r}")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
