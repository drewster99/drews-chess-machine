"""One cutechess-cli match between two engines, for play_ladder.py and the tournament's round_robin.py. Measures only."""
import collections, json, math, os, pathlib, re, subprocess, time

home = pathlib.Path.home()
support = home / "Library/Application Support/DrewsChessMachine"
BUILD = "DCM-3240-f4e179df"
binary = support / "FrozenBuilds" / f"{BUILD}.app/Contents/MacOS/DrewsChessMachine"
cutechess = home / "checkouts/cutechess/build/cutechess-cli"
OPENING_PLIES = 8
OPENINGS_MATCH = "mxrv-ce-from-init-vs-mxrv-step838000-10000games.json"  # its games start from the held-out corpus's first 5,000 different openings


def dcm(name, model):
    """A DCM checkpoint playing its first choice."""
    if not pathlib.Path(model).is_file():
        raise SystemExit(f"missing {model}")
    return [f"name={name}", f"cmd={binary}", "arg=--uci", "arg=--model", f"arg={model}", "proto=uci", "option.Temperature=0", "tc=inf"]


def write_openings(path, count):
    match = json.loads((support / "Matches" / OPENINGS_MATCH).read_text())
    lines = {r["opening"]: r["moves"].split()[:OPENING_PLIES] for r in match["game_records"]}
    with open(path, "w") as f:
        for i in range(count):
            moves = " ".join(f"{p // 2 + 1}. {m}" if p % 2 == 0 else m for p, m in enumerate(lines[i]))
            f.write(f'[Event "opening {i}"]\n[Result "*"]\n\n{moves} *\n\n')


def elo(score):
    return None if score <= 0 or score >= 1 else -400 * math.log10(1 / score - 1)


def play(name, engine, opponent, count, concurrency, stem):
    """Plays count games, each opening with both colors; the result is from name's side. Any game that did not end by the rules stops the script."""
    stem = f"{stem}-{count}games-{time.strftime('%Y%m%d-%H%M%S')}"
    pgn, openings = support / f"Matches/{stem}.pgn", support / f"Matches/{stem}-openings.pgn"
    write_openings(openings, count // 2)
    started = time.time()
    run = subprocess.run([cutechess, "-engine", *engine, "-engine", *opponent,
                          "-openings", f"file={openings}", "format=pgn", "order=sequential", f"plies={OPENING_PLIES}",
                          "-games", "2", "-rounds", str(count // 2), "-repeat", "-concurrency", str(concurrency), "-pgnout", pgn],
                         capture_output=True, text=True, env={**os.environ, "LLVM_PROFILE_FILE": "/dev/null"})
    (support / f"Matches/{stem}.log").write_text(run.stdout + run.stderr)
    games = re.split(r"\n(?=\[Event )", pgn.read_text())
    results, endings, plies, pairs = collections.Counter(), collections.Counter(), [], collections.defaultdict(list)
    for game in games:
        tags = dict(re.findall(r'\[(\w+) "([^"]*)"\]', game))
        white = tags["White"] == name
        score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[tags["Result"]]
        score = score if white else 1 - score
        results[score] += 1
        endings[tags.get("Termination", "normal")] += 1
        plies.append(int(tags["PlyCount"]))
        pairs[tags["Round"]].append(score)
    if run.returncode or len(games) != count or set(endings) - {"normal", "adjudication"} or any(len(p) != 2 for p in pairs.values()):
        raise SystemExit(f"{stem}: exit {run.returncode}, {len(games)} games, endings {dict(endings)}; see its .log")
    means = [sum(p) / 2 for p in pairs.values()]
    score = sum(means) / len(means)
    error = math.sqrt(sum((m - score) ** 2 for m in means) / (len(means) - 1) / len(means)) if len(means) > 1 else 0
    return {"games": len(games), "wins": results[1.0], "draws": results[0.5], "losses": results[0.0],
            "score": score, "score_standard_error": error, "elo": elo(score), "elo_low": elo(score - 1.96 * error), "elo_high": elo(score + 1.96 * error),
            "pair_scores": means, "mean_plies": sum(plies) / len(plies), "seconds": time.time() - started, "build": BUILD, "pgn": pgn.name}
