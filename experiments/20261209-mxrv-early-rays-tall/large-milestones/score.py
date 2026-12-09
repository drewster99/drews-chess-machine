"""Score saved 40k/70k/90k checkpoints on Lichess Large. Primary: 90k top-1 early vs R-mxrv."""
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
from itertools import combinations

OUT = Path(__file__).resolve().parent
SUPPORT = Path.home() / 'Library/Application Support/DrewsChessMachine'
BIN = SUPPORT / 'FrozenBuilds/DCM-2896-036c2a81.app/Contents/MacOS/DrewsChessMachine'
BATTERY = SUPPORT / 'OpsScripts/lichess_probes_large.json'
FINGERPRINT = '7483846931880bf93ec21ac0aaa5b7b358da63c90c2c0647a9609266a075e490'
MODELS = {'R-mxrv': '20261201-mxrv-elite-unlik', 'rays': '20261207-mxrv-rays-step0-all',
          'rays-tall': '20261208-mxrv-rays-tall-step0-all', 'early-rays-tall': '20261209-mxrv-early-rays-tall-step0-all'}
STEPS = (40000, 70000, 90000)


def score(name, stem, step):
    checkpoint = SUPPORT / 'Models' / f'{stem}-latest-step{step}.safetensors'
    with checkpoint.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))['__metadata__']
        assert int(header['cum_trainer_step']) == step
        assert hashlib.file_digest(f, 'sha256').hexdigest() == header['content_sha256']
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tmp = Path(tmp)
        positions = tmp / 'positions.jsonl'
        summary = tmp / 'summary.jsonl'
        # Reuse the verified 90k probe from the preceding three-model comparison if available.
        cache = Path('/private/tmp/dcm-90k-paired.NB4rpY')
        cached_summary = cache / f'{stem}-large-summary.jsonl'
        cached_positions = cache / f'{stem}-large.jsonl'
        if step == 90000 and cached_summary.exists() and cached_positions.exists():
            positions, summary = cached_positions, cached_summary
        else:
            subprocess.run([BIN, '--probe-model', checkpoint, '--probe-set-file', BATTERY,
                            '--probe-positions-out', positions, '--probe-out', summary],
                           cwd=tmp, stdout=subprocess.DEVNULL, check=True,
                           env={**os.environ, 'LLVM_PROFILE_FILE': '/dev/null'})
        s = json.loads(summary.read_text())
        assert s['fingerprint_sha256'] == FINGERPRINT and s['model'] == str(checkpoint) and s['n'] == 90378
        compact = tmp / 'rows.gz'
        seen = set()
        top1 = 0
        with positions.open() as f, gzip.open(compact, 'wt') as g:
            writer = csv.writer(g)
            writer.writerow(['puzzle_id', 'rank', 'nll'])
            for line in f:
                p = json.loads(line)
                assert p['puzzleId'] not in seen and p['model'] == str(checkpoint)
                seen.add(p['puzzleId'])
                top1 += p['expectedRank'] == 1
                writer.writerow([p['puzzleId'], p['expectedRank'], p['nll']])
        assert len(seen) == s['n'] and top1 == s['argmaxCorrect']
        compact.replace(OUT / f'{step}-{name}.csv.gz')
        record = tmp / 'record.json'
        record.write_text(json.dumps(s, indent=2) + '\n')
        record.replace(OUT / f'{step}-{name}.json')
        print(step, name, top1, s['pElo'], s['nll'], flush=True)


def compare(step, names):
    results = {}
    for name in names:
        with gzip.open(OUT / f'{step}-{name}.csv.gz', 'rt') as f:
            results[name] = {r['puzzle_id']: (int(r['rank']) == 1, float(r['nll'])) for r in csv.DictReader(f)}
    comparisons = []
    for baseline, model in combinations(names, 2):
        a, b = results[model], results[baseline]
        assert a.keys() == b.keys()
        w = l = both = 0
        differences = []
        for key, (hit, loss) in a.items():
            other, other_loss = b[key]
            w += hit and not other
            l += other and not hit
            both += hit and other
            differences.append(loss - other_loss)
        n = len(a)
        m = w + l
        neither = n - m - both
        term = total = 1
        for j in range(1, min(w, l) + 1):
            term = term * (m-j+1) // j
            total += term
        p = min(1., (2*total)/(1 << m))
        delta = (w-l)/n
        margin = 1.96*math.sqrt((m/n-delta**2)/(n-1))
        r = (both*neither-w*l)/math.sqrt((both+w)*(both+l)*(neither+w)*(neither+l))
        nd = statistics.mean(differences)
        se = statistics.stdev(differences)/math.sqrt(n)
        comparisons.append(dict(model=model, baseline=baseline, model_only=w, baseline_only=l, net=w-l,
                                delta_pp=100*delta, ci_low_pp=100*(delta-margin), ci_high_pp=100*(delta+margin),
                                p_exact=p, pearson_r=r, nll_delta=nd, nll_p_normal=math.erfc(abs(nd/se)/math.sqrt(2))))
    last = 0
    for i, row in enumerate(sorted(comparisons, key=lambda x: x['p_exact'])):
        last = max(last, min(1., (len(comparisons)-i)*row['p_exact']))
        row['p_holm_within_step'] = last
    path = OUT / f'{step}-comparisons.csv'
    with tempfile.NamedTemporaryFile('w', dir=OUT, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=comparisons[0])
        writer.writeheader()
        writer.writerows(comparisons)
    Path(f.name).replace(path)


if __name__ == '__main__':
    published = {}
    while True:
        for step in STEPS:
            names = []
            for name, stem in MODELS.items():
                marker = OUT / f'{step}-{name}.json'
                if not marker.exists() and (SUPPORT/'Models'/f'{stem}-latest-step{step}.safetensors').is_file():
                    try:
                        score(name, stem, step)
                    except (OSError, ValueError, AssertionError, subprocess.SubprocessError) as e:
                        print(f'Will retry {step} {name}: {e!r}', flush=True)
                if marker.exists():
                    names.append(name)
            if len(names) >= 2 and published.get(step) != names:
                compare(step, names)
                published[step] = names
        if all(len(published.get(step, [])) == len(MODELS) for step in STEPS):
            break
        time.sleep(60)
