"""Paired Lichess Large file-ray ablations, using the intact milestone as control."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

OUT = Path(__file__).resolve().parent
MILESTONES = OUT.parent / 'large-milestones'
SUPPORT = Path.home() / 'Library/Application Support/DrewsChessMachine'
MODEL = SUPPORT / 'Models/20261209-mxrv-early-rays-tall-step0-all-latest-step70000.safetensors'
BIN = SUPPORT / 'FrozenBuilds/DCM-2896-036c2a81.app/Contents/MacOS/DrewsChessMachine'
SET = SUPPORT / 'OpsScripts/lichess_probes_large.json'
CONTROL = MILESTONES / '70000-early-rays-tall.json'
RESULT = OUT / 'results.json'


def variant(raw, name):
    offset = 8 + int.from_bytes(raw[:8], 'little')
    header = json.loads(raw[8:offset])
    meta = header['__metadata__']
    branch, = json.loads(meta['architecture'])['engram']['branches']
    assert branch['insertion']['block_index'] == 1
    assert [f['feature_set'] for f in branch['feature_sets']] == [
        'ray_rank', 'ray_file', 'ray_diagonal', 'ray_antidiagonal']
    checksum = meta['content_sha256'].encode()
    assert hashlib.sha256(memoryview(raw)[offset:]).hexdigest().encode() == checksum
    masked = {'all-off': set(range(12)), 'file-only': set(range(12)) - {3, 4, 5},
              'file-off': {3, 4, 5}}[name]
    copy = bytearray(raw)
    for i in masked:
        tensor = header[f'engram0.table{i}.weight']
        assert tensor['shape'] == [65536, 8]
        lo, hi = tensor['data_offsets']
        copy[offset+lo:offset+hi] = bytes(hi-lo)
    assert copy[8:offset].count(checksum) == 1
    copy[8:offset] = copy[8:offset].replace(checksum, hashlib.sha256(memoryview(copy)[offset:]).hexdigest().encode())
    return copy


def score():
    intact = json.loads(CONTROL.read_text())
    assert intact['model'] == str(MODEL) and intact['n'] == 90378
    with gzip.open(CONTROL.with_suffix('.csv.gz'), 'rt') as f:
        ranks = {'intact': {r['puzzle_id']: int(r['rank']) for r in csv.DictReader(f)}}
    summaries = {'intact': intact}
    raw = MODEL.read_bytes()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        for name in ('all-off', 'file-only', 'file-off'):
            model = folder / (name + '.safetensors')
            model.write_bytes(variant(raw, name))
            positions = folder / (name + '.jsonl')
            summary = folder / (name + '-summary.jsonl')
            subprocess.run([BIN, '--probe-model', model, '--probe-set-file', SET,
                            '--probe-positions-out', positions, '--probe-out', summary], cwd=folder,
                           env={**os.environ, 'LLVM_PROFILE_FILE': '/dev/null'}, check=True)
            summaries[name] = json.loads(summary.read_text())
            assert summaries[name]['fingerprint_sha256'] == intact['fingerprint_sha256']
            with positions.open() as f:
                ranks[name] = {r['puzzleId']: r['expectedRank'] for r in map(json.loads, f)}
            assert ranks[name].keys() == ranks['intact'].keys()
        for name, values in ranks.items():
            assert len(values) == summaries[name]['n'] == 90378
            assert sum(v == 1 for v in values.values()) == summaries[name]['argmaxCorrect']
        comparisons = {}
        for treatment, reference in [('file-only','all-off'), ('intact','file-off'), ('intact','all-off')]:
            a, b = ranks[treatment], ranks[reference]
            gains = sum(a[i] == 1 and b[i] != 1 for i in a)
            losses = sum(a[i] != 1 and b[i] == 1 for i in a)
            comparisons[f'{treatment} vs {reference}'] = dict(gains=gains, losses=losses, net=gains-losses,
                delta_nll=summaries[treatment]['nll']-summaries[reference]['nll'])
        digest = hashlib.sha256(raw).hexdigest()
        assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == digest
        with gzip.open(folder/'ranks.csv.gz','wt') as f:
            writer = csv.writer(f)
            writer.writerow(['puzzle_id', *ranks])
            for puzzle in ranks['intact']:
                writer.writerow([puzzle, *(v[puzzle] for v in ranks.values())])
        (folder/'ranks.csv.gz').replace(OUT/'ranks.csv.gz')
        record = dict(checkpoint=str(MODEL), sha256=digest, fingerprint=intact['fingerprint_sha256'],
                      scores={k:{m:s[m] for m in ('n','argmaxCorrect','top5Correct','pElo','nll')} for k,s in summaries.items()},
                      paired=comparisons)
        (folder/'results.json').write_text(json.dumps(record, indent=2)+'\n')
        (folder/'results.json').replace(RESULT)


if __name__ == '__main__':
    print('Armed; waiting for completed 70k intact Large score.', flush=True)
    while not RESULT.exists():
        if CONTROL.is_file() and MODEL.is_file():
            try:
                score()
            except (OSError, ValueError, AssertionError, subprocess.SubprocessError) as err:
                print(f'Probe incomplete; will retry: {err!r}', flush=True)
            else:
                print('Paired results verified and saved.', flush=True)
                break
        time.sleep(60)
