#!/bin/zsh
# Once an hour: probe every new checkpoint of the series (probe_all.py skips what is already probed), refresh the
# telemetry, the analysis and the report, then commit and push only this pipeline's outputs. Runs until killed; a
# failing step is logged and retried next hour rather than ending the loop, so one bad checkpoint can't stop processing.
set -u
cd "${0:A:h}"
repo="${0:A:h:h:h}"
outputs=(
    experiments/20261209-engram-series-analysis/summaries
    experiments/20261209-engram-series-analysis/telemetry.json
    experiments/20261209-engram-series-analysis/analysis.json
    experiments/20261209-engram-series-analysis/report.html
    experiments/20261209-engram-series-analysis/analyze-engram
    experiments/20261201-mxrv-5x3x3-elite/large_probe.jsonl
    experiments/20261204-engram-poc/large_probe-a.jsonl
    experiments/20261209-mxrv-early-rays-tall/large_probe.jsonl
    experiments/20261209-mxrv-rays-file/large_probe.jsonl
    experiments/20261211-mxrv-file-every-block/large_probe.jsonl
)
while true; do
    echo "=== $(date '+%F %T') tick"
    if python3 probe_all.py --workers 2 && python3 telemetry.py && python3 analyze.py && python3 report.py; then
        steps=$(python3 -c "
import json; a = json.load(open('analysis.json'))
print(' / '.join(f'{r} {a[\"runs\"][r][\"final_step\"]:,}' for r in ('file-every-block', 'k15') if r in a['runs'] and a['runs'][r].get('final_step')), '/ R-mxrv', f\"{a['rmxrv']['rows'][-1]['step']:,}\")")
        if [[ -n "$(git -C "$repo" status --porcelain -- $outputs)" ]]; then
            git -C "$repo" add -- $outputs &&
            git -C "$repo" commit -q -m "Engram series: hourly probes to $steps" -- $outputs &&
            git -C "$repo" push -q && echo "committed: $steps"
        else
            echo "nothing new"
        fi
    else
        echo "pipeline step failed (exit $?); retrying next hour"
    fi
    sleep 3600
done
