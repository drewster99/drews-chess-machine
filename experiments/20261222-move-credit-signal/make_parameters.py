"""Writes each run's parameter file: R-mxrv's own parameters with only the policy credit (and its matching
policy_loss_weight) changed, so a diff against R-mxrv's file shows the whole difference.

    python3 make_parameters.py <run> <policy_move_credit 0|1|2> <lambda> <policy_loss_weight> [step_line_interval_sec]
"""
import json, pathlib, sys

here = pathlib.Path(__file__).resolve().parent
source = here.parent / "20261201-mxrv-5x3x3-elite" / "parameters.json"

run, mode, lam, weight = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
parameters = json.loads(source.read_text())
parameters["policy_move_credit"] = mode
parameters["policy_move_credit_lambda"] = lam
parameters["policy_loss_weight"] = weight
if len(sys.argv) > 5:
    parameters["step_line_interval_sec"] = float(sys.argv[5])
out = here / f"parameters-{run}.json"
with out.open("x") as f:
    f.write(json.dumps(parameters, indent=1, sort_keys=True) + "\n")
print(out)
