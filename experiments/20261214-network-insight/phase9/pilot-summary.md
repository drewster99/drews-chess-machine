| Chunk | Positions | fp32 vs production solve differences | Max \|Δ margin\| | Plane-17 FD agreement | FD relative error median / p99 / max | Submissions | GPU ms median / max | Wall s median / max | Run wall (s) | Peak footprint | Exit, fault, slow, watcher stop, problem |
|---:|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|
| 512 | 90,378 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.0666 / 1.856 | 531 | 42 / 117 | 0.28 / 1.08 | 347 | 2.7 GB | 0, none, none, none, none |
| 1,024 | 90,378 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.0666 / 1.856 | 267 | 68 / 195 | 0.51 / 0.78 | 316 | 3.5 GB | 0, none, none, none, none |
| 2,048 | 90,378 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.0666 / 1.856 | 135 | 171 / 311 | 1.21 / 1.66 | 372 | 4.7 GB | 0, none, none, none, none |
| 4,096 | 90,378 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.0666 / 1.856 | 69 | 324 / 503 | 2.41 / 3.49 | 371 | 7.7 GB | 0, none, none, none, none |
| 8,192 | 90,378 | 884 (0.98 %) | 0.322 | 89,810 (99.37 %) | 0.0009 / 0.0666 / 1.856 | 36 | 642 / 1095 | 5.34 / 6.38 | 401 | 13.8 GB | 0, none, none, none, none |
