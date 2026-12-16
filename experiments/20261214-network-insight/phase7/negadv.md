# B6 negative-advantage audit (R-mxrv 782,000 trainer snapshot)

16,384 samples in 4 batches of 4,096 . Unlikelihood share of the summed per-sample gradient norms at the logits: 0.278. Snapshot unchanged: True.

| group | pushed down | mean Â | mean p(played) | played by a later checkpoint | evaluated | sound (≤ 50 cp) |
|---|---:|---:|---:|---:|---:|---:|
| all | 8,127 | -0.908 | 0.252 | 5,034 | 5,034 | 4,407 |
| move:capture | 1,705 | -0.925 | 0.339 | 1,401 | 1,401 | 1,251 |
| move:castling | 161 | -1.025 | 0.351 | 141 | 141 | 131 |
| move:check | 435 | -0.893 | 0.289 | 322 | 322 | 284 |
| move:en_passant | 3 | -1.276 | 0.330 | 3 | 3 | 1 |
| move:promotion | 11 | -0.968 | 0.412 | 10 | 10 | 10 |
| move:quiet | 5,958 | -0.902 | 0.224 | 3,282 | 3,282 | 2,841 |
| phase:0-4 | 986 | -0.606 | 0.263 | 632 | 632 | 556 |
| phase:15-22 | 2,458 | -1.044 | 0.268 | 1,583 | 1,583 | 1,485 |
| phase:5-8 | 1,785 | -0.805 | 0.241 | 1,053 | 1,053 | 875 |
| phase:9-14 | 2,898 | -0.959 | 0.242 | 1,766 | 1,766 | 1,491 |

| later checkpoint | plays the pushed-down move (top 1) |
|---|---:|
| 800,000 | 4,138 |
| 850,000 | 4,042 |
| 900,000 | 4,115 |
| 950,000 | 4,094 |
| 980,000 | 4,093 |
