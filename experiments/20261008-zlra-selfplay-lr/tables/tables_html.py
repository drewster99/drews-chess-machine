import subprocess, sys, html, datetime, os
S = os.path.dirname(os.path.abspath(__file__))
runs = [
    ("replay", "R-replay", "Corpus replay · model 20261008-5-mIMw",
     "8.27M parameters, 3 blocks 9×9, SiLU. LR cycle 0.001–1.0, period 10k steps. Segment 0 ran 0–60k on build 2440; segment 1 (exact resume on build 2491, 12:20 on 10-10, row 60,001) was stopped at ~67,237 by the 21:15 GPU reset; segment 2 (exact resume from 67,000 at 21:17) was stopped by SIGINT at 86,398 on 10-11 13:05 to free its slot for the R-elite branch. The Lichess bot keeps its last R-replay model. Files: Models/20261008-zlra-latest-step*.safetensors (last 20261008-zlra-replay-step86398.safetensors, model ID 20261011-2-abM2); lineage run 0EFE2DA3-070A-4EDF-954A-DB8EB92309B9; logs dcm_log_20261008-094622, 20261010-122003, 20261010-211714."),
    ("silu", "B-siluall", "Corpus replay · SiLU everywhere",
     "5.13M parameters, 3 blocks 7×7. Same LR cycle. Segment 0 ran 0–40k; segment 1 (exact resume, row 40,001) stopped at ~45,975 on a NaN from a GPU reset; segment 1b (exact resume from 45,000, row 45,001) ran to 60k; segment 2 (exact resume, 08:21 on 10-10) stopped by SIGINT at 64,071 to change builds; segment 3 (exact resume on build 2491, 11:13, row 64,072) was stopped at ~74,377 by the 21:15 GPU reset; segment 4 (exact from 74,000 at 21:17) was stopped by the owner at 76,174; segment 5 (exact resume, 21:44 on 10-14, build 2491, log dcm_log_20261014-214445) ran to the 100,000-step limit (13:08 on 10-15). Peak wide pElo 1647.4 at 58,000; still epoch 0 of w3aA5b. Write-up: E-0027 (experiments/summaries/E-0027_2026-10-08_silu-everywhere-relative-cap.html) and 20261005-lr-schedule-ab/README.md “Arm B-siluall: result”. Files: Models/20261008-lrBsiluall-relcap-latest-step*.safetensors (last …-step100000, model ID 20261015-3-Tj2Y); lineage run 66006003-5799-4FA0-B7AE-F3C19E6FD3A5."),
    ("elite", "R-elite", "Corpus replay · branch of R-replay on the elite corpus",
     "R-replay's model from its trainer step 86,398, trained on the Lichess Elite corpus (op24Gp: 14.6M games, mean rating 2568) at a fixed LR of 0.002, momentum 0.90, no cycle; one pass. Steps count from the branch (0). Started 13:05 on 10-11; tests whether R-replay's 1640-mean May corpus caps it. Stopped by SIGINT at 21,006 (21:34) for the R-elitecyc branch. Files: Models/20261011-zlra-elite-latest-step*.safetensors (last …-step21006, model ID 20261011-4-btGW); lineage run ACC058E9-15A5-49EA-8F60-9D1F254EAA4C; log dcm_log_20261011-130546."),
    ("elitecyc", "R-elitecyc", "Corpus replay · branch of R-elite with a gentle LR cycle",
     "R-elite's model from its trainer step 21,006, on the same elite corpus from where R-elite stopped (game 2,162,743). LR cycles 0.002 → 0.02 → 0.002 (geometric cosine, period 10k, no decay) after a 1,000-step warmup; momentum fixed 0.90; zero starting velocity. LR peaks at steps 6k, 16k, 26k, …; troughs at 1k, 11k, 21k, …. Steps count from the branch (0). Build 2503, started 21:39 on 10-11. Files: Models/20261011-zlra-elitecyc-latest-step*.safetensors and the rolling …-latest.safetensors (model ID 20261012-2-dMNh); lineage run E709F4EB-1D95-4166-90FA-F0D31002BB89; logs dcm_log_20261011-213940 (segment 0, SIGINT at 45,467, 15:25 on 10-12) and dcm_log_20261012-153015 (segment 1, exact resume on build 2523). Later segments: exact resumes on build 2523 through segment 12. Stopped by SIGINT at 384,964 (14:23 on 10-25, owner), its last new best was 1786 at 291,000, 14,000 steps into its third pass (epoch 2, from 276,990), and nothing better in the 94,000 steps after (checkpoint comparison: analysis-elitecyc-plateau/README.md); R-elitecyc-anneal branches from that save. Segment 14 (00:04 on 10-26, build 2620, exact resume from 384,964 except the schedule, --accept-inexact schedule; parameters-zlra-elitecyc-decay.json; launch/elitecyc_resume13_decay_launch.sh; log dcm_log_20261026-000416): same 10k cycle, 0.02/0.002 to 386,000, then the peak falls geometrically to 0.001 by 486,000 and the trough to 0.0001 by 586,000, then both held; --epochs 5. Stopped by SIGINT at 409,608 (09:53 on 10-26, owner). Segment 15 (13:31 on 10-26, exact resume from 409,608, same parameters; launch/elitecyc_resume14_decay_launch.sh; log dcm_log_20261026-133117) was killed by a reboot at 16:19 after step 418,090; its last save was 418,000. Segment 16 (16:55 on 10-26, exact resume from 418,000; launch/elitecyc_resume15_decay_launch.sh; log dcm_log_20261026-165556) died without a termination line ~19:10 on 10-29 at step ~604,480, after a sleep/wake on battery; last save 604,000 (18:35). Segment 17 (23:08 on 10-29, exact resume from 604,000; launch/elitecyc_resume16_decay_launch.sh; log dcm_log_20261029-230847-2); stopped by SIGINT at 679,774 (12:47 on 11-1, owner), abort save 679,774. Segment 18 (19:30 on 11-1, exact resume from 679,774, owner; launch/elitecyc_resume17_decay_launch.sh; log dcm_log_20261101-193002-2; --epochs 7 with a step limit ending at trainer step 1,000,000); stopped by SIGINT at 721,584 (10:15 on 11-2, owner, for R-fixedlr self-play). Segment 19 (01:10 on 11-6, exact resume from 721,584; launch/elitecyc_resume18_decay_launch.sh; log dcm_log_20261106-011055); stopped by SIGINT at 883,503 (23:47 on 11-9, owner) for the R-elitecyc-hilr fork. Its 1000-step files from 720k to 790k were later thinned to every 10k, so those rows have no pElo; earlier rows keep the values this page recorded before the thinning."),
    ("hilr", "R-elitecyc-hilr", "Corpus replay · fork of R-elitecyc at 384,964 that keeps the original cycle",
     "Exact resume of R-elitecyc's save at trainer step 384,964 (the point where the main line switched to the decaying schedule), continuing the original cycle 0.002 ↔ 0.02 (geometric cosine, period 10k, no decay; parameters-zlra-elite-gentlecycle.json). Same corpus and feed as the main line. Build 2663; started 23:45 on 11-9 (launch/elitecyc_hilr_fork_launch.sh; log dcm_log_20261109-234535); stopped by SIGINT at 528,527 (20:11 on 11-12, owner). Result E-0029 (analysis-hilr-fork/README.md): trails the main line by 10–33 pElo (large set) and 0.014–0.019 held-out NLL from 400k on; the high-LR cycle was nearly spent at 384,964. Files: Models/20261109-zlra-elitecyc-hilr-latest-step*.safetensors (model ID 20261110-1-lG5l, the Lichess bot's current model); lineage run E709F4EB-1D95-4166-90FA-F0D31002BB89 (a second branch of R-elitecyc's run)."),
    ("fp32", "R-elitecyc-fp32", "Corpus replay · R-elitecyc at 384,964 in fp32 (MPSGraph weight-gradient bug)",
     "Exact fp32 resume of R-elitecyc at trainer step 384,964 (start file 20261112-zlra-elitecyc-fp32-start, the same weights in fp32), same parameters as the main line from there. Build 2669; started 23:45 on 11-12 (log dcm_log_20261112-234508); stopped by the owner at 413,778. Fell 330–380 pElo (large set) behind bf16 by 390k–410k: on macOS 27.2 / M5 Max, MPSGraph computes a wrong fp32 convolution weight gradient once batch × 64 × C_in × k² passes 2^31 and the convolution's output has another consumer (analysis-fp32/). Superseded by R-elitecyc-fp32fix. Files: Models/20261112-zlra-elitecyc-fp32-latest-step*.safetensors."),
    ("fp32fix", "R-elitecyc-fp32fix", "Corpus replay · R-elitecyc at 384,964 in fp32 with the weight-gradient workaround",
     "Same start and parameters as R-elitecyc-fp32, with the fp32 convolutions that pass 2^31 split over input channels (ConvolutionWeightGradientWorkaround). Compare with R-elitecyc (bf16) row for row: same corpus feed and seed from the same saved state. Segment 0: build 2675, 00:31 on 11-14 (launch/elitecyc_fp32fix_launch.sh; log dcm_log_20261114-003038), stopped at 398,310 for a speed test. Segment 1: build 2678 (split re-planned for batch 4096), 15:47 on 11-14 (log dcm_log_20261114-154717, --accept-inexact build), stopped near 400,770. Segment 2: from 400,000 (log dcm_log_20261116-011436), stopped by the owner at 424,550. Segment 3: from 424,550, 19:16 on 11-19 (log dcm_log_20261119-191618), stopped by the battery supervisor at 428,652. Segment 4: from 428,652, 16:40 on 11-21 (log dcm_log_20261121-164043), running to 1,000,000 under the supervisor (OpsScripts/fp32fix_supervisor.py). All resumes after segment 1 EXACT. About 2.4 s/step against bf16's 1.1. Files: Models/20261114-zlra-elitecyc-fp32fix-latest-step*.safetensors."),
    ("lsA", "LS-mode A", "Corpus replay · label smoothing mode 0 (fixed total ε 0.1)",
     "6 blocks of 3×3 at 64 channels (694,767 parameters; the main line's v6 recipe, basic25 input), fresh net 20261122-115-Jdx1, seed 20261122, elite corpus op24Gp from game 0, fixed LR 0.005 after a 1,000-step warmup, momentum 0.9, complement CE on, value smoothing 0.013, step limit 40,000. All three arms train on the same batches; only the policy label smoothing differs. Segment 0: build 2687, 11:59 on 11-22, stopped by the owner at 9,733 / 9,875 / 9,833 (A / B / C). Segment 1: 15:38 on 11-22, every arm resumed exactly from its step-9,000 file (the last common step, so the batches stay paired) on build 2695 (single training executable, streamed corpus shards), replay buffer 1,000,000 → 200,000 positions (min fill 100,000) — the only NOT EXACT item (params); new stem 20261122-lsmode-<arm>-r200k-latest. Design and results: experiments/20261122-label-smoothing-mode/README.md. This arm: policy_label_smoothing_mode 0, ε 0.1 (the main line's setting). Log dcm_log_20261122-115904-2; files Models/20261122-lsmode-A-latest-step*.safetensors."),
    ("lsB", "LS-mode B", "Corpus replay · label smoothing mode 1 (per move δ 0.0033, cap 0.5)",
     "6 blocks of 3×3 at 64 channels (694,767 parameters; the main line's v6 recipe, basic25 input), fresh net 20261122-115-Jdx1, seed 20261122, elite corpus op24Gp from game 0, fixed LR 0.005 after a 1,000-step warmup, momentum 0.9, complement CE on, value smoothing 0.013, step limit 40,000. All three arms train on the same batches; only the policy label smoothing differs. Segment 0: build 2687, 11:59 on 11-22, stopped by the owner at 9,733 / 9,875 / 9,833 (A / B / C). Segment 1: 15:38 on 11-22, every arm resumed exactly from its step-9,000 file (the last common step, so the batches stay paired) on build 2695 (single training executable, streamed corpus shards), replay buffer 1,000,000 → 200,000 positions (min fill 100,000) — the only NOT EXACT item (params); new stem 20261122-lsmode-<arm>-r200k-latest. Design and results: experiments/20261122-label-smoothing-mode/README.md. This arm: policy_label_smoothing_mode 1, δ 0.0033 per alternative, total capped at 0.5. Log dcm_log_20261122-115904-3; files Models/20261122-lsmode-B-latest-step*.safetensors."),
    ("lsC", "LS-mode C", "Corpus replay · no policy label smoothing (ε 0)",
     "6 blocks of 3×3 at 64 channels (694,767 parameters; the main line's v6 recipe, basic25 input), fresh net 20261122-115-Jdx1, seed 20261122, elite corpus op24Gp from game 0, fixed LR 0.005 after a 1,000-step warmup, momentum 0.9, complement CE on, value smoothing 0.013, step limit 40,000. All three arms train on the same batches; only the policy label smoothing differs. Segment 0: build 2687, 11:59 on 11-22, stopped by the owner at 9,733 / 9,875 / 9,833 (A / B / C). Segment 1: 15:38 on 11-22, every arm resumed exactly from its step-9,000 file (the last common step, so the batches stay paired) on build 2695 (single training executable, streamed corpus shards), replay buffer 1,000,000 → 200,000 positions (min fill 100,000) — the only NOT EXACT item (params); new stem 20261122-lsmode-<arm>-r200k-latest. Design and results: experiments/20261122-label-smoothing-mode/README.md. This arm: policy_label_smoothing_epsilon 0 (reference). Log dcm_log_20261122-115904; files Models/20261122-lsmode-C-latest-step*.safetensors."),
    ("mxrv", "R-mxrv", "Corpus replay · owner's new 5×3×3 model on the elite corpus (unlikelihood, flat cycle)",
     "Fresh run from the owner-built model 20261201-3-MxRV (preset v5_mini_3x3: 5 blocks 3×3 at 128 channels, basic25 input, SiLU, clean_add, LN-out, no SE/ReZero; 1,788,975 parameters) on the elite corpus (op24Gp) from game 0. LR cycles 0.002 ↔ 0.02 (geometric cosine, period 10k, momentum 0.9) with no decay, after a 1,000-step warmup; negative_advantage_policy_loss = unlikelihood. Build 2701, started 22:13 on 11-30 (log dcm_log_20261130-221309), target 1,000,000. No comparison run: a baseline for later tests."),
    ("unlik", "R-elitecyc-unlik", "Corpus replay · fork of R-elitecyc at 384,964 with the unlikelihood negative-advantage loss",
     "Exact resume of R-elitecyc's step-384,964 save (bf16) with the main line's decay schedule (parameters-zlra-elitecyc-decay.json) and one change: negative_advantage_policy_loss = unlikelihood (−log(1 − p_played) over the legal moves) instead of complement_ce. Batches identical to R-elitecyc's ([BATCH-HASH] matched at 385,000 and 385,100), so it compares row for row with R-elitecyc from 384,964; no control arm (owner: GPU is scarce). Build 2701 (DCM-2701-e5e79ab2), started 23:58 on 11-22, to trainer step 1,000,000 or until cancelled. Accepted gap: schedule. Design: experiments/20261123-unlikelihood-fork/README.md. Files: Models/20261123-zlra-elitecyc-unlik-latest-step*.safetensors; log dcm_log_20261122-235822."),
    ("anneal", "R-elitecyc-anneal", "Corpus replay · branch of R-elitecyc with the LR annealed",
     "R-elitecyc's abort save at trainer step 384,964 (model 20261025-1-qyUf), on the elite corpus from where R-elitecyc stopped (epoch 2, game 10,696,971). LR falls geometrically 0.002 → 0.0002 over 20,000 steps with no cycle (lr_cycle_keyframes: step 0 peak = trough = 0.002, step 20,000 peak = trough = 0.0002), then holds 0.0002; momentum fixed 0.90; 1,000-step warmup from zero velocity. Steps count from the branch (0); stops at 30,000. Tests why R-elitecyc plateaued: well above its best (1786) means LR noise was the limit, about the same means model capacity. Build 2620, started 14:24 on 10-25, running alone. Finished at 30,000 (step limit, 00:02 on 10-26; no GPU faults; policy_offset_drift warning active throughout, log only). Result: steps 10k–30k average wide pElo 1789.0 (21 rows, SD 3.5, max 1794) and NLL 1.869, against R-elitecyc's epoch-2 average 1756.8 (SD 17.3, max 1786) and NLL 1.897: about +33 pElo on average, flat from 10k on — the LR noise of the high cycle was costing strength; capacity was not yet the limit. Parameters parameters-zlra-elitecyc-anneal.json; launcher launch/elitecyc_anneal_branch_launch.sh. Files: Models/20261025-zlra-elitecyc-anneal-latest-step*.safetensors and the rolling …-latest.safetensors; lineage run 23DF16CB-51D2-4EB6-9FEE-3F22D1BA87D1; log dcm_log_20261025-142424."),
    ("elitefresh", "R-elitefresh", "Corpus replay · from scratch on the elite corpus with R-replay's parameters",
     "R-replay's own untrained start file (20261008-zlra-ab-fresh), parameters (parameters-zlra.json: inverted cycle 0.001–1, period 10k, decay over 1M steps, momentum following) and seed (20261008), fed the elite corpus (op24Gp) instead of w3aA5b; one epoch. Owner request 10-12. Build 2523, started 15:31 on 10-12, beside R-elitecyc. Files: Models/20261012-zlra-elitefresh-latest-step*.safetensors and the rolling …-latest.safetensors; lineage run F79C7568-4DDB-443E-BFB4-8131DAB27F4A; log dcm_log_20261012-153151. Later segments: exact resumes on build 2523 through segment 10. Stopped by SIGINT at 245,158 (14:23 on 10-25, owner). Segment 10 (21:37 on 10-28, exact resume from 245,158, build 2523; launch/elitefresh_resume11_launch.sh; log dcm_log_20261028-213703; --epochs 5 with a step limit ending at trainer step 700,000, owner 10-28), beside R-elitecyc; died without a termination line ~19:10 on 10-29 at step ~278,420, after a sleep/wake on battery; last save 278,000 (18:37). Segment 11 (23:08 on 10-29, exact resume from 278,000, same settings; launch/elitefresh_resume12_launch.sh; log dcm_log_20261029-230847); stopped by SIGINT at 353,776 (12:47 on 11-1, owner), abort save 353,776. Segment 12 (19:30 on 11-1, exact resume from 353,776, owner; launch/elitefresh_resume13_launch.sh; log dcm_log_20261101-193002); stopped by SIGINT at 353,933 (19:36 on 11-1, owner: stop elitefresh until elitecyc hits 1 million steps), abort save 353,933. Resumes by itself when R-elitecyc ends at 1,000,000 (launch/elitefresh_after_elitecyc_1m.sh)."),
    ("fixed", "R-fixedlr", "GUI self-play · model 20261008-4-Ew5t",
     "Fixed LR 0.01, momentum 0.90. Since 08:10 on 10-09 (step ~30.1k): draw keep 0.70, max plies 400, max draws per batch 75%. Steps are trainer steps; across 30 promotions the step count went back only three times, all early and by at most 24 steps. Since 11:34 on 10-10 (step ~61.9k): build 2491, resumed in the GUI from a SIGUSR2 save — not exact only in the replay buffer, which refilled from new games in about 13 minutes. Training halted on the 21:15 GPU reset (its own arena hang) at 70,283; since 22:44, build 2501 resumed from its 16:03 save (trainer step 66,602), so steps after that are redone. Later GUI segments, each a resume not exact only in the replay buffer: 16:19 on 10-12 (build 2523, segment 3, to ~87.8k); segment 4 from session …-Ew5t-33 (trainer step 87,218) three times: 10-14 14:04 (build 2545, minutes), 10-15 17:24 (build 2561, to ~87.8k), and 10-24 02:39 (build 2590) to 109,210 at 20:19 on 10-24, ended by the 10-24 restart; not restarted since. Rows over redone steps show the latest pass. Files: GUI session folders Sessions/*-20261008-7-peGM-*.dcmsession (latest 20261012-144454-20261008-7-peGM-manual); lineage run A2599216-F200-4555-84AD-0CC1BF546011."),
]
def md_to_rows(md):
    rows = [l for l in md.splitlines() if l.startswith("|")]
    head = [c.strip() for c in rows[0].strip("|").split("|")]
    body = [[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]]
    return head, body
def num(x):
    try: return float(x.replace(",", ""))
    except ValueError: return None
sections, cards = [], []
for key, name, kind, desc in runs:
    md = subprocess.run([sys.executable, os.path.join(S, "step_table.py"), key], capture_output=True, text=True, check=True).stdout
    head, body = md_to_rows(md)
    pi = 2  # wide pElo column
    rated = [(num(r[pi]), r) for r in body if num(r[pi]) is not None]
    if not body:
        continue
    best = max(rated, key=lambda t: t[0]) if rated else (None, [""] * len(head))
    last = body[-1]; lastr = rated[-1] if rated else (None, ["—"] * len(head))
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    trs = []
    for r in body:
        step = num(r[0])
        cls = ' class="resume"' if step and step > 1 and step % 1000 else ""
        tds = []
        for i, c in enumerate(r):
            k = "t" if i == 1 else "n"
            if i == pi and rated and r is best[1]: k += " best"
            tds.append(f'<td class="{k}">{html.escape(c)}</td>')
        trs.append(f"<tr{cls}>{''.join(tds)}</tr>")
    cards.append(f'''<div class="card"><div class="cname">{name}</div><div class="ckind">{html.escape(kind)}</div>
<dl><dt>Step</dt><dd>{last[0]}</dd><dt>Latest pElo</dt><dd>{lastr[1][pi]} <span class="at">@ {lastr[1][0]}</span></dd>
<dt>Best pElo</dt><dd>{best[1][pi]} <span class="at">@ {best[1][0]}</span></dd><dt>vLoss</dt><dd>{last[5]}</dd></dl></div>''')
    sections.append(f'<section id="{key}"><h2>{name} <span class="kind">{html.escape(kind)}</span></h2><p class="desc">{html.escape(desc)}</p><div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div></section>')
# LR-cycle peaks: every 10k peak for the three live runs, ±1,000 steps.
pmd = subprocess.run([sys.executable, os.path.join(S, "peak_table.py")], capture_output=True, text=True, check=True).stdout
phead, pbody = md_to_rows(pmd)
pth = "".join(f"<th>{html.escape(h)}</th>" for h in phead)
ptrs = []
for r in pbody:
    hot = r[5] not in ("", "0")
    tds = "".join(f'<td class="{"t" if i == 1 else "n"}{" best" if hot and i in (3, 5, 6) else ""}">{html.escape(c)}</td>' for i, c in enumerate(r))
    ptrs.append(f"<tr>{tds}</tr>")
peaks = (f'<section id="peaks"><h2>LR-cycle peaks <span class="kind">all three runs, ±1,000 steps around each 10k peak</span></h2>'
         f'<p class="desc">Peaks fall at 1k, 11k, 21k, … (10,000-step cycle, starting at its peak after a 1,000-step warmup). B-siluall decays its peak over 10,000,000 steps, R-replay over 1,000,000; R-fixedlr has no cycle (LR 0.01). Median gNorm is the step lines\' rolling gradient norm in the window; clipped steps are <code>[GRAD-CLIP] applied=true</code>; alarms count raise / escalate / worsen of the two BN-variance rules. Highlighted: windows with clipped steps. An empty row: not reached yet.</p>'
         f'<div class="scroll"><table><thead><tr>{pth}</tr></thead><tbody>{"".join(ptrs)}</tbody></table></div></section>')
# LR schedules: one row per run, from each run's parameters file (hand-kept; verified 2026-10-12).
sched_head = ["run", "LR shape", "LR low", "LR peak", "period", "first peak / low (run steps)", "peak decay", "momentum", "√batch scaling", "warmup"]
sched_rows = [
    ["R-replay", "cosine cycle, geometric, inverted (starts at peak)", "0.001", "1.0", "10,000", "peaks 1k, 11k, 21k …; lows 6k, 16k, 26k …", "peak → 0.001, low → 1e-6 over 1,000,000 steps (logged peak 0.58 at 81k)", "follows LR: 0.85 at peak, 0.95 at low", "on (×1 at batch 4096)", "1,000"],
    ["B-siluall", "same as R-replay", "0.001", "1.0", "10,000", "peaks 1k, 11k, 21k …; lows 6k, 16k, 26k …", "peak → 0.0001, low → 1e-5 over 10,000,000 steps", "follows LR: 0.85 at peak, 0.95 at low", "on (×1 at batch 4096)", "1,000"],
    ["R-elite", "fixed", "0.002", "0.002", "—", "—", "none", "fixed 0.90", "off", "1,000"],
    ["R-elitecyc", "cosine cycle, geometric, not inverted (starts at low)", "0.002", "0.02", "10,000", "lows 1k, 11k, 21k, 31k …; peaks 6k, 16k, 26k, 36k …", "none", "fixed 0.90", "off", "1,000 (0 → 0.002)"],
    ["R-elitecyc-hilr", "same as R-elitecyc", "0.002", "0.02", "10,000", "continues R-elitecyc's phase from 384,964", "none", "fixed 0.90", "off", "none (exact resume)"],
    ["R-elitecyc-fp32 / -fp32fix", "R-elitecyc's from 384,964 (parameters-zlra-elitecyc-decay.json keyframes, 10k cycle: peak 0.02 → 0.001 from 386k to 486k, then held; trough 0.002 → 0.000447 by 486k → 0.0001 by 586k)", "0.0001", "0.02", "10,000", "continues R-elitecyc's phase from 384,964", "geometric between keyframes, 386k → 586k", "fixed 0.90", "off", "none (exact resume)"],
    ["LS-mode A / B / C", "fixed", "0.005", "0.005", "—", "—", "none", "fixed 0.90", "off", "1,000 (0 → 0.005)"],
    ["R-elitecyc-anneal", "keyframes, no cycle (peak = trough at each keyframe): geometric fall, then held", "0.0002", "0.002", "—", "0.002 at 0 (after warmup at 1k) → 0.0002 at 20k, held to 30k; never cycles back", "built into the fall", "fixed 0.90", "off", "1,000 (0 → 0.002)"],
    ["R-elitefresh", "same as R-replay", "0.001", "1.0", "10,000", "peaks 1k, 11k, 21k …; lows 6k, 16k, 26k …", "peak → 0.001, low → 1e-6 over 1,000,000 steps", "follows LR: 0.85 at peak, 0.95 at low", "on (×1 at batch 4096)", "1,000"],
    ["R-fixedlr", "fixed", "0.01", "0.01", "—", "—", "none", "fixed 0.90", "off", "1,000"],
]
sth = "".join(f"<th>{html.escape(h)}</th>" for h in sched_head)
strs = "".join("<tr>" + "".join(f'<td class="{"t" if i in (0, 1, 5, 6, 7, 8) else "n"}">{html.escape(c)}</td>' for i, c in enumerate(r)) + "</tr>" for r in sched_rows)
schedules = (f'<section id="schedules"><h2>LR schedules <span class="kind">each run\'s learning-rate and momentum settings</span></h2>'
             f'<p class="desc">Values are the LR applied at batch 4096, as the step lines log it. A cycle\'s position depends only on the trainer step: (step − warmup) mod period. Geometric interpolation spends equal time per factor of the LR, so R-elitecyc is at 0.0063 a quarter of the way up, not 0.011.</p>'
             f'<div class="scroll"><table><thead><tr>{sth}</tr></thead><tbody>{strs}</tbody></table></div></section>')
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
page = f"""<title>DCM Training Step Tables</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=EB+Garamond:wght@400;600&family=IBM+Plex+Mono:wght@400;600&display=swap">
<style>
/* Layout: summary strip of run cards, then one scrolling table per run. */
:root {{ --bg:#f7f8f6; --fg:#1b1f1d; --muted:#626a66; --line:#dde2df; --head:#eaefec; --stripe:#f0f3f1; --accent:#2f6f5e; --mark:#e3f0ea; --resume:#fbf3e2;
  --serif:"Apple Garamond","EB Garamond",Garamond,Georgia,serif; --mono:"IBM Plex Mono",ui-monospace,"SF Mono",Menlo,monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#131715; --fg:#e6ebe8; --muted:#97a19c; --line:#2a312e; --head:#1d2321; --stripe:#181d1b; --accent:#7cc4ad; --mark:#1f3a31; --resume:#33291a; color-scheme:dark; }} }}
:root[data-theme="dark"] {{ --bg:#131715; --fg:#e6ebe8; --muted:#97a19c; --line:#2a312e; --head:#1d2321; --stripe:#181d1b; --accent:#7cc4ad; --mark:#1f3a31; --resume:#33291a; color-scheme:dark; }}
body {{ background:var(--bg); color:var(--fg); font-family:var(--serif); font-size:16px; padding-inline:16px; padding-block:24px 40px; }}
main {{ max-width:1500px; margin:0 auto; display:grid; gap:28px; }}
h1 {{ font-weight:600; font-size:30px; margin:0; text-wrap:balance; }}
h2 {{ font-weight:600; font-size:22px; margin:0 0 4px; }}
.kind {{ font-size:15px; font-weight:400; color:var(--muted); margin-left:8px; }}
.desc, .stamp {{ color:var(--muted); margin:0 0 10px; max-width:75ch; line-height:1.4; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
.card {{ border:1px solid var(--line); border-radius:6px; padding:12px 14px; background:var(--head); min-width:0; }}
.cname {{ font-weight:600; font-size:19px; }} .ckind {{ color:var(--muted); font-size:14px; margin-bottom:8px; }}
dl {{ display:grid; grid-template-columns:auto 1fr; gap:3px 14px; margin:0; }}
dt {{ color:var(--muted); font-size:14px; }} dd {{ margin:0; font-family:var(--mono); font-size:13px; font-variant-numeric:tabular-nums; text-align:right; }}
.at {{ color:var(--muted); }}
.scroll {{ overflow-x:auto; border:1px solid var(--line); border-radius:6px; }}
table {{ border-collapse:collapse; font-size:12.5px; font-family:var(--mono); font-variant-numeric:tabular-nums; width:max-content; }}
th {{ background:var(--head); font-family:var(--serif); font-size:14px; font-weight:600; padding:6px 10px; text-align:right; border-bottom:1px solid var(--line); white-space:nowrap; }}
td {{ padding:3px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
td.n {{ text-align:right; }} td.t {{ text-align:left; color:var(--muted); }}
tbody tr:nth-child(even) {{ background:var(--stripe); }}
tr.resume {{ background:var(--resume) !important; }}
td.best {{ background:var(--mark); color:var(--accent); font-weight:600; }}
.notes {{ color:var(--muted); font-size:14px; line-height:1.45; max-width:90ch; margin:0; padding-left:18px; }}
</style>
<main>
<header><h1>DCM training step tables</h1><p class="stamp">The zlra lineage's runs since 2026-10-08 (corpus replay on the May and elite corpora, and R-fixedlr self-play), one row per 1,000 trainer steps. Generated {now} from the session logs and the checkpoint files' test-set results.</p></header>
<div class="cards">{''.join(cards)}</div>
<ul class="notes">
<li><b>wide pElo / NLL</b>: the 4,435-puzzle Lichess set. Corpus replay rows read the step's checkpoint file, or, where the file has since been thinned away, the value recorded from it (<code>wide_pelo_record.json</code>); R-fixedlr averages the live GUI ticks within ±500 steps. The highlighted cell is each run's best.</li>
<li><b>rv max/med</b>: the largest batch-norm channel running variance ÷ its layer's median, worst layer, from the nearest live layer-health read.</li>
<li><b>buffer avg plies/game</b>: plies ÷ games fed since the previous row (corpus replay); the new-game average from the composition line (self-play).</li>
<li>Shaded rows mark the first step of a resumed segment; its feed counters restart, so that row has no plies/game.</li>
<li>GPU resets on 2026-10-09 at 19:36:49, 21:37:09 and 22:59:04 (each early in an R-fixedlr arena) corrupted one step in each running process: B-siluall's NaN at ~45,975 (resumed), clipped 10M-norm gradients elsewhere.</li>
<li>All three runs moved from build 2440 to 2491 on 10-10 (B-siluall 11:13, R-fixedlr 11:34, R-replay 12:20): every GPU submission now names its network, stage and batch size, and a flight recorder logs what was on the GPU around any fault (<code>[GPU-INFLIGHT]</code>). A fourth GPU hang at 21:15:26 on 10-10 came again from R-fixedlr's process 68 s into an arena; every run's safeguards stopped training with no save after it.</li>
<li>Corpus-replay pElo swings with the LR cycle: LR peaks (≈ 1.0) at steps 1k, 11k, 21k, 31k, 41k, … and bottoms out (≈ 0.001) at 6k, 16k, 26k, 36k, 46k, …; ratings peak about 1–2k steps after the bottom.</li>
</ul>
{schedules}
{peaks}
{''.join(sections)}
</main>"""
out = os.path.join(S, "training_tables.html")
open(out, "w").write(page)
print(out, len(page))
