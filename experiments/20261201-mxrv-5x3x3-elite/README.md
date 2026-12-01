# 2026-11-30 — R-mxrv: new 5×3×3 model on the elite corpus

**Status:** running (segment 0, started 2026-11-30 ~22:35 CST via `launch.sh`, log `dcm_log_20261130-221309.txt`, target trainer step 1,000,000).

- **Start model:** owner-built `20261201-041023-20261201-3-MxRV-manual.safetensors` (model 20261201-3-MxRV, preset v5_mini_3x3; built in GUI build 2687): 5 blocks 3×3, 128 channels, basic25 input, SiLU pre-activation, `clean_add` skips, layer-norm block output, no SE / ReZero, stem 5×5, intermediate_conv policy head (128 pre-conv ch, fp32_from_pre_bn tail), W/D/L value head (24 conv ch, 128 hidden), He final inits, bf16; 1,788,975 parameters.
- **Corpus:** elite `20260704-215145-op24Gp`, 7 epochs allowed.
- **Parameters** (`parameters.json`): the unlikelihood fork's file with only its first keyframe kept — R-elitecyc's 0.002 ↔ 0.02 cosine cycle (10k period, momentum 0.9) held for the whole run, no decay to small LRs (owner: "our larger size LR schedule that doesn't go down to the very small sizes"); `negative_advantage_policy_loss` = unlikelihood (2).
- **Build:** frozen DCM-2701-e5e79ab2. Run ID 5D17A5D6-0557-4563-904B-F9E4FBF8CE11, seed 7039237 (drawn).
- **Out-model stem** `20261201-mxrv-elite-unlik-latest`, checkpoint every 1,000 steps. ~520 ms/step at start.
