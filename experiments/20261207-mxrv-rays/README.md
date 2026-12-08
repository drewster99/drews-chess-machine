# R-mxrv directional rays

Fork a numbered R-mxrv trainer checkpoint onto one branch after block 4. Each square reads its rank, file, ascending diagonal and antidiagonal. Each direction owns three 32,768-row tables of width 16. Use the existing ray-frequency key encoding. Zero-initialize the value projection to preserve the parent's initial predictions.

## Validation and launch

1. Compare the training keys on every square with the frequency analyzer's rank, file and diagonal line keys. Check older carriers refuse directional features.
2. Build, run the Engram tests and recheck the changes.
3. Derive the graft from a fixed parent. Check its header and compare every parent weight and optimizer tensor with the corresponding graft tensor. Check all twelve table dimensions, independent feature seeds, the zero value projection, and trainer clock.
4. Resume with the parent's training parameters and corpus `20260704-215145-op24Gp`, accepting the graft gap. Use separate output files and rolling checkpoints. Verify training advances beyond the parent step.

## Run started December 7, 2026

Frozen Release build `DCM-2896-036c2a81` forked `20261201-mxrv-elite-unlik-latest-step609000.safetensors` into `20261207-mxrv-rays-graft.safetensors` in the app's Models directory. All 142 inherited tensors matched byte-for-byte. The graft added twelve tables and two projections. On one probe board the analyzer reported 64 lookups for each head and 8, 8, 15 and 15 distinct keys across the four directions.

The launcher commands were `FROZEN=DCM-2896-036c2a81 ./launch.sh graft` and `FROZEN=DCM-2896-036c2a81 ./launch.sh train`. The replay restored the sampler, dropout and trainer state at 609,000, and reported its first update at 609,001. The rolling output is `20261207-mxrv-rays-latest.safetensors`, with the first scheduled save at 610,000. The run targets the baseline's step 1,000,000. Its macOS job label is `com.nuclearcyborg.dcm.mxrv-rays.609000`.
