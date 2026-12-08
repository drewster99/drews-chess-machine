# R-mxrv directional rays

Fork a numbered R-mxrv trainer checkpoint onto one branch after block 4. Each square reads its rank, file, ascending diagonal and antidiagonal. Each direction owns three 32,768-row tables of width 16. Use the existing ray-frequency key encoding. Zero-initialize the value projection to preserve the parent's initial predictions.

## Validation and launch

1. Compare the training keys on every square with the frequency analyzer's rank, file and diagonal line keys. Check older carriers refuse directional features.
2. Build, run the Engram tests and recheck the changes.
3. Derive the graft from a fixed parent. Check its header and compare every parent weight and optimizer tensor with the corresponding graft tensor. Check all twelve table dimensions, independent feature seeds, the zero value projection, and trainer clock.
4. Resume with the parent's training parameters and corpus `20260704-215145-op24Gp`, accepting the graft gap. Use separate output files and rolling checkpoints. Verify training advances beyond the parent step.
