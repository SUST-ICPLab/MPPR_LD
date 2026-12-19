# Step16B Latent Generation Diagnostic

- Status: complete
- Test used: false
- Train/val reference: 56/10
- Perturbation subject: validation `014`

## Manifold distances

| sample | subject | pooled NN RMS | full NN RMS | full percentile vs val | full ratio to val median |
|---|---:|---:|---:|---:|---:|
| step16b_val014_ddim50 | 014 | 0.588278 | 0.985119 | 100.0% | 1.158 |
| step16b_val014_ddim50_g1p0 | 014 | 0.584023 | 0.958036 | 90.0% | 1.126 |
| step16b_val014_ddim200_g1p0 | 014 | 0.588436 | 0.964904 | 90.0% | 1.134 |

## Decoder perturbation robustness

| normalized sigma | MAE | change from mu reconstruction | lesion MAE | boundary MAE | gradient MAE |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.026275 | 0.000000 | 0.020048 | 0.033205 | 0.013956 |
| 0.01 | 0.026286 | 0.000610 | 0.020073 | 0.033216 | 0.014046 |
| 0.02 | 0.026340 | 0.001221 | 0.020144 | 0.033274 | 0.014162 |
| 0.05 | 0.026688 | 0.003052 | 0.020638 | 0.033709 | 0.014602 |
| 0.1 | 0.027645 | 0.006103 | 0.022328 | 0.035208 | 0.015523 |
| 0.2 | 0.030344 | 0.012203 | 0.027987 | 0.040160 | 0.017766 |

Interpretation must compare generated-to-train distance with the real validation-to-train reference and must not use test subjects. Decoder robustness is descriptive; do not change Step14 based on test.
