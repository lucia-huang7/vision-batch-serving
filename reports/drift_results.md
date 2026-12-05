# Monitoring and drift replay

Model version: `1.0.0`. Seed 42, 10 images per class; subset SHA-256: `b7dd218da3461df1a3c667f25a896d6563fe20730e025928272e8c267e738bfa`.

PSI uses fixed validation deciles (numeric) and class categories (categorical). Out-of-range shares are per replay; alerts are actual Prometheus snapshots after each scenario, not inferred from the PSI table. Delta is in percentage points.

| Scenario | N | PSI brightness | PSI sharpness | PSI confidence | PSI class | OOR brightness | OOR sharpness | OOR any | Firing alerts | Top-1 | Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Clean | 1010 | 0.0038 | 0.0053 | 0.0193 | 0.0262 | 1.68% | 1.68% | 3.27% | None | 86.44% | +0.00 |
| A (brightness ×0.4) | 1010 | 8.2798 | 5.9393 | 0.0389 | 0.0436 | 47.72% | 34.85% | 67.13% | HighPSI:brightness, HighPSI:sharpness, ImageQualityDrift:brightness, ImageQualityDrift:sharpness | 84.36% | -2.08 |
| A+B (+blur 2) | 1010 | 8.2798 | 8.2798 | 0.3752 | 0.1296 | 47.43% | 100.00% | 100.00% | HighPSI:brightness, HighPSI:prediction_confidence, HighPSI:sharpness, ImageQualityDrift:brightness, ImageQualityDrift:sharpness | 72.77% | -13.66 |
| A+B+C (+JPEG 10) | 1010 | 8.2798 | 8.2798 | 5.4553 | 3.1468 | 47.92% | 97.62% | 99.01% | HighPSI:brightness, HighPSI:predicted_class, HighPSI:prediction_confidence, HighPSI:sharpness, ImageQualityDrift:brightness, ImageQualityDrift:sharpness | 15.54% | -70.89 |

## Completion checks

- clean: PSI PASS; drift alert PASS.
- a: PSI PASS; drift alert PASS.
- ab: PSI PASS; drift alert PASS.
- abc: PSI PASS; drift alert PASS.

Screenshots and demo video recordings must be captured on the GPU host.
