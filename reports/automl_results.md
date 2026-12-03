# AutoML Results

Optuna TPE search, 15 trials. Each trial trains on a 10% class-balanced subset of the training split for 2 epoch(s) and is scored on the validation split. All trials are logged to MLflow.

## Leaderboard

| Rank | Trial | Backbone | LR | Weight decay | Val top-1 | Val macro-F1 | ms/image |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 13 | efficientnet_b0 | 9.51e-04 | 2.01e-06 | 0.5341 | 0.5203 | 0.69 |
| 2 | 14 | efficientnet_b0 | 2.48e-03 | 4.51e-05 | 0.5307 | 0.5220 | 0.69 |
| 3 | 4 | resnet18 | 6.36e-04 | 6.80e-04 | 0.4800 | 0.4635 | 0.50 |
| 4 | 8 | efficientnet_b0 | 5.99e-04 | 1.53e-06 | 0.4706 | 0.4463 | 0.68 |
| 5 | 2 | resnet18 | 3.00e-04 | 1.00e-04 | 0.4463 | 0.4244 | 0.50 |
| 6 | 3 | mobilenet_v3_large | 6.25e-04 | 4.21e-06 | 0.4434 | 0.4324 | 0.41 |
| 7 | 6 | resnet18 | 1.98e-04 | 1.46e-05 | 0.4021 | 0.3729 | 0.50 |
| 8 | 0 | efficientnet_b0 | 3.00e-04 | 1.00e-04 | 0.3648 | 0.3286 | 0.68 |
| 9 | 1 | mobilenet_v3_large | 3.00e-04 | 1.00e-04 | 0.3284 | 0.3231 | 0.38 |
| 10 | 9 | efficientnet_b0 | 7.03e-03 | 7.29e-03 | 0.2273 | 0.1917 | 0.68 |
| 11 | 7 | efficientnet_b0 | 1.26e-04 | 6.67e-05 | 0.1842 | 0.1748 | 0.68 |
| 12 | 10 | resnet18 | 3.79e-05 | 1.70e-03 | 0.1178 | 0.0955 | 0.50 |
| 13 | 12 | efficientnet_b0 | 8.73e-03 | 1.64e-06 | 0.1100 | 0.0708 | 0.69 |
| 14 | 5 | mobilenet_v3_large | 4.34e-05 | 5.34e-06 | 0.0474 | 0.0433 | 0.44 |
| 15 | 11 | resnet18 | 4.07e-03 | 5.25e-04 | 0.0224 | 0.0056 | 0.50 |

## Best trial per backbone

| Backbone | Val top-1 | ms/image |
| :--- | ---: | ---: |
| efficientnet_b0 | 0.5341 | 0.69 |
| resnet18 | 0.4800 | 0.50 |
| mobilenet_v3_large | 0.4434 | 0.41 |

## Chosen algorithm

**efficientnet_b0** (trial 13, learning rate 9.51e-04, weight decay 2.01e-06).

Reason: highest validation top-1 of all trials (0.5341), at 0.69 ms per image on the search hardware. The final model fine-tunes this backbone with these hyperparameters.
