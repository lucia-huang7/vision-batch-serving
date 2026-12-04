# AutoML Results

Optuna TPE search, 3 trials. Each trial trains on a 1% class-balanced subset of the training split for 1 epoch(s) and is scored on the validation split. All trials are logged to MLflow.

## Leaderboard

| Rank | Trial | Backbone | LR | Weight decay | Val top-1 | Val macro-F1 | ms/image |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | resnet18 | 3.00e-04 | 1.00e-04 | 0.0450 | 0.0184 | 13.47 |
| 2 | 0 | efficientnet_b0 | 3.00e-04 | 1.00e-04 | 0.0250 | 0.0184 | 15.93 |
| 3 | 1 | mobilenet_v3_large | 3.00e-04 | 1.00e-04 | 0.0250 | 0.0128 | 9.00 |

## Best trial per backbone

| Backbone | Val top-1 | ms/image |
| :--- | ---: | ---: |
| resnet18 | 0.0450 | 13.47 |
| efficientnet_b0 | 0.0250 | 15.93 |
| mobilenet_v3_large | 0.0250 | 9.00 |

## Chosen algorithm

**resnet18** (trial 2, learning rate 3.00e-04, weight decay 1.00e-04).

Reason: highest validation top-1 of all trials (0.0450), at 13.47 ms per image on the search hardware. The final model fine-tunes this backbone with these hyperparameters.
