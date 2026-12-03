# Model Card: food101-classifier

## Overview

Food image classifier for the 101 Food-101 categories. The registry alias `champion` points to version **1.0.0** (`efficientnet_b0`). The API returns the top three categories with their scores and reports the model version in every response.

## Intended use

Classify one photo of a dish into a Food-101 category. It is a course-project model: not for dietary, allergen or medical decisions, and it has not been evaluated on images outside Food-101 such as other cuisines, menus or packaged food.

## Training data

Food-101: 101 classes, 1,000 images each. The official training set is split 90/10 by class with seed 42 (68,175 train, 7,575 validation). The official test set (25,250 images) is scored once per model.

## Training procedure

AutoML (Optuna TPE) searched backbone, learning rate and weight decay and chose **efficientnet_b0** (trial 13, learning rate 9.51e-04, weight decay 2.01e-06). The leaderboard is in `reports/automl_results.md`.

- Baseline 0.1.0: frozen backbone, new classification head only, 1 epoch.
- Final 1.0.0: full fine-tune, 5 epochs, AdamW, cosine schedule, mixed precision, batch size 128.
- Augmentation: RandomResizedCrop 224 and horizontal flip. Evaluation and serving use Resize 256, CenterCrop 224 and ImageNet normalization.

## Evaluation

| Version | Model | Val top-1 | Val macro-F1 | Test top-1 | Test macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 0.1.0 | baseline | 0.4048 | 0.3797 | 0.4338 | 0.4077 |
| 1.0.0 | final | 0.8222 | 0.8217 | 0.8661 | 0.8656 |

## Registered versions

| Version | semver | Backbone | Best val top-1 | Alias |
| ---: | :--- | :--- | ---: | :--- |
| 1 | 0.1.0 | efficientnet_b0 | 0.4048 |  |
| 2 | 1.0.0 | efficientnet_b0 | 0.8222 | champion |

## Limitations

- Accuracy drops on images that differ from the clean Food-101 photos; the monitoring work measures this with brightness, blur and compression changes.
- Several Food-101 classes look alike (for example steak types and pasta dishes), so top-1 errors cluster there.
- Food-101 has noisy training labels by design; the test labels are clean.
- The headline numbers are for version 1.0.0 on one training run; runs are not seeded, so retraining gives slightly different scores.
