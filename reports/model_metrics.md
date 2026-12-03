# Model Metrics

Validation is the 10% class-balanced hold-out of the training split (7,575 images). Test is the official Food-101 test set (25,250 images), scored once per model.

| Model | Version | Backbone | Val top-1 | Val macro-F1 | Test top-1 | Test macro-F1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| baseline | 0.1.0 | efficientnet_b0 | 0.4048 | 0.3797 | 0.4338 | 0.4077 |
| final | 1.0.0 | efficientnet_b0 | 0.8222 | 0.8217 | 0.8661 | 0.8656 |
