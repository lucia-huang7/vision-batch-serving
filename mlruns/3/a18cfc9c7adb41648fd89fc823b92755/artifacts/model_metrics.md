# Model Metrics

Validation is the 10% class-balanced hold-out of the training split (7,575 images). Test is the official Food-101 test set (25,250 images), scored once per model.

| Model | Version | Backbone | Val top-1 | Val macro-F1 | Test top-1 | Test macro-F1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| baseline | 0.1.0 | resnet18 | 0.0100 | 0.0011 | 0.0050 | 0.0033 |
| final | 1.0.0 | resnet18 | 0.0350 | 0.0178 | 0.0500 | 0.0393 |
