# Food-101 EDA Summary

## Dataset

- Classes: 101
- Images: train 68,175, val 7,575, test 25,250
- Images per class (min / max): test 250 / 250, train 675 / 675, val 75 / 75
- Color modes: RGB 100997, L 3

## Image Geometry

- Width: median 512 px, range 193 to 512 px
- Height: median 512 px, range 122 to 512 px
- Shorter side below the 224 px crop: 0.01% of images
- File size: median 48 KB

## Image Quality (validation reference)

| Metric | p1 | median | p99 | outside p1 to p99 |
| :--- | ---: | ---: | ---: | ---: |
| brightness | 46.4 | 118.3 | 178.5 | 2.01% |
| contrast | 24.5 | 55.9 | 87.3 | 2.01% |
| sharpness | 45.2 | 344.5 | 1516.6 | 2.01% |

## Split Consistency (PSI against train)

| Comparison | brightness | contrast | sharpness |
| :--- | ---: | ---: | ---: |
| train vs val | 0.0004 | 0.0020 | 0.0013 |
| train vs test | 0.0008 | 0.0027 | 0.0027 |
