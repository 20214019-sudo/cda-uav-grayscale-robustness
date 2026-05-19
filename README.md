# CDA-UAV-Grayscale-Robustness

This repository contains the reproducibility materials associated with the manuscript:

**Mission-Level Robustness of UAV Onboard Perception under Color-Degraded Sensing Conditions**

## Included Materials

- dataset split lists
- annotation format examples
- training and evaluation scripts
- grayscale and onboard evaluation summaries
- selected metadata for the onboard subset

The full image dataset is not publicly released because it contains self-collected imagery associated with ongoing research and operational considerations.

## Installation

```bash
pip install -r requirements.txt
```

The experiments in the paper used Python 3.10, Ultralytics YOLO, ONNX Runtime, OpenCV, NumPy, Pillow, and PyTorch.

## Repository Structure

- `scripts/`
  - training and evaluation scripts
- `eval/`
  - evaluation summaries and per-image outputs
- `configs/`
  - dataset configuration files
- `splits/`
  - train/test/onboard split lists
- `label_examples/`
  - sample YOLO-format annotation files
- `metadata/`
  - optional metadata tables for the onboard subset
- `samples/`
  - optional selected example images if public release is permitted

## Annotation Format

Annotations follow the YOLO object detection format:

```text
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are normalized by image width and height.

## Experimental Structure

### Grayscale test evaluation
- grayscale test set images: 672

### Onboard grayscale subset
- total onboard subset images: 100
- target-containing images: 80
- background-only images: 20
- annotated target instances: 96

### Evaluation axes
- instance-level TP/FP/FN are computed over 96 annotated target instances
- pseudo-sequence mission analysis is computed over 80 target-containing images

## Embedded Evaluation Conditions

The Raspberry Pi 5 onboard experiments were conducted under the following conditions:

- platform: Raspberry Pi 5
- inference mode: CPU-only
- runtime: ONNX Runtime
- input resolution: 640 x 640
- batch size: 1
- latency definition: ONNX forward-pass inference time
- preprocessing/postprocessing: excluded from reported latency

## Reproducibility Notes

- All public scripts use relative paths or command-line arguments instead of machine-specific absolute paths.
- The default CDA probabilities in the public code match the paper setting:
  - `p_gray = 0.10`
  - `p_deut = 0.20`
- The grayscale seed-evaluation script defaults to five runs:
  - `seeds = [0, 1, 2, 3, 4]`

## Key Onboard Results

### Instance-level onboard detection
- Baseline: TP = 42, FP = 24, FN = 54
- CDA: TP = 52, FP = 12, FN = 44

### Image-level onboard success
- Baseline: 48.8%
- CDA: 55.0%

### Mission success under pseudo-sequence evaluation
- k = 3: 80.8% to 84.6%
- k = 5: 93.8% to 100.0%
- k = 7: 81.8% to 90.9%

## Data Availability

The full dataset is not publicly available because it contains self-collected imagery associated with ongoing research and operational considerations. Selected metadata, split lists, configuration files, and evaluation scripts are provided here for transparency and partial reproducibility.

## License

This repository is released under the MIT License. See [LICENSE](LICENSE).
