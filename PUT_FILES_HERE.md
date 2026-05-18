# Files To Copy Into This Folder

Copy the exported files from the remote server into the following locations.

## `scripts/`

Put these files here:

- `rpi_onboard_eval.py`
- `make_onboard_subset.py`
- `eval_gray_seeds.py`
- `calc_stats_v8n_5seeds.py`
- `train_cda_aug.py`
- `train_baseline_aug.py`
- `cda_transforms.py`

## `eval/`

Put these files here:

- `summary.json`
- `baseline_per_image.csv`
- `cda_per_image.csv`
- `differential_cases.json`

## `configs/`

Put these files here:

- `data.yaml`
- `gray_test.yaml`

## `splits/`

Put these files here:

- `train_images.txt`
- `test_images.txt`
- `test_gray_images.txt`
- `onboard_subset_images.txt`

## `label_examples/`

Put a few example YOLO label files here from:

- `dataset/train/labels`
- `dataset/test/labels`
- `onboard_subset/labels`

## `metadata/` (optional)

Add metadata CSV files here if you decide to release them.

Suggested files:

- `onboard_subset_metadata.csv`
- `grayscale_eval_summary.csv`

## `samples/` (optional)

Add selected example images here only if public release is allowed.
