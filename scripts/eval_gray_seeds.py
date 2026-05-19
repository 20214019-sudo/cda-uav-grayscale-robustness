import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate baseline and CDA YOLOv8n checkpoints on the grayscale test set."
    )
    parser.add_argument(
        "--runs-dir",
        required=True,
        help="Base directory containing training run folders.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to grayscale evaluation dataset YAML (e.g., gray_test.yaml).",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Optional output directory for validation runs. Defaults to --runs-dir.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="Seed indices to evaluate. Default matches the paper's five-run setting.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    project = args.project if args.project is not None else str(runs_dir)

    for seed in args.seeds:
        baseline_weights = (
            runs_dir / f"VV8N_Train-RGB_Test-RGB_seed{seed}" / "weights" / "best.pt"
        )
        cda_weights = (
            runs_dir / f"VV8N_Train-CDA_Test-RGB_seed{seed}" / "weights" / "best.pt"
        )

        model = YOLO(str(baseline_weights))
        model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            name=f"VV8N_Train-RGB_Test-Gray_seed{seed}",
            project=project,
        )

        model = YOLO(str(cda_weights))
        model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            name=f"VV8N_Train-CDA_Test-Gray_seed{seed}",
            project=project,
        )


if __name__ == "__main__":
    main()
