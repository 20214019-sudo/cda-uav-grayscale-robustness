import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


DEFAULT_MODELS = {
    "v5n": "yolov5nu.pt",
    "v8n": "yolov8n.pt",
    "v10n": "yolov10n.pt",
    "v11n": "yolo11n.pt",
}


class CDATrainer(DetectionTrainer):
    def __init__(self, *args, p_gray=0.10, p_deut=0.20, **kwargs):
        super().__init__(*args, **kwargs)
        self.p_gray = p_gray
        self.p_deut = p_deut

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        imgs = batch["img"]
        for i in range(imgs.shape[0]):
            r = random.random()
            img_np = (imgs[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            if r < self.p_gray:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
                img_np = cv2.merge([gray, gray, gray])
            elif r < self.p_gray + self.p_deut:
                transform = np.array(
                    [
                        [0.625, 0.375, 0.000],
                        [0.700, 0.300, 0.000],
                        [0.000, 0.300, 0.700],
                    ],
                    dtype=np.float32,
                )
                img_np = np.clip(img_np.astype(np.float32) @ transform.T, 0, 255).astype(
                    np.uint8
                )
            imgs[i] = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
        batch["img"] = imgs.to(batch["img"].device)
        return batch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train YOLO models with Color Domain Augmentation (CDA)."
    )
    parser.add_argument("--data", required=True, help="Path to dataset YAML file.")
    parser.add_argument(
        "--project",
        default="runs/detect",
        help="Output project directory for Ultralytics runs.",
    )
    parser.add_argument(
        "--weights-dir",
        default=".",
        help="Directory containing pretrained YOLO weights, or current directory if names are directly resolvable.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS.keys()),
        choices=list(DEFAULT_MODELS.keys()),
        help="Model variants to train.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--p-gray",
        type=float,
        default=0.10,
        help="Probability of full grayscale conversion. Paper setting: 0.10.",
    )
    parser.add_argument(
        "--p-deut",
        type=float,
        default=0.20,
        help="Probability of deuteranopia-inspired partial channel distortion. Paper setting: 0.20.",
    )
    return parser.parse_args()


def resolve_weights(weights_dir: Path, model_name: str) -> str:
    return str(weights_dir / DEFAULT_MODELS[model_name])


def main():
    args = parse_args()
    weights_dir = Path(args.weights_dir)

    for name in args.models:
        model = YOLO(resolve_weights(weights_dir, name))
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            name=f"V{name.upper()}_Train-CDA_Aug_Test-RGB",
            trainer=CDATrainer,
            project=args.project,
            seed=args.seed,
            fliplr=0.5,
            degrees=15,
            perspective=0.001,
            scale=0.5,
            translate=0.1,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            mosaic=1.0,
            close_mosaic=10,
            mixup=0.0,
            p_gray=args.p_gray,
            p_deut=args.p_deut,
        )


if __name__ == "__main__":
    main()
