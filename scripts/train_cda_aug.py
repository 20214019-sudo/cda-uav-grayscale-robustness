import cv2
import numpy as np
import random
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

class CDATrainer(DetectionTrainer):
    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        imgs = batch['img']
        B = imgs.shape[0]
        for i in range(B):
            r = random.random()
            img_np = (imgs[i].permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
            if r < 0.10:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
                img_np = cv2.merge([gray, gray, gray])
            elif r < 0.30:
                M = np.array([[0.625, 0.375, 0.000],
                              [0.700, 0.300, 0.000],
                              [0.000, 0.300, 0.700]], dtype=np.float32)
                img_np = np.clip(img_np.astype(np.float32) @ M.T, 0, 255).astype(np.uint8)
            imgs[i] = torch.from_numpy(img_np).permute(2,0,1).float() / 255.0
        batch['img'] = imgs.to(batch['img'].device)
        return batch

models = {
    'v5n':  '/home/jhjeong/vision/yolov5nu.pt',
    'v8n':  '/home/jhjeong/vision/yolov8n.pt',
    'v10n': '/home/jhjeong/vision/yolov10n.pt',
    'v11n': '/home/jhjeong/vision/yolo11n.pt',
}

for name, weights in models.items():
    model = YOLO(weights)
    model.train(
        data='/home/jhjeong/vision2/dataset/data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name=f'V{name.upper()}_Train-CDA_Aug_Test-RGB',
        trainer=CDATrainer,
        project='/home/jhjeong/vision2/runs/detect',
        seed=42,
        # Table 4 표준 증강 설정
        fliplr=0.5,        # 좌우 반전 p=0.5
        degrees=15,        # 회전 ±15°
        perspective=0.001, # 원근 왜곡
        scale=0.5,         # 스케일
        translate=0.1,     # 이동
        hsv_h=0.015,       # HSV-H
        hsv_s=0.7,         # HSV-S
        hsv_v=0.4,         # HSV-V
        mosaic=1.0,        # Mosaic p=1.0
        close_mosaic=10,   # 후반 10epoch Mosaic 비활성화
        mixup=0.0,         # Mixup 미적용
    )