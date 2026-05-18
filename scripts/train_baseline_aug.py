from ultralytics import YOLO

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
        name=f'V{name.upper()}_Train-RGB_Aug_Test-RGB',
        project='/home/jhjeong/vision2/runs/detect',
        seed=42,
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
    )