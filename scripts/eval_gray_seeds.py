# eval_gray_v8n_seeds.py
from ultralytics import YOLO

for seed in [2, 3]:
    # Baseline Gray
    model = YOLO(f'/home/jhjeong/vision2/runs/detect/VV8N_Train-RGB_Test-RGB_seed{seed}/weights/best.pt')
    model.val(
        data='/home/jhjeong/vision2/dataset/gray_test.yaml',
        imgsz=640,
        batch=16,
        name=f'VV8N_Train-RGB_Test-Gray_seed{seed}',
        project='/home/jhjeong/vision2/runs/detect',
    )
    # CDA Gray
    model = YOLO(f'/home/jhjeong/vision2/runs/detect/VV8N_Train-CDA_Test-RGB_seed{seed}/weights/best.pt')
    model.val(
        data='/home/jhjeong/vision2/dataset/gray_test.yaml',
        imgsz=640,
        batch=16,
        name=f'VV8N_Train-CDA_Test-Gray_seed{seed}',
        project='/home/jhjeong/vision2/runs/detect',
    )