# -*- coding: utf-8 -*-
"""
make_onboard_subset.py

Creates an onboard evaluation subset from test_gray for RPi deployment testing.

Strategy:
  - 80 images with ground truth objects (stratified sample)
  - 20 background-only images (no GT boxes)
  Total: 100 images

Output:
  onboard_subset/
    images/   <- jpg files
    labels/   <- YOLO txt files
    subset_list.txt
"""

import os
import shutil
import random
from pathlib import Path

SEED = 42
N_OBJECT = 80
N_BG = 20
SRC_IMG = Path('/home/jhjeong/vision2/dataset/test_gray/images')
SRC_LBL = Path('/home/jhjeong/vision2/dataset/test_gray/labels')
OUT_DIR  = Path('/home/jhjeong/vision2/onboard_subset')

random.seed(SEED)

img_files = sorted(SRC_IMG.glob('*.jpg'))

obj_imgs = []
bg_imgs  = []

for img in img_files:
    lbl = SRC_LBL / (img.stem + '.txt')
    if lbl.exists() and lbl.read_text().strip():
        obj_imgs.append(img)
    else:
        bg_imgs.append(img)

print(f"Available: {len(obj_imgs)} with objects, {len(bg_imgs)} background-only")

selected_obj = random.sample(obj_imgs, min(N_OBJECT, len(obj_imgs)))
selected_bg  = random.sample(bg_imgs,  min(N_BG,     len(bg_imgs)))
selected = sorted(selected_obj + selected_bg, key=lambda x: x.name)

print(f"Selected: {len(selected_obj)} object + {len(selected_bg)} BG = {len(selected)} total")

# Copy files
(OUT_DIR / 'images').mkdir(parents=True, exist_ok=True)
(OUT_DIR / 'labels').mkdir(parents=True, exist_ok=True)

for img in selected:
    shutil.copy(img, OUT_DIR / 'images' / img.name)
    lbl_src = SRC_LBL / (img.stem + '.txt')
    lbl_dst = OUT_DIR / 'labels' / (img.stem + '.txt')
    if lbl_src.exists():
        shutil.copy(lbl_src, lbl_dst)
    else:
        lbl_dst.write_text('')  # empty label for BG images

# Write list
list_path = OUT_DIR / 'subset_list.txt'
with open(list_path, 'w') as f:
    for img in selected:
        f.write(img.name + '\n')

print(f"\nSaved to: {OUT_DIR}")
print(f"  images/   : {len(list(( OUT_DIR / 'images').glob('*.jpg')))} files")
print(f"  labels/   : {len(list((OUT_DIR / 'labels').glob('*.txt')))} files")
print(f"  subset_list.txt")

# Also create a tar.gz for easy RPi transfer
import subprocess
tar_path = '/home/jhjeong/vision2/onboard_subset.tar.gz'
subprocess.run(
    ['tar', '-czf', tar_path, '-C', '/home/jhjeong/vision2', 'onboard_subset'],
    check=True
)
size = os.path.getsize(tar_path) / 1e6
print(f"\nArchive: {tar_path}  ({size:.1f} MB)")
