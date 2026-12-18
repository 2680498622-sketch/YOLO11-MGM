import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练 YOLO11-MGM')
    parser.add_argument('--data', type=Path, default=ROOT / 'data.yaml')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    model = YOLO(str(ROOT / 'yolo11-MGM.yaml'))
    model.train(
        data=str(args.data.resolve()),
        pretrained=False,
        imgsz=640,
        epochs=150,
        patience=0,
        batch=args.batch,
        workers=8,
        device=0 if torch.cuda.is_available() else 'cpu',
        optimizer='AdamW',
        lr0=0.01,
        seed=args.seed,
        close_mosaic=10,
        amp=False,
        cache=False,
        project=str(ROOT / 'runs'),
        name='train',
    )


