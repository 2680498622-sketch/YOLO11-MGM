import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='评估 YOLO11-MGM 在铁路安全着装数据集上的检测性能')
    parser.add_argument('--weights', type=Path, default=ROOT / 'runs/train/weights/best.pt')
    parser.add_argument('--data', type=Path, default=ROOT / 'data.yaml')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f'找不到权重 {args.weights}，请用 --weights 指定训练得到的 best.pt')
    model = YOLO(str(args.weights))
    model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=640,
        batch=1,
        workers=0,
        project=str(ROOT / 'runs'),
        name=args.split,
    )
