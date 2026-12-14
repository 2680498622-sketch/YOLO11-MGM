import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='用 YOLO11-MGM 检测图片、图片目录或视频')
    parser.add_argument('source', help='图片、图片目录或视频路径')
    parser.add_argument('--weights', type=Path, default=ROOT / 'runs/train/weights/best.pt')
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f'找不到权重 {args.weights}，请用 --weights 指定训练得到的 best.pt')
    model = YOLO(str(args.weights))
    results = model.predict(
        source=args.source,
        imgsz=640,
        stream=True,
        save=True,
        project=str(ROOT / 'runs'),
        name='predict',
    )
    for result in results:
        print(f'{result.path}  {len(result.boxes)} 个目标')
