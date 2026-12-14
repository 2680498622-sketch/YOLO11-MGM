# YOLO11-MGM

### Image-based safety-attire detection network for railway maintenance depots

**铁路检修库安全着装图像检测网络**

Tu Hongbin, Zhai Ruiyuan, Huang Zanyu, Liang Guiqing, Tao Ruihang

> YOLO11-MGM 面向铁路检修库内的小目标、遮挡及线性背景干扰，将方向感知状态空间模块 C2LMamba、几何结构增强模块 GESSM 与自适应双分配损失 MaLoss 融入 YOLO11。C2LMamba 建立跨区域上下文，GESSM 精炼检测头输入，MaLoss 在训练阶段融合稠密与稀疏分配监督。

## Network Architecture

![YOLO11-MGM architecture](figs/network.png)

<details>
<summary>C2LMamba and GESSM</summary>

![C2LMamba](figs/c2lmamba.png)

![GESSM](figs/gessm.png)

</details>

## Installation

实验环境为 NVIDIA GeForce RTX 3090、Python 3.11.10、PyTorch 2.4.0 和 Ultralytics 8.3.85。训练批大小设为 **16**。

本仓库包含修改后的 Ultralytics 源码。请在项目根目录安装依赖并执行脚本，PyTorch 与 torchvision 应按设备的 CUDA 环境安装。

```bash
python -m pip install -r requirements.txt
```

## Datasets

| Dataset | Classes | Training images | Evaluation images | Configuration | Availability |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Railway maintenance depot | 7 | 4,800 | 400 test | data.yaml | Private |
| VisDrone2019 | 10 | 6,471 | 548 validation | data-visdrone.yaml | [Dataset](https://github.com/VisDrone/VisDrone-Dataset) |
| PASCAL VOC2012 | 20 | 5,717 | 5,823 validation | data-voc2012.yaml | [Dataset](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) |

铁路检修库安全着装数据集不公开，训练、验证和测试分别为 4,800、400、400 张。数据按视频片段独立划分，同一片段的连续帧归入同一集合，三个集合的图片互不相同。仓库提供以下空目录，图片和标注需由获得授权的使用者自行准备。

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

图片与 YOLO 检测标注使用相同的文件名主干，例如 `images/example.jpg` 和 `labels/example.txt`。标注每行为 `class_id x_center y_center width height`，坐标和尺寸归一化到 [0, 1]。类别编号从 0 开始，类别顺序见各自 YAML 配置。

公共数据集请从发布方获取并转换为 YOLO 格式。VisDrone 的原始 annotations 和 VOC 的原始 XML 均不能直接作为 YOLO 标签使用。转换后核对标签编号与配置中的类别顺序，将配置内的图片路径改为实际目录的绝对路径即可，无需复制数据到仓库。

铁路数据的类别顺序为 `yellow_hat`、`blue_hat`、`white_hat`、`red_hat`、`red_shirt`、`work_shirt`、`head`。VisDrone 和 VOC 的类别顺序分别见 `data-visdrone.yaml` 和 `data-voc2012.yaml`。

## Training

```bash
python train.py
```

默认训练配置采用 640 × 640 输入、150 轮、**batch=16**、AdamW、初始学习率 0.001、随机种子 0 和 8 个数据加载进程。不加载预训练权重，关闭 AMP，最后 10 轮关闭 Mosaic，以验证集 mAP50-95 选择最优权重。

```bash
python train.py --data data-visdrone.yaml --batch 16
python train.py --data data-voc2012.yaml --batch 16
```

训练时检测类别数根据数据配置调整。输出保存在 `runs/train`，重复训练时目录自动编号。

## Testing

铁路场景使用独立测试集进行评估。VisDrone2019 和 VOC2012 使用各自的验证集评估并报告结果。

```bash
python evaluate.py --split test --weights runs/train/weights/best.pt
python evaluate.py --data data-visdrone.yaml --split val --weights path/to/visdrone-best.pt
python evaluate.py --data data-voc2012.yaml --split val --weights path/to/voc-best.pt
```

## Inference

```bash
python predict.py path/to/image.jpg --weights path/to/best.pt
python predict.py path/to/video.mp4 --weights path/to/best.pt
```

支持图片、图片目录和视频，检测结果保存在 `runs/predict` 或自动编号的目录。

## Performance

各数据集的基线与 YOLO11-MGM 检测结果如下。

| Dataset | Model | mAP50 (%) | mAP50-95 (%) |
| :---: | :---: | :---: | :---: |
| Railway maintenance depot | YOLO11n | 78.6 | 38.6 |
| Railway maintenance depot | **YOLO11-MGM** | **86.1** | **41.4** |
| VisDrone2019 | YOLO11n | 31.8 | 18.3 |
| VisDrone2019 | **YOLO11-MGM** | **35.1** | **20.1** |
| PASCAL VOC2012 | YOLO11n | 57.2 | 38.6 |
| PASCAL VOC2012 | **YOLO11-MGM** | **59.2** | **40.5** |

YOLO11-MGM 的参数量为 3.47 M、计算量为 9.7 GFLOPs。各模型均在统一训练协议下评估，不加载预训练权重。

## Visual Results

![Detection comparison](figs/visual-results.png)

![Feature-response heatmaps](figs/heatmaps.png)

## Model Weights

| Dataset | Checkpoint | mAP50 (%) | mAP50-95 (%) |
| :---: | :---: | :---: | :---: |
| Railway maintenance depot | [last2.pt](weights/railway/last2.pt) | 86.1 | 41.4 |
| VisDrone2019 | [last2.pt](weights/visdrone/last2.pt) | 35.1 | 20.1 |
| PASCAL VOC2012 | [last2.pt](weights/voc2012/last2.pt) | 59.3 | 40.6 |

权重按数据集分别存放，文件名统一为 last2.pt。VOC2012 权重对应选定的检查点，mAP50 与 mAP50-95 分别为 59.264% 和 40.596%，与性能表中 VOC2012 结果相差约 0.1 个百分点。该权重记录的训练参数为 batch=24、使用预训练权重、学习率 0.01，与当前代码的默认训练设置不同。

## Acknowledgments

本项目基于 [Ultralytics](https://github.com/ultralytics/ultralytics) 开发，感谢该开源项目。

## License

本仓库保留 Ultralytics 上游许可声明，并提供 AGPL-3.0 许可证，详见 [LICENSE](LICENSE)。
