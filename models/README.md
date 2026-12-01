# 模型权重

主程序默认读取本目录下的 `driver_behavior.pt`。从 [v0.1.0 发布页](https://github.com/kwe777/driver-behavior-detection/releases/tag/v0.1.0) 下载 `weights-samples-experiments-v0.1.0.zip` 并解压到源码仓库根目录即可放置权重。

默认权重来自原项目的 `runs/detect/driver_behavior_v2/weights/best.pt`，该次训练记录中的基础模型为 YOLOv10n。资源包也保留了其他历史训练权重和原项目保留的预训练权重。可用 `app.py --weights <路径>` 指定用相同三类标签训练的权重。请只加载可信的模型文件。
