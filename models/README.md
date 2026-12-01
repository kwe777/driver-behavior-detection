# 模型权重

主程序默认读取本目录下的 `driver_behavior.pt`。原项目使用的权重来自 `runs/detect/driver_behavior_v2/weights/best.pt`，该次训练记录的基础模型为 YOLOv10n。

如有原项目，可复制该权重并重命名为 `driver_behavior.pt`。也可以使用 `app.py --weights <路径>` 指定用相同三类标签训练的权重。请只加载可信的模型文件。权重文件由本地提供，发布授权及上游许可条款见项目 README。
