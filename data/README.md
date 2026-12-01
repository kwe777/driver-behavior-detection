# 数据集

在 [Roboflow Universe 上的 Driver behaviors v10](https://universe.roboflow.com/jui/driver-behaviors/dataset/10) 下载 YOLO 格式数据。数据集由 Jui 发布，页面标明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。将导出的 `train`、`valid` 和 `test` 各目录放在此处，保留各自的 `images` 和 `labels` 子目录，并使用本仓库的 `driver_behaviors.yaml`。该配置将三个分组分别指向对应的图像目录。

| 分组 | 图片数 |
| --- | ---: |
| train | 5,966 |
| valid | 2,393 |
| test | 1,542 |
