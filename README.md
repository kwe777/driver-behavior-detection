# 驾驶员行为检测

使用 PyQt5、OpenCV 和 Ultralytics YOLO 的 Windows 桌面程序。支持图片、视频和摄像头输入，可显示检测框、提示行为状态并保存结果。模型检测香烟（`cigarette`）、手机（`phone`）和安全带（`seatbelt`）。

## 界面预览

![驾驶员状态检测界面：左侧为输入与识别控件，右侧在驾驶画面中标出香烟的位置](docs/driver-detection-preview.png)

图中蓝框标出了模型检测到的香烟，标签显示置信度为 0.50，画面下方同步显示吸烟警告。

## 下载模型与数据

从 [v0.1.0 发布页](https://github.com/kwe777/driver-behavior-detection/releases/tag/v0.1.0) 下载所需文件：

| 文件 | 用法 |
| --- | --- |
| `weights-samples-experiments-v0.1.0.zip` | 解压到源码仓库根目录，导入模型、样例、图标和历史实验产物 |
| 四个 `driver-behaviors-dataset-v10-*.zip`（`train-1`、`train-2`、`valid`、`test`） | 全部解压到源码仓库根目录，得到完整数据和标注 |
| `SHA256SUMS.txt` | 用于校验下载文件 |

将资源包解压到仓库根目录，再按下文创建 Python 环境。仓库提供 `requirements-windows-cpu.lock.txt`，记录发布时使用的完整 Windows CPU 依赖版本。

## 安装

使用 64 位 Windows 和 Python 3.12。从仓库根目录执行以下命令，安装 CPU 版 PyTorch 和项目依赖。

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

将可信的自定义权重放到 `models/driver_behavior.pt`。已有原项目权重时可直接复制，具体路径见 [权重说明](models/README.md)。如果没有权重，可以按下文训练并将生成的 `best.pt` 放到该位置。

## 运行

在 VS Code 中打开仓库根目录并安装推荐扩展。按 **F5** 启动“驾驶员行为检测”。使用编辑器右上角的 **▶ 运行 Python 文件** 时，通过命令面板的 **Python: 选择解释器** 选中 `.venv\Scripts\python.exe`。

也可以在 PowerShell 中运行：

```powershell
& ".\.venv\Scripts\python.exe" .\app.py
```

点击“加载图片”或“加载视频”，选择本机文件，然后点击“开始识别”。点击“保存结果”会将当前检测画面保存到 `results/`。命令行也可用 `--weights` 指定权重：

```powershell
& ".\.venv\Scripts\python.exe" .\app.py --weights "D:\models\my-driver-model.pt"
```

## 训练与批量推理

按 [数据集说明](data/README.md) 准备训练、验证和测试数据。训练默认使用 YOLOv10n、CPU 和 100 个 epoch。可按硬件情况用 `--device 0` 选择 CUDA GPU，用 `--epochs` 和 `--batch` 调整训练参数。首次使用基础模型时，Ultralytics 会下载对应的预训练权重。

```powershell
& ".\.venv\Scripts\python.exe" .\scripts\train.py
& ".\.venv\Scripts\python.exe" .\scripts\predict.py "path\to\sample.jpg"
& ".\.venv\Scripts\python.exe" .\scripts\plot_metrics.py
```

训练输出在 `runs/`。批量推理可接收图片、视频或图片目录，输出在 `results/`。绘图脚本使用历史 CSV；历史数据分组的限制见 [实验说明](experiments/README.md)。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `app.py` | 桌面程序入口 |
| `scripts/` | 训练、批量推理和历史指标绘图 |
| `data/`、`models/` | 数据配置和权重说明 |
| `experiments/` | 历史训练记录 |
| `assets/`、`samples/` | 本地界面图标和测试素材 |
| `archive/` | 原项目的早期脚本 |

## 来源和许可

本项目源码按 [AGPL-3.0](LICENSE) 发布。Python 和第三方依赖沿用各自的上游许可。项目依赖 [Ultralytics YOLO](https://www.ultralytics.com/license)，权重所用的训练配置、数据来源和初始权重见 [实验说明](experiments/README.md) 与 [模型说明](models/README.md)。

数据集来自 Jui 的 [Driver behaviors v10](https://universe.roboflow.com/jui/driver-behaviors/dataset/10)，发布页标明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。数据包保留原始导出署名，附带适配本仓库的相对路径配置。数据集和第三方资源适用各自的许可。
