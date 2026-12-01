import os
from ultralytics import YOLO
import matplotlib.pyplot as plt
import pandas as pd

# 设置随机种子（确保可重复性）
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)


def train_yolov8():
    # 初始化模型（使用预训练权重）
    model = YOLO('G:/Driver behaviors/models/yolov10/yolov10n.pt')
    # 训练参数配置
    train_args = {
        'data': 'G:/Driver behaviors/data/data.yaml',  # 替换为你的数据配置文件路径
        'epochs': 100,
        'batch': 16,
        'imgsz': 640,
        'name': 'driver_behavior_v3',  # 实验名称
        'seed': SEED,
        'patience': 20,  # 早停轮数
        'save': True,  # 保存检查点
        # 'save_period': 10,  # 每10个epoch保存一次
        'exist_ok': True,  # 允许覆盖已有实验
        'device': 0,  # 使用GPU 0
        'workers': 8,  # 数据加载线程数
        'optimizer': 'AdamW',  # 优化器选择
        'lr0': 0.001,  # 初始学习率
        'cos_lr': True,  # 启用余弦退火学习率
        'label_smoothing': 0.1,  # 标签平滑
        'verbose': True  # 显示详细输出
    }

    # 启动训练
    results = model.train(**train_args)

    return model, results


def save_metrics(results, save_dir='results'):
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    # 转换指标为DataFrame
    metrics = pd.DataFrame(results.results_dict, index=[0])  # 添加 index=[0]

    # 保存原始指标CSV
    metrics_csv = os.path.join(save_dir, 'training_metrics.csv')
    metrics.to_csv(metrics_csv, index=False)

    # 可视化训练曲线
    plt.figure(figsize=(15, 10))

    # 损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(metrics['train/box_loss'], label='Train Box Loss')
    plt.plot(metrics['val/box_loss'], label='Val Box Loss')
    plt.title('Bounding Box Loss')
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(metrics['train/cls_loss'], label='Train Cls Loss')
    plt.plot(metrics['val/cls_loss'], label='Val Cls Loss')
    plt.title('Classification Loss')
    plt.legend()

    # 精度指标
    plt.subplot(2, 2, 3)
    plt.plot(metrics['metrics/precision(B)'], label='Precision')
    plt.plot(metrics['metrics/recall(B)'], label='Recall')
    plt.title('Precision & Recall')
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(metrics['metrics/mAP50(B)'], label='mAP@50')
    plt.plot(metrics['metrics/mAP50-95(B)'], label='mAP@50-95')
    plt.title('mAP Metrics')
    plt.legend()

    # 保存可视化结果
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_metrics.png'))
    plt.close()

    print(f"指标已保存至 {os.path.abspath(save_dir)}")


def main():
    # 执行训练
    trained_model, training_results = train_yolov8()

    # 保存评估指标
    save_metrics(training_results)

    # 导出完整模型（包含优化器状态）
    trained_model.save('driver_behavior_final.pt')

    # 验证集评估
    val_results = trained_model.val()
    print("\n验证集评估结果：")
    print(f"mAP50-95: {val_results.box.map:.4f}")
    print(f"mAP50: {val_results.box.map50:.4f}")
    print(f"精确率: {val_results.box.precision:.4f}")
    print(f"召回率: {val_results.box.recall:.4f}")

    # 保存验证结果
    with open('results/validation_metrics.txt', 'w') as f:
        f.write(f"mAP50-95: {val_results.box.map:.4f}\n")
        f.write(f"mAP50: {val_results.box.map50:.4f}\n")
        f.write(f"精确率: {val_results.box.precision:.4f}\n")
        f.write(f"召回率: {val_results.box.recall:.4f}\n")


if __name__ == "__main__":
    main()
