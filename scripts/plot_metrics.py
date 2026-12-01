from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# 设置全局绘图参数
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',  # 支持中文的字体
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'grid.color': '#DDDDDD',
    'grid.linestyle': '--',
    'grid.alpha': 0.6
})

# 创建自定义样式代替seaborn
plt.style.use('ggplot')  # 使用内置的ggplot样式

PROJECT_DIR = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_DIR / 'experiments' / 'metrics'
OUTPUT_DIR = PROJECT_DIR / 'results'

# 读取数据文件
df1 = pd.read_csv(METRICS_DIR / 'results1.csv')
df2 = pd.read_csv(METRICS_DIR / 'results2.csv')
df3 = pd.read_csv(METRICS_DIR / 'results3.csv')

# 配置绘图参数
exclude_columns = ['epoch', 'time', 'lr/pg0', 'lr/pg1', 'lr/pg2']
plot_columns = [col for col in df1.columns if col not in exclude_columns]

# 创建画布布局
ncols = 3
nrows = (len(plot_columns) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(20, 6 * nrows), facecolor='white')
axes = axes.flatten()

# 定义模型样式配置
model_styles = {
    'YOLOv5': {'color': '#1F77B4', 'ls': '-', 'marker': 'o', 'markevery': 3},
    'YOLOv8': {'color': '#FF7F0E', 'ls': '--', 'marker': 'D', 'markevery': 4},
    'YOLOv10': {'color': '#2CA02C', 'ls': '-.', 'marker': 's', 'markevery': 5}
}

# 绘制每个指标图表
for idx, metric in enumerate(plot_columns):
    ax = axes[idx]

    # 绘制三条模型曲线
    for df, model in zip([df1, df2, df3], model_styles.keys()):
        style = model_styles[model]
        ax.plot(df['epoch'], df[metric],
                label=model,
                linewidth=1.8,
                alpha=0.9,
                **style)

    # 设置图表元素
    ax.set_xlabel("Epoch", labelpad=10)
    ax.set_ylabel(metric, labelpad=10)
    ax.set_title(f"{metric} Comparison", pad=15)
    ax.set_xticks(range(0, int(df1['epoch'].max()) + 1, 5))

    # 添加半透明图例框
    ax.legend(loc='upper center',
              bbox_to_anchor=(0.5, -0.15),
              ncol=3,
              framealpha=0.8,
              edgecolor='gray')

# 隐藏多余子图
for j in range(len(plot_columns), len(axes)):
    fig.delaxes(axes[j])

# 优化布局并保存
plt.tight_layout(pad=3.0)
OUTPUT_DIR.mkdir(exist_ok=True)
plt.savefig(OUTPUT_DIR / 'yolo_performance_comparison.png',
            dpi=300,
            bbox_inches='tight',
            facecolor='white')
plt.close()
