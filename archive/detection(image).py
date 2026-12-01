#coding:utf-8
from ultralytics import YOLO
import cv2

path = 'runs/detect/driver_behavior_v2/weights/best.pt'
img_path = "test(image)/3.jpg"

model = YOLO(path, task='detect')
results = model(img_path)

# 保存结果图片
output_path = "test_results/output.jpg"
cv2.imwrite(output_path, results[0].plot())
print(f"结果已保存至：{output_path}")

# 或者使用Matplotlib显示
from matplotlib import pyplot as plt
res = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
plt.imshow(res)
plt.axis('off')
plt.show()
