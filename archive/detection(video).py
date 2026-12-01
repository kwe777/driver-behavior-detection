# coding:utf-8
from ultralytics import YOLO
import cv2
import os


def video_detection():
    model_path = 'runs/detect/driver_behavior_v2/weights/best.pt'
    video_path = "test(image)/video.mp4"  # 注意路径正确性
    output_path = "test_results/output_video.mp4"

    try:
        # 初始化模型
        model = YOLO(model_path)

        # 检查输入文件是否存在
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError("无法打开视频文件，请检查文件格式是否正确")

        # 获取视频参数
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 创建输出目录
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 使用更兼容的编码器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 修改为MPEG-4编码
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"开始处理视频: {video_path}")

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 调整推理尺寸提升性能
            resized_frame = cv2.resize(frame, (640, 360))  # 保持16:9比例

            # 执行检测（添加性能参数）
            results = model(
                resized_frame,
                imgsz=640,
                conf=0.5,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )

            # 还原到原始尺寸
            detected_frame = cv2.resize(results[0].plot(), (width, height))

            # 写入视频
            out.write(detected_frame)

            # 进度显示
            frame_count += 1
            if frame_count % 50 == 0:
                print(f"进度: {frame_count}帧 | 耗时: {frame_count / fps:.1f}秒")

        print(f"视频处理完成: {output_path}")

    except Exception as e:
        print(f"错误: {str(e)}")
    finally:
        cap.release() if 'cap' in locals() else None
        out.release() if 'out' in locals() else None


if __name__ == '__main__':
    # 检查CUDA可用性
    import torch

    print(f"CUDA可用: {torch.cuda.is_available()}")
    video_detection()
