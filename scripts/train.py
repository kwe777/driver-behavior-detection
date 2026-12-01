import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "driver_behaviors.yaml"


def main():
    parser = argparse.ArgumentParser(description="训练驾驶员行为检测模型")
    parser.add_argument("--model", default="yolov10n.pt", help="基础模型名称或本地权重路径")
    parser.add_argument("--device", default="cpu", help="cpu 或 CUDA 设备编号")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    for split in ("train", "valid", "test"):
        for folder in ("images", "labels"):
            directory = DATA.parent / split / folder
            if not directory.is_dir() or not any(directory.iterdir()):
                parser.error(f"缺少数据目录或目录为空：{directory}，请查看 data/README.md")

    from ultralytics import YOLO

    YOLO(args.model, task="detect").train(
        data=str(DATA),
        project=str(ROOT / "runs"),
        name="driver_behavior",
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        seed=42,
    )


if __name__ == "__main__":
    main()
