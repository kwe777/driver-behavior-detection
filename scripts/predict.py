import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="给本机图片、视频或图片目录添加检测框")
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "driver_behavior.pt")
    args = parser.parse_args()

    if not args.weights.is_file():
        parser.error(f"未找到模型权重：{args.weights}，请查看 models/README.md")
    if not args.source.exists():
        parser.error(f"未找到输入：{args.source}")

    from ultralytics import YOLO

    predictions = YOLO(args.weights, task="detect").predict(
        source=str(args.source),
        save=True,
        stream=True,
        project=str(ROOT / "results"),
        name="predict",
    )
    for _ in predictions:
        pass


if __name__ == "__main__":
    main()
