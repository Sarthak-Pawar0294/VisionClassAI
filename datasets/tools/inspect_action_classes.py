from pathlib import Path

from PIL import Image, ImageDraw


DATASET_ROOT = (
    Path(__file__).resolve().parents[1]
    / "extracted"
    / "action_detection.v1i.yolov11"
)
TARGET_CLASSES = ("2", "4", "5")
MAX_IMAGES_PER_CLASS = 5


def main() -> None:
    train_root = DATASET_ROOT / "train"
    labels_root = train_root / "labels"
    images_root = train_root / "images"
    if not labels_root.is_dir() or not images_root.is_dir():
        raise FileNotFoundError(
            f"Extract the Action Detection dataset under {DATASET_ROOT} first."
        )

    output_root = DATASET_ROOT / "action_class_isolated"
    output_root.mkdir(exist_ok=True)

    for target in TARGET_CLASSES:
        count = 0

        for label_file in sorted(labels_root.glob("*.txt")):
            lines = label_file.read_text(encoding="utf-8").splitlines()
            if not any(
                line.split()[0] == target
                for line in lines
                if line.strip()
            ):
                continue

            image_path = images_root / f"{label_file.stem}.jpg"
            if not image_path.is_file():
                continue

            image = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(image)
            width, height = image.size

            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    continue

                class_id, xc, yc, box_width, box_height = map(float, parts)
                if str(int(class_id)) != target:
                    continue

                x1 = int((xc - box_width / 2) * width)
                y1 = int((yc - box_height / 2) * height)
                x2 = int((xc + box_width / 2) * width)
                y2 = int((yc + box_height / 2) * height)
                draw.rectangle((x1, y1, x2, y2), outline="red", width=5)
                draw.text((x1, max(0, y1 - 25)), f"ID {target}", fill="red")

            image.save(output_root / f"ID_{target}_{label_file.stem}.jpg")
            count += 1
            if count >= MAX_IMAGES_PER_CLASS:
                break

        print(f"ID {target}: saved {count} isolated samples")

    print(f"\nOutput: {output_root}")


if __name__ == "__main__":
    main()
