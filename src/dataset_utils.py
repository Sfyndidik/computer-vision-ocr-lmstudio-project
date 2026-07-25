from pathlib import Path

DEFAULT_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def load_classes(classes_file: Path):
    if classes_file.exists():
        classes = [
            line.strip()
            for line in classes_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if classes:
            return classes
    return DEFAULT_CLASSES

def read_yolo_label(label_path: Path, classes):
    objects = []
    if not label_path.exists():
        return ""

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue

        try:
            class_id = int(parts[0])
            x_center = float(parts[1])
        except ValueError:
            continue

        if 0 <= class_id < len(classes):
            objects.append((x_center, classes[class_id]))

    objects.sort(key=lambda item: item[0])
    return "".join(char for _, char in objects)

def get_test_pairs(dataset_dir: Path):
    image_dir = dataset_dir / "images" / "test"
    label_dir = dataset_dir / "labels" / "test"
    classes_file = dataset_dir / "classes.names"

    classes = load_classes(classes_file)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    pairs = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in extensions:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        ground_truth = read_yolo_label(label_path, classes)
        pairs.append((image_path, ground_truth))

    return pairs
