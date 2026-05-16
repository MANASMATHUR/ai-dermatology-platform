"""Convert the ACNE04 Pascal VOC acne dataset to YOLO detection format."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ai.config.model_paths import repo_root  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class VocObject:
    class_name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class VocRecord:
    xml_path: Path
    image_path: Path
    filename: str
    width: int
    height: int
    objects: tuple[VocObject, ...]


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def _text(parent: ET.Element, name: str) -> str:
    child = parent.find(name)
    return "" if child is None or child.text is None else child.text.strip()


def _parse_float(parent: ET.Element, name: str) -> float:
    raw = _text(parent, name)
    if not raw:
        raise ValueError(f"missing {name}")
    return float(raw)


def parse_voc_xml(xml_path: Path, image_dir: Path) -> VocRecord:
    root = ET.parse(xml_path).getroot()
    filename = _text(root, "filename")
    if not filename:
        raise ValueError("missing filename")
    size = root.find("size")
    if size is None:
        raise ValueError("missing size")
    width = int(float(_text(size, "width")))
    height = int(float(_text(size, "height")))
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")

    image_path = image_dir / filename
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found for XML filename: {filename}")
    if image_path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"unsupported image suffix: {image_path.suffix}")

    objects: list[VocObject] = []
    for obj in root.findall("object"):
        class_name = _text(obj, "name")
        box = obj.find("bndbox")
        if not class_name or box is None:
            raise ValueError("object missing class name or bndbox")
        objects.append(
            VocObject(
                class_name=class_name,
                xmin=_parse_float(box, "xmin"),
                ymin=_parse_float(box, "ymin"),
                xmax=_parse_float(box, "xmax"),
                ymax=_parse_float(box, "ymax"),
            )
        )
    if not objects:
        raise ValueError("XML contains no objects")
    return VocRecord(xml_path=xml_path, image_path=image_path, filename=filename, width=width, height=height, objects=tuple(objects))


def voc_to_yolo(record: VocRecord, class_to_id: dict[str, int]) -> list[str]:
    rows: list[str] = []
    for obj in record.objects:
        if obj.class_name not in class_to_id:
            raise ValueError(f"unknown class: {obj.class_name}")
        if obj.xmax <= obj.xmin or obj.ymax <= obj.ymin:
            raise ValueError(f"invalid box in {record.xml_path.name}: {obj}")
        if obj.xmin < 0 or obj.ymin < 0 or obj.xmax > record.width or obj.ymax > record.height:
            raise ValueError(f"box outside image bounds in {record.xml_path.name}: {obj}")
        x_center = ((obj.xmin + obj.xmax) / 2.0) / record.width
        y_center = ((obj.ymin + obj.ymax) / 2.0) / record.height
        box_width = (obj.xmax - obj.xmin) / record.width
        box_height = (obj.ymax - obj.ymin) / record.height
        values = (x_center, y_center, box_width, box_height)
        if any(value < 0.0 or value > 1.0 for value in values) or box_width <= 0.0 or box_height <= 0.0:
            raise ValueError(f"normalized YOLO box invalid in {record.xml_path.name}: {values}")
        rows.append(
            f"{class_to_id[obj.class_name]} "
            f"{x_center:.8f} {y_center:.8f} {box_width:.8f} {box_height:.8f}"
        )
    return rows


def _relative_symlink(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    rel_source = Path(os.path.relpath(source, target.parent))
    target.symlink_to(rel_source)


def _split_records(records: list[VocRecord], seed: int) -> dict[str, list[VocRecord]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    test_count = round(total * 0.10)
    valid_count = round(total * 0.10)
    train_count = total - valid_count - test_count
    return {
        "train": sorted(shuffled[:train_count], key=lambda item: item.filename),
        "valid": sorted(shuffled[train_count : train_count + valid_count], key=lambda item: item.filename),
        "test": sorted(shuffled[train_count + valid_count :], key=lambda item: item.filename),
    }


def _write_data_yaml(output_root: Path, classes: list[str]) -> None:
    names = ", ".join(f"'{name}'" for name in classes)
    payload = (
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(classes)}\n"
        f"names: [{names}]\n"
    )
    (output_root / "data.yaml").write_text(payload, encoding="utf-8")


def _validate_label_file(path: Path, class_count: int) -> int:
    rows = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty label: {path}")
    for row in rows:
        parts = row.split()
        if len(parts) != 5:
            raise ValueError(f"invalid YOLO row field count: {path}: {row}")
        class_id = int(parts[0])
        if class_id < 0 or class_id >= class_count:
            raise ValueError(f"class id out of range: {path}: {row}")
        values = [float(part) for part in parts[1:]]
        if any(value < 0.0 or value > 1.0 for value in values):
            raise ValueError(f"normalized value out of range: {path}: {row}")
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError(f"non-positive width/height: {path}: {row}")
    return len(rows)


def convert_dataset(source_root: Path, output_root: Path, seed: int) -> dict[str, Any]:
    image_dir = source_root / "ACNE04" / "raw_original" / "Classification" / "JPEGImages"
    annotation_dir = source_root / "ACNE04" / "raw_original" / "Detection" / "VOC2007" / "Annotations"
    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError("Expected ACNE04 VOC image and annotation directories were not found")

    xml_paths = sorted(annotation_dir.glob("*.xml"))
    image_paths = sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    image_names = {path.name for path in image_paths}
    records: list[VocRecord] = []
    skipped: list[dict[str, str]] = []
    filename_mismatches: list[str] = []
    classes: set[str] = set()
    converted_boxes = 0

    for xml_path in xml_paths:
        try:
            record = parse_voc_xml(xml_path, image_dir)
            if record.filename != f"{xml_path.stem}{record.image_path.suffix}":
                filename_mismatches.append(xml_path.name)
            for obj in record.objects:
                classes.add(obj.class_name)
            records.append(record)
        except Exception as exc:
            skipped.append({"xml": xml_path.name, "reason": str(exc)})

    xml_filenames = {record.filename for record in records}
    missing_xml_for_images = sorted(image_names - xml_filenames)
    missing_image_for_xml = sorted(xml_filenames - image_names)
    class_names = sorted(classes)
    class_to_id = {name: index for index, name in enumerate(class_names)}

    splits = _split_records(records, seed)
    for split in ("train", "valid", "test"):
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)

    for split, split_records in splits.items():
        image_out_dir = output_root / split / "images"
        label_out_dir = output_root / split / "labels"
        for record in split_records:
            try:
                label_rows = voc_to_yolo(record, class_to_id)
            except Exception as exc:
                skipped.append({"xml": record.xml_path.name, "reason": str(exc)})
                continue
            target_image = image_out_dir / record.filename
            target_label = label_out_dir / f"{Path(record.filename).stem}.txt"
            _relative_symlink(record.image_path, target_image)
            target_label.write_text("\n".join(label_rows) + "\n", encoding="utf-8")
            converted_boxes += len(label_rows)

    _write_data_yaml(output_root, class_names)

    validation_errors: list[str] = []
    label_count = 0
    image_count = 0
    split_counts: dict[str, dict[str, int]] = {}
    for split in ("train", "valid", "test"):
        images = sorted((output_root / split / "images").iterdir())
        labels = sorted((output_root / split / "labels").glob("*.txt"))
        split_counts[split] = {"images": len(images), "labels": len(labels)}
        image_count += len(images)
        label_count += len(labels)
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        for stem in sorted(image_stems ^ label_stems):
            validation_errors.append(f"{split}: image/label stem mismatch: {stem}")
        for label_path in labels:
            try:
                _validate_label_file(label_path, len(class_names))
            except Exception as exc:
                validation_errors.append(str(exc))

    status = "validated" if not skipped and not missing_xml_for_images and not missing_image_for_xml and not validation_errors else "completed_with_skips"
    summary = {
        "status": status,
        "source_root": str(source_root.relative_to(repo_root())),
        "output_root": str(output_root.relative_to(repo_root())),
        "source_xml_count": len(xml_paths),
        "source_image_count": len(image_paths),
        "converted_image_count": image_count,
        "converted_label_count": label_count,
        "converted_box_count": converted_boxes,
        "classes": class_names,
        "filename_mismatches": filename_mismatches,
        "missing_xml_for_images": missing_xml_for_images,
        "missing_image_for_xml": missing_image_for_xml,
        "skipped_files": skipped,
        "split_counts": split_counts,
        "validation_errors": validation_errors,
    }
    (output_root / "conversion_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if status != "validated":
        raise RuntimeError(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default="datasets/extracted/acne")
    parser.add_argument("--output-root", default="datasets/processed/acne_yolo_from_voc")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = convert_dataset(_resolve(args.source_root), _resolve(args.output_root), args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
