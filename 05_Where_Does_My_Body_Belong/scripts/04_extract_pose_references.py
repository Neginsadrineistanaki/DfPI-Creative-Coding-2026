from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from ultralytics import YOLO


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VERIFIED_IMAGES = PROJECT_ROOT / "outputs" / "verified_figure_paintings"
RAW_IMAGES = PROJECT_ROOT / "data" / "figure_paintings"

ANALYSIS_DIR = PROJECT_ROOT / "analysis"
POSE_DATA_DIR = PROJECT_ROOT / "data" / "pose_references"
PREVIEW_DIR = PROJECT_ROOT / "outputs" / "pose_preview"

ANALYSIS_CSV = ANALYSIS_DIR / "pose_references.csv"
POSE_DATA_CSV = POSE_DATA_DIR / "metadata.csv"
SUMMARY_JSON = ANALYSIS_DIR / "pose_summary.json"

MODEL_NAME = "yolo26n-pose.pt"
CONFIDENCE = 0.20
KEYPOINT_CONFIDENCE = 0.25
IMAGE_SIZE = 640
PREVIEW_LIMIT = 12

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


# COCO pose keypoint order used by YOLO Pose
KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def image_files(folder: Path) -> list[Path]:
    """Return all image files inside a folder."""
    if not folder.is_dir():
        return []

    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def choose_input_folder() -> tuple[Path, list[Path]]:
    """
    Prefer YOLO-verified images.
    If that folder is missing, use the original figure-painting catalogue.
    """
    candidates = [
        VERIFIED_IMAGES,
        RAW_IMAGES,
    ]

    for folder in candidates:
        files = image_files(folder)
        if files:
            return folder, files

    raise FileNotFoundError(
        "No figure-painting images were found. "
        "Expected either outputs/verified_figure_paintings "
        "or data/figure_paintings."
    )


def choose_device() -> str:
    """Use Apple Metal when available, otherwise CPU."""
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"


def tensor_to_list(value: Any) -> Any:
    """Convert a PyTorch tensor or NumPy object into normal Python lists."""
    if value is None:
        return None

    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()

    if hasattr(value, "tolist"):
        return value.tolist()

    return value


def compact_json(value: Any) -> str:
    """Store JSON in a compact format inside the CSV."""
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def load_metadata() -> dict[str, dict[str, str]]:
    """
    Load painting metadata if available.
    This allows titles and artist names to travel with pose records.
    """
    metadata_file = (
        PROJECT_ROOT
        / "data"
        / "figure_paintings"
        / "metadata.csv"
    )

    if not metadata_file.is_file():
        return {}

    metadata_by_filename: dict[str, dict[str, str]] = {}

    with metadata_file.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            filename = (
                row.get("filename")
                or row.get("file_name")
                or Path(
                    row.get("path")
                    or row.get("image_path")
                    or ""
                ).name
            )

            if filename:
                metadata_by_filename[filename] = row

    return metadata_by_filename


def save_rows(
    output_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Save extracted pose records as CSV."""
    fieldnames = [
        "pose_id",
        "dataset",
        "filename",
        "image_path",
        "title",
        "artist",
        "source_url",
        "person_index",
        "person_confidence",
        "num_visible_keypoints",
        "bbox_xyxy_json",
        "keypoints_json",
        "keypoint_confidences_json",
        "normalized_keypoints_json",
        "pose_vector_json",
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    field: row.get(field, "")
                    for field in fieldnames
                }
            )


def extract_pose_rows(
    image_path: Path,
    result: Any,
    metadata: dict[str, str],
) -> list[dict[str, Any]]:
    """Convert one YOLO result into one row per detected person."""
    keypoints_object = getattr(
        result,
        "keypoints",
        None,
    )

    if keypoints_object is None:
        return []

    xy_tensor = getattr(
        keypoints_object,
        "xy",
        None,
    )

    if xy_tensor is None:
        return []

    coordinates = tensor_to_list(xy_tensor)

    if not coordinates:
        return []

    confidence_tensor = getattr(
        keypoints_object,
        "conf",
        None,
    )

    keypoint_confidences = tensor_to_list(
        confidence_tensor
    )

    if not keypoint_confidences:
        keypoint_confidences = [
            [1.0 for _ in person_points]
            for person_points in coordinates
        ]

    boxes_object = getattr(
        result,
        "boxes",
        None,
    )

    box_confidences: list[Any] = []
    box_coordinates: list[Any] = []

    if boxes_object is not None:
        box_confidences = (
            tensor_to_list(
                getattr(
                    boxes_object,
                    "conf",
                    None,
                )
            )
            or []
        )

        box_coordinates = (
            tensor_to_list(
                getattr(
                    boxes_object,
                    "xyxy",
                    None,
                )
            )
            or []
        )

    try:
        image_width, image_height = Image.open(
            image_path
        ).size
    except Exception:
        return []

    rows: list[dict[str, Any]] = []

    for person_index, person_points in enumerate(coordinates):
        person_confidences = (
            keypoint_confidences[person_index]
            if person_index < len(keypoint_confidences)
            else [1.0 for _ in person_points]
        )

        normalized_points: list[list[float]] = []
        visible_points: list[tuple[float, float]] = []
        normalized_confidences: list[float] = []

        for point_index, point in enumerate(person_points):
            if (
                isinstance(point, (list, tuple))
                and len(point) >= 2
            ):
                x = float(point[0])
                y = float(point[1])
            else:
                x = 0.0
                y = 0.0

            if person_index < len(keypoint_confidences):
                confidence_values = keypoint_confidences[
                    person_index
                ]
            else:
                confidence_values = []

            if point_index < len(confidence_values):
                point_confidence = float(
                    confidence_values[point_index]
                )
            else:
                point_confidence = 1.0

            x_normalized = x / max(image_width, 1)
            y_normalized = y / max(image_height, 1)

            normalized_points.append(
                [
                    round(x_normalized, 6),
                    round(y_normalized, 6),
                ]
            )

            normalized_confidences.append(
                round(point_confidence, 6)
            )

            if point_confidence >= KEYPOINT_CONFIDENCE:
                visible_points.append(
                    (
                        x_normalized,
                        y_normalized,
                    )
                )

        if not visible_points:
            continue

        center_x = sum(
            point[0]
            for point in visible_points
        ) / len(visible_points)

        center_y = sum(
            point[1]
            for point in visible_points
        ) / len(visible_points)

        scale = max(
            [
                max(
                    abs(x - center_x),
                    abs(y - center_y),
                )
                for x, y in visible_points
            ]
            + [0.000001]
        )

        pose_vector: list[float] = []

        for point_index, point in enumerate(
            normalized_points
        ):
            point_confidence = normalized_confidences[
                point_index
            ]

            if point_confidence < KEYPOINT_CONFIDENCE:
                pose_vector.extend([0.0, 0.0])
                continue

            normalized_x = (
                point[0] - center_x
            ) / scale

            normalized_y = (
                point[1] - center_y
            ) / scale

            pose_vector.extend(
                [
                    round(normalized_x, 6),
                    round(normalized_y, 6),
                ]
            )

        if person_index < len(box_confidences):
            person_confidence = round(
                float(box_confidences[person_index]),
                6,
            )
        else:
            person_confidence = 0.0

        if person_index < len(box_coordinates):
            bounding_box = [
                round(float(value), 4)
                for value in box_coordinates[person_index]
            ]
        else:
            bounding_box = []

        title = (
            metadata.get("title")
            or metadata.get("object_name")
            or metadata.get("name")
            or ""
        )

        artist = (
            metadata.get("artist")
            or metadata.get("artist_display")
            or ""
        )

        source_url = (
            metadata.get("source_url")
            or metadata.get("object_url")
            or metadata.get("url")
            or ""
        )

        rows.append(
            {
                "dataset": "figure_paintings",
                "filename": image_path.name,
                "image_path": str(image_path),
                "title": title,
                "artist": artist,
                "source_url": source_url,
                "person_index": person_index,
                "person_confidence": person_confidence,
                "num_visible_keypoints": len(
                    visible_points
                ),
                "bbox_xyxy_json": compact_json(
                    bounding_box
                ),
                "keypoints_json": compact_json(
                    person_points
                ),
                "keypoint_confidences_json": compact_json(
                    normalized_confidences
                ),
                "normalized_keypoints_json": compact_json(
                    normalized_points
                ),
                "pose_vector_json": compact_json(
                    pose_vector
                ),
            }
        )

    return rows


# --------------------------------------------------
# Main process
# --------------------------------------------------

def main() -> None:
    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    POSE_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_folder, images = choose_input_folder()
    metadata_by_filename = load_metadata()

    print("Starting pose extraction...")
    print(f"Input folder: {input_folder}")
    print(f"Images found: {len(images)}")
    print(f"Loading model: {MODEL_NAME}")

    model = YOLO(MODEL_NAME)

    active_device = choose_device()

    print(f"Device: {active_device}")
    print("The first run may download the pose model.")
    print()

    all_rows: list[dict[str, Any]] = []
    images_with_pose = 0
    preview_count = 0

    for image_number, image_path in enumerate(
        images,
        start=1,
    ):
        try:
            try:
                predictions = model.predict(
                    source=str(image_path),
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    device=active_device,
                    verbose=False,
                )
            except Exception as error:
                if active_device != "cpu":
                    print(
                        "MPS failed for this model. "
                        "Continuing on CPU..."
                    )

                    active_device = "cpu"

                    predictions = model.predict(
                        source=str(image_path),
                        conf=CONFIDENCE,
                        imgsz=IMAGE_SIZE,
                        device=active_device,
                        verbose=False,
                    )
                else:
                    raise error

            result = predictions[0]

            metadata = metadata_by_filename.get(
                image_path.name,
                {},
            )

            rows = extract_pose_rows(
                image_path=image_path,
                result=result,
                metadata=metadata,
            )

            if rows:
                images_with_pose += 1

                for row in rows:
                    row["pose_id"] = (
                        f"pose_{len(all_rows) + 1:05d}"
                    )

                all_rows.extend(rows)

                if preview_count < PREVIEW_LIMIT:
                    try:
                        annotated_image = result.plot()

                        preview_path = (
                            PREVIEW_DIR
                            / (
                                f"{image_number:04d}_"
                                f"{image_path.stem}.jpg"
                            )
                        )

                        Image.fromarray(
                            annotated_image[:, :, ::-1]
                        ).save(preview_path)

                        preview_count += 1
                    except Exception as preview_error:
                        print(
                            "Preview failed for "
                            f"{image_path.name}: "
                            f"{preview_error}"
                        )

        except Exception as error:
            print(
                f"Skipped {image_path.name}: {error}"
            )

        if (
            image_number % 10 == 0
            or image_number == len(images)
        ):
            print(
                f"{image_number}/{len(images)} analysed | "
                f"pose references: {len(all_rows)}"
            )

    summary = {
        "model": MODEL_NAME,
        "input_folder": str(input_folder),
        "images_found": len(images),
        "images_with_pose": images_with_pose,
        "pose_references": len(all_rows),
        "device_used": active_device,
        "confidence": CONFIDENCE,
        "keypoint_confidence": KEYPOINT_CONFIDENCE,
        "keypoint_names": KEYPOINT_NAMES,
        "csv_path": str(ANALYSIS_CSV),
        "pose_data_csv_path": str(POSE_DATA_CSV),
        "preview_folder": str(PREVIEW_DIR),
    }

    save_rows(
        ANALYSIS_CSV,
        all_rows,
    )

    save_rows(
        POSE_DATA_CSV,
        all_rows,
    )

    SUMMARY_JSON.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("Pose extraction finished.")
    print(f"Images analysed: {len(images)}")
    print(f"Images with pose: {images_with_pose}")
    print(f"Total pose references: {len(all_rows)}")
    print()
    print(f"CSV saved in: {ANALYSIS_CSV}")
    print(f"Pose catalogue saved in: {POSE_DATA_CSV}")
    print(f"Summary saved in: {SUMMARY_JSON}")
    print(f"Previews saved in: {PREVIEW_DIR}")


if __name__ == "__main__":
    main()