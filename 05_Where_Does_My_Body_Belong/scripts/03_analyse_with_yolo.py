from pathlib import Path
import csv
import json
import shutil

import torch
from PIL import Image
from ultralytics import YOLO


# -----------------------------
# Project paths
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANALYSIS_DIR = PROJECT_ROOT / "analysis"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

ANALYSIS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DATASETS = {
    "figure_paintings": (
        PROJECT_ROOT
        / "data"
        / "figure_paintings"
    ),
    "human_absent_paintings": (
        PROJECT_ROOT
        / "data"
        / "human_absent_paintings"
    ),
}

VERIFIED_FIGURE_DIR = (
    OUTPUTS_DIR
    / "verified_figure_paintings"
)

VERIFIED_ABSENT_DIR = (
    OUTPUTS_DIR
    / "verified_human_absent_paintings"
)

PREVIEW_DIR = (
    OUTPUTS_DIR
    / "yolo_preview"
)

CSV_OUTPUT = (
    ANALYSIS_DIR
    / "yolo_detections.csv"
)

JSON_OUTPUT = (
    ANALYSIS_DIR
    / "yolo_summary.json"
)

for folder in [
    VERIFIED_FIGURE_DIR,
    VERIFIED_ABSENT_DIR,
    PREVIEW_DIR,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# -----------------------------
# YOLO settings
# -----------------------------

MODEL_NAME = "yolo26n.pt"
CONFIDENCE = 0.25
IMAGE_SIZE = 640
PREVIEW_LIMIT_PER_DATASET = 12

if torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


# -----------------------------
# Helper functions
# -----------------------------

def get_image_files(folder):
    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    return sorted(
        [
            path
            for path in folder.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in extensions
            )
        ]
    )


def get_label(model, class_id):
    class_id = int(class_id)

    if isinstance(model.names, dict):
        return model.names.get(
            class_id,
            str(class_id),
        )

    return model.names[class_id]


def run_prediction(model, image_path, device):
    try:
        result = model.predict(
            source=str(image_path),
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=device,
            verbose=False,
        )[0]

        return result, device

    except Exception as error:
        if device != "cpu":
            print(
                "MPS failed for this image. "
                "Retrying on CPU..."
            )

            result = model.predict(
                source=str(image_path),
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                device="cpu",
                verbose=False,
            )[0]

            return result, "cpu"

        raise error


def analyse_result(model, result):
    detected_classes = []
    detected_confidences = []

    if (
        result.boxes is not None
        and result.boxes.cls is not None
    ):
        detected_classes = (
            result.boxes.cls
            .detach()
            .cpu()
            .tolist()
        )

        detected_confidences = (
            result.boxes.conf
            .detach()
            .cpu()
            .tolist()
        )

    detected_labels = [
        get_label(model, class_id)
        for class_id in detected_classes
    ]

    person_confidences = [
        confidence
        for class_id, confidence
        in zip(
            detected_classes,
            detected_confidences,
        )
        if int(class_id) == 0
    ]

    person_count = len(person_confidences)

    if person_confidences:
        max_person_confidence = max(
            person_confidences
        )
    else:
        max_person_confidence = 0.0

    return {
        "people_count": person_count,
        "max_person_confidence": round(
            max_person_confidence,
            4,
        ),
        "detected_labels": "; ".join(
            detected_labels
        ),
    }


def save_preview(result, path):
    annotated_image = result.plot()

    # YOLO returns BGR; PIL expects RGB.
    annotated_image = annotated_image[:, :, ::-1]

    Image.fromarray(
        annotated_image
    ).save(path)


def copy_verified_image(
    image_path,
    destination_folder,
):
    destination = (
        destination_folder
        / image_path.name
    )

    shutil.copy2(
        image_path,
        destination,
    )


# -----------------------------
# Main analysis
# -----------------------------

def analyse_datasets():
    print()
    print("Loading YOLO model...")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print()

    model = YOLO(MODEL_NAME)

    all_rows = []
    summary = {}

    preview_counts = {
        dataset_name: 0
        for dataset_name in DATASETS
    }

    current_device = DEVICE

    for dataset_name, dataset_folder in DATASETS.items():
        image_files = get_image_files(
            dataset_folder
        )

        total = len(image_files)
        with_people = 0
        without_people = 0
        selected_count = 0
        failed_count = 0

        print()
        print(
            f"Analysing dataset: {dataset_name}"
        )
        print(
            f"Images found: {total}"
        )

        for index, image_path in enumerate(
            image_files,
            start=1,
        ):
            try:
                result, current_device = (
                    run_prediction(
                        model,
                        image_path,
                        current_device,
                    )
                )

                detection = analyse_result(
                    model,
                    result,
                )

                people_count = detection[
                    "people_count"
                ]

                if people_count > 0:
                    with_people += 1
                else:
                    without_people += 1

                if dataset_name == "figure_paintings":
                    selected = people_count > 0
                    destination_folder = (
                        VERIFIED_FIGURE_DIR
                    )
                else:
                    selected = people_count == 0
                    destination_folder = (
                        VERIFIED_ABSENT_DIR
                    )

                if selected:
                    selected_count += 1

                    copy_verified_image(
                        image_path,
                        destination_folder,
                    )

                if (
                    preview_counts[dataset_name]
                    < PREVIEW_LIMIT_PER_DATASET
                ):
                    preview_path = (
                        PREVIEW_DIR
                        / (
                            f"{dataset_name}_"
                            f"{image_path.name}"
                        )
                    )

                    save_preview(
                        result,
                        preview_path,
                    )

                    preview_counts[
                        dataset_name
                    ] += 1

                row = {
                    "dataset": dataset_name,
                    "filename": image_path.name,
                    "source_path": str(
                        image_path
                    ),
                    "people_count": people_count,
                    "max_person_confidence": (
                        detection[
                            "max_person_confidence"
                        ]
                    ),
                    "detected_labels": detection[
                        "detected_labels"
                    ],
                    "selected_for_dataset": (
                        "yes"
                        if selected
                        else "no"
                    ),
                    "error": "",
                }

            except Exception as error:
                failed_count += 1

                print(
                    f"Failed: {image_path.name}"
                )
                print(error)

                row = {
                    "dataset": dataset_name,
                    "filename": image_path.name,
                    "source_path": str(
                        image_path
                    ),
                    "people_count": "",
                    "max_person_confidence": "",
                    "detected_labels": "",
                    "selected_for_dataset": "no",
                    "error": str(error),
                }

            all_rows.append(row)

            if index % 20 == 0:
                print(
                    f"{index}/{total} analysed"
                )

        summary[dataset_name] = {
            "total_images": total,
            "with_people": with_people,
            "without_people": without_people,
            "selected_for_final_dataset": (
                selected_count
            ),
            "failed": failed_count,
        }

        print()
        print(
            f"Finished: {dataset_name}"
        )
        print(
            f"With people: {with_people}"
        )
        print(
            f"Without people: {without_people}"
        )
        print(
            f"Selected: {selected_count}"
        )

    # Save CSV analysis.
    csv_fields = [
        "dataset",
        "filename",
        "source_path",
        "people_count",
        "max_person_confidence",
        "detected_labels",
        "selected_for_dataset",
        "error",
    ]

    with CSV_OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields,
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # Save JSON summary.
    JSON_OUTPUT.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("YOLO analysis finished.")
    print(
        f"CSV saved in: {CSV_OUTPUT}"
    )
    print(
        f"Summary saved in: {JSON_OUTPUT}"
    )
    print(
        f"Preview images saved in: {PREVIEW_DIR}"
    )


if __name__ == "__main__":
    analyse_datasets()