from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from PIL import Image
from ultralytics import YOLO


# ==================================================
# Paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"

POSE_CSV = ANALYSIS_DIR / "pose_references.csv"
SELECTED_SCENE_JSON = PROJECT_ROOT / "selected_scene.json"
INTERFACE_PREVIEW = OUTPUTS_DIR / "interface_pose_preview.jpg"

MODEL_NAME = "yolo26n-pose.pt"
POSE_CONFIDENCE = 0.20
KEYPOINT_CONFIDENCE = 0.25
IMAGE_SIZE = 640

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


# ==================================================
# Global variables
# ==================================================

CATALOG: list[dict[str, Any]] = []
POSE_REFERENCES: list[dict[str, Any]] = []

POSE_MODEL: YOLO | None = None
ACTIVE_DEVICE = "cpu"


# ==================================================
# Dataset configuration
# ==================================================

DATASET_CONFIG = [
    {
        "key": "figure_paintings",
        "label": "Figure paintings",
        "folders": [
            OUTPUTS_DIR / "verified_figure_paintings",
            DATA_DIR / "figure_paintings",
        ],
        "metadata": (
            DATA_DIR
            / "figure_paintings"
            / "metadata.csv"
        ),
    },
    {
        "key": "human_absent_paintings",
        "label": "Human-absent paintings",
        "folders": [
            OUTPUTS_DIR
            / "verified_human_absent_paintings",
            DATA_DIR / "human_absent_paintings",
        ],
        "metadata": (
            DATA_DIR
            / "human_absent_paintings"
            / "metadata.csv"
        ),
    },
]


# ==================================================
# Basic helpers
# ==================================================

def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []

    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def tensor_to_list(value: Any) -> Any:
    if value is None:
        return None

    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()

    if hasattr(value, "tolist"):
        return value.tolist()

    return value


def choose_device() -> str:
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"


def read_metadata(
    metadata_path: Path,
) -> dict[str, dict[str, str]]:
    if not metadata_path.is_file():
        return {}

    metadata: dict[str, dict[str, str]] = {}

    with metadata_path.open(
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
                metadata[filename] = row

    return metadata


def choose_dataset_folder(
    folders: list[Path],
) -> tuple[Path | None, list[Path]]:
    for folder in folders:
        files = list_images(folder)

        if files:
            return folder, files

    return None, []


# ==================================================
# Painting catalogue
# ==================================================

def build_catalog() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for dataset in DATASET_CONFIG:
        folder, files = choose_dataset_folder(
            dataset["folders"]
        )

        if folder is None:
            continue

        metadata = read_metadata(
            dataset["metadata"]
        )

        for image_path in files:
            meta = metadata.get(
                image_path.name,
                {},
            )

            title = (
                meta.get("title")
                or meta.get("object_name")
                or meta.get("name")
                or ""
            )

            artist = (
                meta.get("artist")
                or meta.get("artist_display")
                or ""
            )

            source_url = (
                meta.get("source_url")
                or meta.get("object_url")
                or meta.get("url")
                or ""
            )

            records.append(
                {
                    "path": str(image_path),
                    "filename": image_path.name,
                    "dataset_key": dataset["key"],
                    "dataset_label": dataset["label"],
                    "title": title,
                    "artist": artist,
                    "source_url": source_url,
                }
            )

    return records


# ==================================================
# Pose catalogue
# ==================================================

def load_pose_references() -> list[dict[str, Any]]:
    if not POSE_CSV.is_file():
        return []

    references: list[dict[str, Any]] = []

    with POSE_CSV.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                vector = json.loads(
                    row.get("pose_vector_json", "[]")
                )

                if not vector:
                    continue

                references.append(
                    {
                        "pose_id": row.get(
                            "pose_id",
                            "",
                        ),
                        "filename": row.get(
                            "filename",
                            "",
                        ),
                        "image_path": row.get(
                            "image_path",
                            "",
                        ),
                        "title": row.get(
                            "title",
                            "",
                        ),
                        "artist": row.get(
                            "artist",
                            "",
                        ),
                        "vector": [
                            float(value)
                            for value in vector
                        ],
                    }
                )

            except Exception:
                continue

    return references


# ==================================================
# Pose processing
# ==================================================

def normalise_pose(
    points: list[Any],
    confidences: list[Any],
    image_width: int,
    image_height: int,
) -> dict[str, Any] | None:
    if not points:
        return None

    normalised_points: list[
        tuple[float, float]
    ] = []

    visible_points: list[
        tuple[float, float]
    ] = []

    point_confidences: list[float] = []

    for index, point in enumerate(points):
        if (
            isinstance(point, (list, tuple))
            and len(point) >= 2
        ):
            x = float(point[0])
            y = float(point[1])
        else:
            x = 0.0
            y = 0.0

        if index < len(confidences):
            confidence = float(
                confidences[index]
            )
        else:
            confidence = 1.0

        x = x / max(image_width, 1)
        y = y / max(image_height, 1)

        normalised_points.append((x, y))
        point_confidences.append(confidence)

        if confidence >= KEYPOINT_CONFIDENCE:
            visible_points.append((x, y))

    if len(visible_points) < 4:
        return None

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

    for index, point in enumerate(
        normalised_points
    ):
        confidence = point_confidences[index]

        if confidence < KEYPOINT_CONFIDENCE:
            pose_vector.extend([0.0, 0.0])
            continue

        x = (point[0] - center_x) / scale
        y = (point[1] - center_y) / scale

        pose_vector.extend(
            [
                round(x, 6),
                round(y, 6),
            ]
        )

    return {
        "vector": pose_vector,
        "visible_keypoints": len(visible_points),
    }


def get_pose_model() -> YOLO:
    global POSE_MODEL

    if POSE_MODEL is None:
        POSE_MODEL = YOLO(MODEL_NAME)

    return POSE_MODEL


def predict_pose(source: Any) -> Any:
    global ACTIVE_DEVICE

    model = get_pose_model()

    try:
        predictions = model.predict(
            source=source,
            conf=POSE_CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=ACTIVE_DEVICE,
            verbose=False,
        )

    except Exception:
        if ACTIVE_DEVICE != "cpu":
            ACTIVE_DEVICE = "cpu"

            predictions = model.predict(
                source=source,
                conf=POSE_CONFIDENCE,
                imgsz=IMAGE_SIZE,
                device="cpu",
                verbose=False,
            )
        else:
            raise

    return predictions[0]


def get_source_size(
    source: Any,
) -> tuple[int, int]:
    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return image.size

    if hasattr(source, "shape"):
        height = int(source.shape[0])
        width = int(source.shape[1])
        return width, height

    if isinstance(source, Image.Image):
        return source.size

    return 1, 1


def extract_persons(
    result: Any,
    source: Any,
) -> list[dict[str, Any]]:
    keypoints_object = getattr(
        result,
        "keypoints",
        None,
    )

    if keypoints_object is None:
        return []

    coordinates = tensor_to_list(
        getattr(
            keypoints_object,
            "xy",
            None,
        )
    )

    if not coordinates:
        return []

    confidence_values = tensor_to_list(
        getattr(
            keypoints_object,
            "conf",
            None,
        )
    )

    if not confidence_values:
        confidence_values = [
            [1.0 for _ in points]
            for points in coordinates
        ]

    boxes_object = getattr(
        result,
        "boxes",
        None,
    )

    box_confidences: list[Any] = []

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

    image_width, image_height = get_source_size(
        source
    )

    persons: list[dict[str, Any]] = []

    for person_index, points in enumerate(
        coordinates
    ):
        if person_index < len(confidence_values):
            confidences = confidence_values[
                person_index
            ]
        else:
            confidences = [
                1.0 for _ in points
            ]

        pose = normalise_pose(
            points=points,
            confidences=confidences,
            image_width=image_width,
            image_height=image_height,
        )

        if pose is None:
            continue

        if person_index < len(box_confidences):
            box_confidence = float(
                box_confidences[person_index]
            )
        else:
            box_confidence = 0.0

        persons.append(
            {
                "person_index": person_index,
                "vector": pose["vector"],
                "visible_keypoints": pose[
                    "visible_keypoints"
                ],
                "box_confidence": box_confidence,
            }
        )

    return persons


def annotated_rgb(result: Any):
    plotted = result.plot()

    return plotted[:, :, ::-1]


# ==================================================
# Matching
# ==================================================

def pose_distance(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    length = min(
        len(vector_a),
        len(vector_b),
    )

    if length == 0:
        return 999.0

    return math.sqrt(
        sum(
            (
                vector_a[index]
                - vector_b[index]
            )
            ** 2
            for index in range(length)
        )
    )


def similarity_score(distance: float) -> float:
    return 1.0 / (1.0 + distance)


def record_for_path(
    image_path: str,
) -> dict[str, Any] | None:
    if not image_path:
        return None

    requested = Path(image_path)

    for record in CATALOG:
        current = Path(record["path"])

        if current.name == requested.name:
            return record

    return None


def title_for_record(
    record: dict[str, Any],
) -> str:
    return (
        record.get("title")
        or record.get("filename")
        or "Untitled painting"
    )


def gallery_caption(
    record: dict[str, Any],
) -> str:
    title = title_for_record(record)
    dataset = record.get(
        "dataset_label",
        "",
    )

    if record.get("artist"):
        return (
            f"{title} — "
            f"{record['artist']} | {dataset}"
        )

    return f"{title} | {dataset}"


def match_source(source: Any):
    if source is None:
        return (
            None,
            [],
            "Please upload an image or start the webcam.",
            [],
            "",
        )

    try:
        result = predict_pose(source)
        persons = extract_persons(
            result,
            source,
        )

    except Exception as error:
        return (
            None,
            [],
            f"Pose analysis failed: `{error}`",
            [],
            "",
        )

    if not persons:
        return (
            None,
            [],
            (
                "No clear human pose was detected. "
                "Please use a full-body image with visible arms and legs."
            ),
            [],
            "",
        )

    best_person = max(
        persons,
        key=lambda person: (
            person["visible_keypoints"],
            person["box_confidence"],
        ),
    )

    user_vector = best_person["vector"]

    scored: list[dict[str, Any]] = []

    for reference in POSE_REFERENCES:
        distance = pose_distance(
            user_vector,
            reference["vector"],
        )

        scored.append(
            {
                **reference,
                "distance": distance,
                "similarity": similarity_score(
                    distance
                ),
            }
        )

    scored.sort(
        key=lambda item: item["distance"]
    )

    best_by_image: dict[
        str,
        dict[str, Any],
    ] = {}

    for item in scored:
        image_path = item["image_path"]

        if (
            image_path not in best_by_image
            or item["distance"]
            < best_by_image[image_path]["distance"]
        ):
            best_by_image[image_path] = item

    top_matches = sorted(
        best_by_image.values(),
        key=lambda item: item["distance"],
    )[:8]

    figure_gallery: list[
        tuple[str, str]
    ] = []

    for item in top_matches:
        record = record_for_path(
            item["image_path"]
        )

        if record is None:
            record = {
                "filename": item["filename"],
                "title": item["title"],
                "artist": item["artist"],
                "dataset_label": "Figure paintings",
            }

        figure_gallery.append(
            (
                item["image_path"],
                (
                    f"{title_for_record(record)} | "
                    f"score {item['similarity']:.3f}"
                ),
            )
        )

    details = [
        "### Matching figure paintings",
        "",
        (
            f"Visible body points detected: "
            f"`{best_person['visible_keypoints']}`"
        ),
        "",
    ]

    for index, item in enumerate(
        top_matches[:5],
        start=1,
    ):
        record = record_for_path(
            item["image_path"]
        )

        if record is not None:
            title = title_for_record(record)
        else:
            title = item["filename"]

        details.append(
            (
                f"{index}. **{title}** — "
                f"similarity score: "
                f"`{item['similarity']:.3f}`"
            )
        )

    absent_records = [
        record
        for record in CATALOG
        if record["dataset_key"]
        == "human_absent_paintings"
    ]

    seed = int(
        hashlib.md5(
            json.dumps(
                user_vector,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:8],
        16,
    )

    generator = random.Random(seed)

    if len(absent_records) > 6:
        absent_records = generator.sample(
            absent_records,
            6,
        )

    absent_gallery = [
        (
            record["path"],
            gallery_caption(record),
        )
        for record in absent_records
    ]

    absent_text = (
        "These human-absent paintings are proposed "
        "as contrasting spatial contexts for your body."
    )

    preview = annotated_rgb(result)

    try:
        INTERFACE_PREVIEW.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        Image.fromarray(preview).save(
            INTERFACE_PREVIEW
        )
    except Exception:
        pass

    return (
        preview,
        figure_gallery,
        "\n".join(details),
        absent_gallery,
        absent_text,
    )


# ==================================================
# Live webcam preview
# ==================================================

def live_pose_preview(frame: Any):
    if frame is None:
        return None

    try:
        result = predict_pose(frame)
        return annotated_rgb(result)
    except Exception:
        return frame


# ==================================================
# Search and selection
# ==================================================

def search_paintings(
    query: str,
    dataset_name: str,
):
    query = str(
        query or ""
    ).lower().strip()

    results: list[
        tuple[str, str]
    ] = []

    for record in CATALOG:
        if (
            dataset_name
            and dataset_name != "All datasets"
            and record["dataset_label"]
            != dataset_name
        ):
            continue

        searchable = " ".join(
            [
                record.get("filename", ""),
                record.get("title", ""),
                record.get("artist", ""),
                record.get("dataset_label", ""),
            ]
        ).lower()

        if query and query not in searchable:
            continue

        results.append(
            (
                record["path"],
                gallery_caption(record),
            )
        )

    return results[:100]


def select_gallery_item(event: Any) -> str:
    value = getattr(
        event,
        "value",
        None,
    )

    path_value = None

    if isinstance(value, str):
        path_value = value

    elif isinstance(value, (list, tuple)):
        if value:
            path_value = str(value[0])

    elif isinstance(value, dict):
        image_data = value.get("image")

        if isinstance(image_data, dict):
            path_value = (
                image_data.get("path")
                or image_data.get("orig_name")
            )

        if not path_value:
            path_value = (
                value.get("path")
                or value.get("orig_name")
            )

    if not path_value:
        return ""

    path = Path(path_value)

    if path.is_file():
        return str(path)

    for record in CATALOG:
        if (
            Path(record["path"]).name
            == path.name
        ):
            return record["path"]

    return str(path_value)


def save_selected_image(
    selected_path: str,
) -> str:
    if not selected_path:
        return (
            "Select an image from one of the galleries first."
        )

    record = record_for_path(
        selected_path
    )

    if record is None:
        return (
            "The selected image could not be found "
            "in the catalogue."
        )

    selection = {
        "image_path": selected_path,
        "filename": record["filename"],
        "title": record.get("title", ""),
        "artist": record.get("artist", ""),
        "dataset": record.get(
            "dataset_label",
            "",
        ),
        "translation": (
            "body_pose_to_enterable_space"
        ),
    }

    SELECTED_SCENE_JSON.write_text(
        json.dumps(
            selection,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return (
        f"Saved: `{record['filename']}`\n\n"
        f"File: `{SELECTED_SCENE_JSON}`"
    )


# ==================================================
# Prepare data
# ==================================================

CATALOG = build_catalog()
POSE_REFERENCES = load_pose_references()
ACTIVE_DEVICE = choose_device()

INITIAL_GALLERY = search_paintings(
    "",
    "All datasets",
)[:60]

DATASET_CHOICES = [
    "All datasets",
    "Figure paintings",
    "Human-absent paintings",
]


# ==================================================
# Visual design
# ==================================================

CSS = """
body {
    background: #f3f0ea;
}

.gradio-container {
    max-width: 1420px !important;
    margin: 0 auto !important;
    padding: 28px 42px 70px !important;
    color: #202426;
}

.hero {
    background: #1e292b;
    color: white;
    border-radius: 22px;
    padding: 38px 44px;
    margin-bottom: 22px;
}

.hero h1 {
    font-size: 42px;
    margin: 0 0 10px 0;
    letter-spacing: -1px;
}

.hero p {
    font-size: 17px;
    line-height: 1.6;
    max-width: 850px;
    margin: 0;
    color: #d8dfdc;
}

.metrics {
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    margin-bottom: 22px;
}

.metric {
    background: white;
    border: 1px solid #ddd8cf;
    border-radius: 14px;
    padding: 14px 20px;
    min-width: 180px;
}

.metric-number {
    font-size: 25px;
    font-weight: 700;
    color: #bd6336;
}

.metric-label {
    font-size: 13px;
    color: #606567;
    margin-top: 3px;
}

.panel {
    background: white;
    border: 1px solid #ddd8cf;
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 5px 18px rgba(45, 38, 30, 0.06);
}

.panel h3 {
    color: #202426;
    margin-top: 0;
}

.primary-button button {
    background: #bd6336 !important;
    color: white !important;
    border: none !important;
    font-weight: 700 !important;
    min-height: 48px !important;
}

.secondary-button button {
    background: #1e292b !important;
    color: white !important;
    border: none !important;
    font-weight: 600 !important;
}

.gradio-gallery {
    border-radius: 12px;
}

footer {
    display: none !important;
}

textarea,
input {
    font-size: 15px !important;
}
"""


# ==================================================
# Interface
# ==================================================

def build_legacy_app():
    """Construct the original interface only when explicitly requested."""
    with gr.Blocks(
        title="Where Does My Body Belong?",
        css=CSS,
    ) as app:

        gr.HTML(
            """
            <div class="hero">
                <h1>Where Does My Body Belong?</h1>
                <p>
                    An embodied image interface that compares your
                    pose with human figures in paintings and proposes
                    contrasting spatial contexts from a human-absent
                    catalogue.
                </p>
            </div>
            """
        )

        gr.HTML(
            f"""
            <div class="metrics">
                <div class="metric">
                    <div class="metric-number">
                        {len(CATALOG)}
                    </div>
                    <div class="metric-label">
                        Loaded painting images
                    </div>
                </div>

                <div class="metric">
                    <div class="metric-number">
                        {len(POSE_REFERENCES)}
                    </div>
                    <div class="metric-label">
                        Extracted pose references
                    </div>
                </div>

                <div class="metric">
                    <div class="metric-number">
                        YOLO Pose
                    </div>
                    <div class="metric-label">
                        Analysis model
                    </div>
                </div>
            </div>
            """
        )

        with gr.Row():

            with gr.Column(
                scale=1,
                elem_classes=["panel"],
            ):
                gr.Markdown(
                    "### 1. Provide your body"
                )

                with gr.Tabs():

                    with gr.Tab(
                        "Upload image"
                    ):
                        upload_input = gr.Image(
                            label="Full-body image",
                            type="filepath",
                            sources=["upload"],
                            height=430,
                        )

                        upload_button = gr.Button(
                            "Analyse uploaded image",
                            variant="primary",
                            elem_classes=[
                                "primary-button"
                            ],
                        )

                    with gr.Tab(
                        "Live webcam"
                    ):
                        live_camera = gr.Image(
                            label="Live camera feed",
                            type="numpy",
                            sources=["webcam"],
                            streaming=True,
                            height=430,
                        )

                        live_preview = gr.Image(
                            label="Live pose preview",
                            type="numpy",
                            height=300,
                        )

                        live_button = gr.Button(
                            "Capture and analyse",
                            variant="primary",
                            elem_classes=[
                                "primary-button"
                            ],
                        )

                gr.Markdown(
                    """
                    Use a clear full-body image.
                    The live preview shows the detected pose.
                    Matching happens when you press the analyse button.
                    """
                )

            with gr.Column(
                scale=1,
                elem_classes=["panel"],
            ):
                gr.Markdown(
                    "### 2. Detected pose"
                )

                detected_pose = gr.Image(
                    label="Pose detected by YOLO",
                    type="numpy",
                    height=500,
                )

                gr.Markdown(
                    """
                    The system converts the body into keypoints,
                    normalises its position and scale, and compares
                    it with the pose catalogue.
                    """
                )

        with gr.Row():

            with gr.Column(
                scale=1,
                elem_classes=["panel"],
            ):
                gr.Markdown(
                    "### 3. Matching figure paintings"
                )

                match_gallery = gr.Gallery(
                    label="Closest figure references",
                    columns=4,
                    height=480,
                    object_fit="contain",
                )

                match_text = gr.Markdown()

        with gr.Row():

            with gr.Column(
                scale=1,
                elem_classes=["panel"],
            ):
                gr.Markdown(
                    "### 4. Human-absent spatial contexts"
                )

                absent_gallery = gr.Gallery(
                    label="Possible contrasting contexts",
                    columns=4,
                    height=420,
                    object_fit="contain",
                )

                absent_text = gr.Markdown()

        with gr.Accordion(
            "Search the painting catalogues",
            open=False,
        ):
            with gr.Row():

                search_box = gr.Textbox(
                    label="Search by filename, title or artist",
                    placeholder=(
                        "Try: portrait, room, landscape..."
                    ),
                )

                dataset_filter = gr.Dropdown(
                    choices=DATASET_CHOICES,
                    value="All datasets",
                    label="Dataset",
                )

                search_button = gr.Button(
                    "Search",
                    variant="secondary",
                    elem_classes=[
                        "secondary-button"
                    ],
                )

            search_gallery = gr.Gallery(
                value=INITIAL_GALLERY,
                label="Catalogue search results",
                columns=5,
                height=600,
                object_fit="contain",
            )

        with gr.Row(
            elem_classes=["panel"]
        ):
            selected_path = gr.Textbox(
                label="Selected painting",
                placeholder=(
                    "Select a painting from a gallery"
                ),
                scale=3,
            )

            save_button = gr.Button(
                "Save selected result for Blender",
                variant="primary",
                elem_classes=[
                    "primary-button"
                ],
                scale=1,
            )

        status = gr.Markdown()

        # Live webcam pose preview
        live_camera.stream(
            fn=live_pose_preview,
            inputs=live_camera,
            outputs=live_preview,
            stream_every=0.5,
        )

        # Analyse uploaded image
        upload_button.click(
            fn=match_source,
            inputs=upload_input,
            outputs=[
                detected_pose,
                match_gallery,
                match_text,
                absent_gallery,
                absent_text,
            ],
        )

        # Analyse captured webcam frame
        live_button.click(
            fn=match_source,
            inputs=live_camera,
            outputs=[
                detected_pose,
                match_gallery,
                match_text,
                absent_gallery,
                absent_text,
            ],
        )

        # Search
        search_button.click(
            fn=search_paintings,
            inputs=[
                search_box,
                dataset_filter,
            ],
            outputs=search_gallery,
        )

        # Select paintings
        match_gallery.select(
            fn=select_gallery_item,
            outputs=selected_path,
        )

        absent_gallery.select(
            fn=select_gallery_item,
            outputs=selected_path,
        )

        search_gallery.select(
            fn=select_gallery_item,
            outputs=selected_path,
        )

        # Save selected painting
        save_button.click(
            fn=save_selected_image,
            inputs=selected_path,
            outputs=status,
        )
    return app


if __name__ == "__main__":
    build_legacy_app().queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
        allowed_paths=[
            str(PROJECT_ROOT),
        ],
    )