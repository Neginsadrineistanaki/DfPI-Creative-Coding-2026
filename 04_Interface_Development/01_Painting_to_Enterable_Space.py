from pathlib import Path
import json
import gradio as gr

ROOT = (
    Path.home()
    / "Desktop"
    / "October"
    / "Coding"
    / "10.19"
    / "Coding_Workshop_2"
)

folders = [
    ("Met Museum paintings", ROOT / "images")
]

desktop = Path.home() / "Desktop"

for path in desktop.rglob("Coding_Dataset_2"):
    if path.is_dir():
        folders.append(("Wikimedia rooms", path))
        break

records = []

for dataset_name, folder in folders:
    if not folder.is_dir():
        continue

    for image_path in sorted(folder.rglob("*")):
        if (
            image_path.is_file()
            and image_path.suffix.lower()
            in {".jpg", ".jpeg", ".png", ".webp"}
        ):
            records.append(
                {
                    "path": str(image_path),
                    "filename": image_path.name,
                    "dataset": dataset_name,
                }
            )

dataset_choices = ["All datasets"] + sorted(
    {record["dataset"] for record in records}
)


def search_images(query, dataset_name):
    query = str(query or "").lower().strip()
    results = []

    for record in records:
        if (
            dataset_name != "All datasets"
            and record["dataset"] != dataset_name
        ):
            continue

        if query and query not in record["filename"].lower():
            continue

        caption = (
            f"{record['dataset']} | "
            f"{record['filename']}"
        )

        results.append((record["path"], caption))

    return results[:100]


def select_image(event: gr.SelectData):
    value = event.value
    if isinstance(value, dict):
        filename = value.get("image", {}).get("orig_name", "")
        for record in records:
            if record["filename"] == filename:
                return record["path"]
    if isinstance(value, (list, tuple)):
        value = value[0]

    return str(value)


def save_image(path):
    if not path:
        return "Select an image first."

    output = ROOT / "selected_scene.json"

    output.write_text(
        json.dumps(
            {
                "image_path": path,
                "filename": Path(path).name,
                "translation": "painting_to_enterable_space",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return f"Saved: {Path(path).name}"


initial_images = search_images(
    "",
    "All datasets",
)[:60]


with gr.Blocks(
    title="Painting to Enterable Space"
) as app:

    gr.Markdown(
        """
        # Painting → Enterable Space

        Search the scraped datasets and select an image
        to translate into an interactive spatial scene.
        """
    )

    with gr.Row():
        query = gr.Textbox(
            label="Search by filename",
            placeholder="Try: 403241",
        )

        dataset = gr.Dropdown(
            choices=dataset_choices,
            value="All datasets",
            label="Dataset",
        )

    search_button = gr.Button(
        "Search",
        variant="primary",
    )

    gallery = gr.Gallery(
        value=initial_images,
        label="Images",
        columns=5,
        height=600,
        object_fit="contain",
    )

    selected = gr.Textbox(
        label="Selected image",
    )

    save_button = gr.Button(
        "Use selected image for Blender",
        variant="primary",
    )

    message = gr.Markdown()

    search_button.click(
        fn=search_images,
        inputs=[query, dataset],
        outputs=gallery,
    )

    gallery.select(
        fn=select_image,
        outputs=selected,
    )

    save_button.click(
        fn=save_image,
        inputs=selected,
        outputs=message,
    )


app.launch(
    server_name="127.0.0.1",
    server_port=7860,
    inbrowser=True,
    show_error=True,
    allowed_paths=[str(ROOT), str(desktop)],
)