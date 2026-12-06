from pathlib import Path
import csv
import json
import ssl
import time

from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


# -----------------------------
# Project settings
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGES_DIR = (
    PROJECT_ROOT
    / "data"
    / "figure_paintings"
)

METADATA_FILE = IMAGES_DIR / "metadata.csv"

TARGET_IMAGES = 350

# One-second delay prevents Met from blocking the requests.
API_DELAY_SECONDS = 1.0

SEARCH_TERMS = [
    "people",
    "figures",
    "crowd",
    "ceremony",
    "dance",
    "battle",
    "procession",
    "family",
    "mythology",
    "portrait",
]

SEARCH_API = (
    "https://collectionapi.metmuseum.org/"
    "public/collection/v1.1/search"
)

OBJECT_API = (
    "https://collectionapi.metmuseum.org/"
    "public/collection/v1/objects/"
)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 Chrome/120 Safari/537.36"
)

SSL_CONTEXT = ssl._create_unverified_context()

CSV_FIELDS = [
    "object_id",
    "filename",
    "title",
    "artist",
    "date",
    "culture",
    "medium",
    "tags",
    "search_terms",
    "object_url",
    "image_url",
]


# -----------------------------
# API functions
# -----------------------------

def request_json(url, params=None):
    """Request JSON from the Met API safely."""

    full_url = url

    if params:
        full_url = f"{url}?{urlencode(params)}"

    # Slow down every request to avoid a 403 block.
    time.sleep(API_DELAY_SECONDS)

    try:
        request = Request(
            full_url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
                "Referer": "https://www.metmuseum.org/",
            },
        )

        with urlopen(
            request,
            context=SSL_CONTEXT,
            timeout=40,
        ) as response:
            raw_data = response.read()

        return json.loads(
            raw_data.decode("utf-8")
        )

    except HTTPError as error:
        print(
            f"API request failed: {full_url}"
        )
        print(f"Reason: HTTP Error {error.code}")
        return None

    except (
        URLError,
        TimeoutError,
        OSError,
        ValueError,
    ) as error:
        print(
            f"API request failed: {full_url}"
        )
        print(f"Reason: {error}")
        return None

    except Exception as error:
        print(
            f"API request failed: {full_url}"
        )
        print(f"Reason: {error}")
        return None


def normalise_image_url(image_url):
    """Fix relative URLs and encode spaces safely."""

    if not image_url:
        return None

    image_url = str(image_url).strip()

    if image_url.startswith("//"):
        image_url = "https:" + image_url

    elif image_url.startswith("/"):
        image_url = (
            "https://images.metmuseum.org"
            + image_url
        )

    elif not image_url.startswith(
        ("http://", "https://")
    ):
        image_url = (
            "https://images.metmuseum.org/"
            + image_url.lstrip("/")
        )

    return quote(
        image_url,
        safe=":/?&=#%+;,()-._~",
    )


def download_image(image_url, destination):
    """Download one image without stopping the script."""

    if (
        destination.exists()
        and destination.stat().st_size > 0
    ):
        return True

    image_url = normalise_image_url(
        image_url
    )

    if not image_url:
        return False

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        request = Request(
            image_url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "image/*,*/*;q=0.8",
                "Referer": "https://www.metmuseum.org/",
            },
        )

        with urlopen(
            request,
            context=SSL_CONTEXT,
            timeout=45,
        ) as response:
            image_data = response.read()

        if not image_data:
            return False

        destination.write_bytes(image_data)
        return True

    except HTTPError as error:
        print(
            f"Image skipped: {destination.name} "
            f"(HTTP {error.code})"
        )
        return False

    except Exception as error:
        print(
            f"Image failed: {destination.name}"
        )
        print(error)
        return False


# -----------------------------
# Metadata functions
# -----------------------------

def value_to_text(value):
    if value is None:
        return ""

    if isinstance(value, list):
        return "; ".join(
            value_to_text(item)
            for item in value
        )

    if isinstance(value, dict):
        return json.dumps(
            value,
            ensure_ascii=False,
        )

    return str(value)


def extract_tags(object_data):
    tags = object_data.get("tags", [])

    if isinstance(tags, list):
        tag_values = []

        for tag in tags:
            if isinstance(tag, dict):
                value = tag.get(
                    "term",
                    "",
                )
            else:
                value = tag

            if value:
                tag_values.append(str(value))

        return "; ".join(tag_values)

    return value_to_text(tags)


def load_metadata():
    if not METADATA_FILE.exists():
        return []

    try:
        with METADATA_FILE.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            return list(csv.DictReader(file))

    except Exception:
        return []


def save_metadata(rows):
    IMAGES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with METADATA_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    field: row.get(field, "")
                    for field in CSV_FIELDS
                }
            )


# -----------------------------
# Search functions
# -----------------------------

def search_met(term):
    payload = request_json(
        SEARCH_API,
        params={
            "q": term,
            "hasImages": "true",
            "isPublicDomain": "true",
            "medium": "Paintings",
            "limit": 500,
            "offset": 0,
        },
    )

    if not payload:
        print(
            f"Search failed: {term}"
        )
        return []

    object_ids = (
        payload.get("objectIDs")
        or []
    )

    print(
        f"Searching Met for: {term}"
    )
    print(
        f"Found {len(object_ids)} candidates"
    )

    return object_ids


def collect_candidate_ids():
    candidate_ids = []
    search_terms_by_id = {}
    seen_ids = set()

    for term in SEARCH_TERMS:
        object_ids = search_met(term)

        for object_id in object_ids:
            object_id = str(object_id)

            if object_id not in search_terms_by_id:
                search_terms_by_id[object_id] = []

            if term not in search_terms_by_id[object_id]:
                search_terms_by_id[object_id].append(term)

            if object_id not in seen_ids:
                seen_ids.add(object_id)
                candidate_ids.append(object_id)

    return (
        candidate_ids,
        search_terms_by_id,
    )


# -----------------------------
# Main process
# -----------------------------

def collect_figure_paintings():
    IMAGES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata_rows = load_metadata()

    existing_images = [
        path
        for path in IMAGES_DIR.glob("met_*")
        if (
            path.is_file()
            and path.suffix.lower()
            in {".jpg", ".jpeg", ".png", ".webp"}
            and path.stat().st_size > 0
        )
    ]

    total_images = len(existing_images)

    print()
    print(
        "Starting figure-painting catalogue..."
    )
    print(
        f"Existing images: {total_images}"
    )
    print()

    if total_images >= TARGET_IMAGES:
        print(
            "Target already reached."
        )
        save_metadata(metadata_rows)
        return

    candidate_ids, search_terms_by_id = (
        collect_candidate_ids()
    )

    print()
    print(
        f"Unique candidates: {len(candidate_ids)}"
    )
    print()

    for object_id in candidate_ids:
        if total_images >= TARGET_IMAGES:
            break

        destination = (
            IMAGES_DIR
            / f"met_{object_id}.jpg"
        )

        # Keep existing downloaded images.
        if (
            destination.exists()
            and destination.stat().st_size > 0
        ):
            continue

        object_url = (
            OBJECT_API + str(object_id)
        )

        object_data = request_json(
            object_url
        )

        if not object_data:
            print(
                f"Object unavailable: {object_id}"
            )
            continue

        image_url = (
            object_data.get("primaryImage")
            or object_data.get(
                "primaryImageSmall"
            )
        )

        if not image_url:
            continue

        success = download_image(
            image_url,
            destination,
        )

        if not success:
            continue

        object_terms = (
            search_terms_by_id.get(
                str(object_id),
                [],
            )
        )

        row = {
            "object_id": str(object_id),
            "filename": destination.name,
            "title": value_to_text(
                object_data.get("title")
            ),
            "artist": value_to_text(
                object_data.get(
                    "artistDisplayName"
                )
            ),
            "date": value_to_text(
                object_data.get(
                    "objectDate"
                )
            ),
            "culture": value_to_text(
                object_data.get("culture")
            ),
            "medium": value_to_text(
                object_data.get("medium")
            ),
            "tags": extract_tags(
                object_data
            ),
            "search_terms": "; ".join(
                object_terms
            ),
            "object_url": (
                "https://www.metmuseum.org/"
                "art/collection/search/"
                + str(object_id)
            ),
            "image_url": normalise_image_url(
                image_url
            ),
        }

        metadata_rows = [
            old_row
            for old_row in metadata_rows
            if str(
                old_row.get("object_id", "")
            )
            != str(object_id)
        ]

        metadata_rows.append(row)
        total_images += 1

        if total_images % 10 == 0:
            save_metadata(
                metadata_rows
            )

            print(
                f"Downloaded {total_images} "
                "figure-painting candidates"
            )

    save_metadata(metadata_rows)

    print()
    print("Finished.")
    print(
        f"Total images: {total_images}"
    )
    print(
        f"Images saved in: {IMAGES_DIR}"
    )
    print(
        f"Metadata saved in: {METADATA_FILE}"
    )


if __name__ == "__main__":
    collect_figure_paintings()