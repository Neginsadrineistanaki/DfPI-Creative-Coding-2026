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
    / "human_absent_paintings"
)

METADATA_FILE = IMAGES_DIR / "metadata.csv"

TARGET_IMAGES = 350
API_DELAY_SECONDS = 1.0

SEARCH_TERMS = [
    "architecture",
    "landscape",
    "interior",
    "room",
    "building",
    "garden",
    "still life",
    "abstract",
    "seascape",
    "mountain",
    "cityscape",
    "scenery",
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
    "search_terms",
    "object_url",
    "image_url",
]


# -----------------------------
# Network functions
# -----------------------------

def request_json(url, params=None):
    full_url = url

    if params:
        full_url = f"{url}?{urlencode(params)}"

    for attempt in range(3):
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
            if error.code == 403:
                print(
                    "Met API temporarily blocked. "
                    "Waiting 45 seconds..."
                )
                time.sleep(45)
                continue

            if error.code in {404, 410}:
                return None

            print(
                f"API error {error.code}: "
                f"{full_url}"
            )
            return None

        except (
            URLError,
            TimeoutError,
            OSError,
            ValueError,
        ) as error:
            if attempt == 2:
                print(
                    f"API request failed: {full_url}"
                )
                print(error)

            time.sleep(3)

        except Exception as error:
            print(
                f"API request failed: {full_url}"
            )
            print(error)
            return None

    return None


def normalise_image_url(image_url):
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
# Met search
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

def collect_human_absent_paintings():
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
        "Starting human-absent painting catalogue..."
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

        if (
            destination.exists()
            and destination.stat().st_size > 0
        ):
            continue

        object_data = request_json(
            OBJECT_API + str(object_id)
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
                "human-absent candidates"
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
    collect_human_absent_paintings()