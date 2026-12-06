"""Read-only access to the existing catalogue and pose helpers."""

import csv
import importlib.util
import json
import math
from functools import lru_cache
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = 'human_absent_paintings'
FIGURES = 'figure_paintings'
POSE_LOCK = Lock()


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _catalogue():
    records = {}
    for dataset in (FIGURES, ENVIRONMENTS):
        metadata_path = ROOT / 'data' / dataset / 'metadata.csv'
        with metadata_path.open(encoding='utf-8', newline='') as source:
            metadata = {row['filename']: row for row in csv.DictReader(source)}
        directory = ROOT / 'outputs' / f'verified_{dataset}'
        for image in sorted(directory.iterdir()):
            if not image.is_file() or image.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
                continue
            row = metadata.get(image.name, {})
            records[dataset, image.name] = {
                'filename': image.name,
                'path': str(image.relative_to(ROOT)),
                'dataset_key': dataset,
                'title': row.get('title') or image.stem,
                'artist': row.get('artist', ''),
                'object_id': row.get('object_id', ''),
                'search_terms': row.get('search_terms', ''),
                'source_url': row.get('object_url', ''),
            }
            if dataset == FIGURES:
                host = urlsplit(row.get('image_url') or row.get('object_url') or '').hostname
                records[dataset, image.name].update(
                    date=row.get('date', ''),
                    collection=('The Metropolitan Museum of Art'
                                if host and (host == 'metmuseum.org' or host.endswith('.metmuseum.org')) else ''),
                )
    return records


def figure(filename):
    return _catalogue().get((FIGURES, filename))


def figure_archive():
    featured = ('met_10062.jpg', 'met_437168.jpg', 'met_853198.jpg', 'met_436922.jpg',
                'met_10834.jpg', 'met_437187.jpg', 'met_437393.jpg')
    records = [record for (dataset, _), record in _catalogue().items() if dataset == FIGURES]
    first = [figure(name) for name in featured if figure(name)]
    remaining = sorted((record for record in records if record['filename'] not in featured),
                       key=lambda record: (record['title'].casefold(), record['filename']))
    return len(records), first + remaining


def environment(filename):
    return _catalogue().get((ENVIRONMENTS, filename))


def search_environments(query):
    terms = str(query or '').casefold().split()
    results = []
    for (dataset, _), record in _catalogue().items():
        if dataset != ENVIRONMENTS:
            continue
        searchable = ' '.join(record[key] for key in ('title', 'artist', 'filename', 'search_terms')).casefold()
        if all(term in searchable for term in terms):
            results.append(record)
    return sorted(results, key=lambda record: (record['title'].casefold(), record['filename']))


def _pose_rows():
    with (ROOT / 'analysis/pose_references.csv').open(encoding='utf-8', newline='') as source:
        yield from csv.DictReader(source)


def painted_figure_anchor(painting, reference_id):
    if painting['dataset_key'] != FIGURES:
        return None
    for row in _pose_rows():
        if row['filename'] == painting['filename'] and row['pose_id'] == reference_id:
            points = json.loads(row['normalized_keypoints_json'])
            confidence = json.loads(row['keypoint_confidences_json'])
            if len(points) > 12 and len(confidence) > 12 and min(confidence[11:13]) >= .25:
                return [sum(axis) / 2 for axis in zip(*points[11:13])]
    return None


def sample_match():
    """Use a saved painted pose to demonstrate the route without inference."""
    for row in _pose_rows():
        if row['filename'] == 'met_10062.jpg':
            return _catalogue()[FIGURES, row['filename']], {
                'source': 'saved painted pose sample',
                'reference_pose_id': row['pose_id'],
                'keypoints_px': json.loads(row['keypoints_json']),
                'keypoint_confidences': json.loads(row['keypoint_confidences_json']),
            }
    raise ValueError('The saved sample pose is unavailable.')


@lru_cache(maxsize=1)
def _pose_modules():
    pipeline = _load_module('studio_v2_pose_pipeline', 'scripts/05_build_interface.py')
    pipeline.MODEL_NAME = str(ROOT / 'yolo26n-pose.pt')
    core = _load_module('studio_v2_pose_core', 'scripts/pose_space_mvp/core.py')
    return pipeline, core


def predict_frame(image, pipeline):
    """Run the shared pose model on an RGB image."""
    import numpy as np

    with POSE_LOCK:
        return pipeline.predict_pose(np.ascontiguousarray(image[:, :, :3][:, :, ::-1]))


def detect_poses(image, pipeline):
    result = predict_frame(image, pipeline)
    people = pipeline.extract_persons(result, image)
    if not people:
        raise ValueError('No body was detected. Try a clear full-body photo.')
    points = pipeline.tensor_to_list(result.keypoints.xy)
    confidences = pipeline.tensor_to_list(getattr(result.keypoints, 'conf', None))
    return people, points, confidences


def match_upload(image):
    """Reuse inference and distance helpers without calling legacy UI handlers."""
    pipeline, core = _pose_modules()
    people, points, confidences = detect_poses(image, pipeline)
    candidates = []
    for person in people:
        index = person['person_index']
        if confidences is None or index >= len(confidences):
            continue
        pose_points, pose_confidence = points[index], confidences[index]
        if pose_confidence is None or len(pose_confidence) != len(pose_points):
            continue
        try:
            features = core.features(pose_points, pose_confidence)
        except ValueError:
            continue
        candidates.append((person, features))
    if not candidates:
        raise ValueError('Show both shoulders, wrists, hips, knees and ankles in the photo.')

    person, features = max(candidates, key=lambda item: (
        item[0]['box_confidence'], item[0]['visible_keypoints']
    ))
    index = person['person_index']
    best_distance = math.inf
    best_row = None
    for row in _pose_rows():
        if (FIGURES, row['filename']) not in _catalogue():
            continue
        confidence = json.loads(row['keypoint_confidences_json'])
        try:
            core.features(json.loads(row['keypoints_json']), confidence)
        except ValueError:
            continue
        distance = core.masked_distance(
            person['vector'], json.loads(row['pose_vector_json']), confidences[index], confidence
        )
        if distance < best_distance:
            best_distance, best_row = distance, row
    if best_row is None:
        raise ValueError('No painted figure shares enough visible landmarks with this photo.')
    return _catalogue()[FIGURES, best_row['filename']], {
        'source': 'uploaded photo',
        'person_index': index,
        'reference_pose_id': best_row['pose_id'],
        'keypoints_px': points[index],
        'keypoint_confidences': confidences[index],
        'features': features,
        'pose_similarity': 1 / (1 + best_distance),
    }
