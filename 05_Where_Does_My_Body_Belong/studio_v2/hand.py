"""MediaPipe's 21 hand landmarks and continuous hand openness."""

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

SHOW_HAND = 'Show one hand clearly to control the light.'
DEFAULT_MODEL = Path(__file__).with_name('hand_landmarker.task')
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def hand_openness(landmarks):
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError('Expected 21 usable hand landmarks.')
    palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
    palm_size = (np.linalg.norm(points[0] - points[9]) + np.linalg.norm(points[5] - points[17])) / 2
    if palm_size < 1e-6:
        raise ValueError('Hand palm size could not be measured.')

    scores = []
    for finger in FINGERS:
        segments = np.diff(points[list(finger)], axis=0) / palm_size
        lengths = np.linalg.norm(segments, axis=1)
        if min(lengths) < 1e-6:
            raise ValueError('Hand finger joints could not be measured.')
        directions = segments / lengths[:, None]
        bends = np.sum(directions[:-1] * directions[1:], axis=1)
        straightness = np.clip((bends + .15) / 1.05, 0, 1).mean()
        reach = np.linalg.norm(points[finger[-1]] - palm) / palm_size
        extension = np.clip((reach - .75) / .9, 0, 1)
        scores.append(.7 * straightness + .3 * extension)
    combined = .1 * scores[0] + .225 * sum(scores[1:])
    return float(np.clip((combined - .18) / .72, 0, 1))


def light_intensity(openness):
    return .25 + 2.25 * openness


def smooth_openness(previous, measured):
    return measured if previous is None else previous + .32 * (measured - previous)


class HandTracker:
    def __init__(self, mp, model, num_hands=1):
        self.mp = mp
        vision = mp.tasks.vision
        self.detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            num_hands=num_hands,
        ))
        self.lock = Lock()

    def detect(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self.lock:
            return self.detector.detect(image)

    def landmarks(self, rgb):
        result = self.detect(rgb)
        if result.hand_world_landmarks:
            return [[point.x, point.y, point.z] for point in result.hand_world_landmarks[0]]
        if not result.hand_landmarks:
            return None
        height, width = rgb.shape[:2]
        return [[point.x * width, point.y * height, point.z * width] for point in result.hand_landmarks[0]]

    def observations(self, rgb):
        result = self.detect(rgb)
        height, width = rgb.shape[:2]
        hands = []
        for index, landmarks in enumerate(result.hand_landmarks):
            screen = np.asarray([[point.x, point.y] for point in landmarks])
            if len(screen) != 21 or not np.isfinite(screen).all():
                continue
            if index < len(result.hand_world_landmarks):
                metric = [[point.x, point.y, point.z] for point in result.hand_world_landmarks[index]]
            else:
                metric = [[point.x * width, point.y * height, point.z * width] for point in landmarks]
            try:
                openness = hand_openness(metric)
            except ValueError:
                continue
            palm = screen[[0, 5, 9, 13, 17]].mean(axis=0)
            if np.any(palm < 0) or np.any(palm > 1):
                continue
            hands.append({'palm': palm.tolist(), 'wrist': screen[0].tolist(),
                          'index': screen[8].tolist(), 'openness': openness})
        return hands


@lru_cache(maxsize=2)
def hand_tracker(num_hands=1):
    try:
        import mediapipe as mp
    except ImportError as error:
        raise RuntimeError('MediaPipe is unavailable. Install the hand tracking dependencies in the Studio v2 README.') from error
    model = Path(os.environ.get('STUDIO_V2_HAND_MODEL', DEFAULT_MODEL)).expanduser()
    if not model.is_file():
        raise RuntimeError(f'Hand Landmarker model not found at {model}. See the Studio v2 README.')
    return HandTracker(mp, model, num_hands)
