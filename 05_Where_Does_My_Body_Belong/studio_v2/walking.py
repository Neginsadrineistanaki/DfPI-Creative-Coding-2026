"""Walking poses and diagrams in normalized camera coordinates."""

import math

from .paintings import _pose_modules, predict_frame

BODY_EDGES = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
TORSO_WEIGHTS = {5: 3, 6: 3, 7: 2, 8: 2, 9: 1, 10: 1, 0: 2}
TRACKING_LOST = 'Move partly into the camera view so your body can be tracked.'


def snapshot_pose(frame):
    if frame is None:
        raise ValueError('Capture a still frame in the camera fallback first.')
    return live_pose(frame, None)


def live_pose(frame, previous):
    pipeline, _ = _pose_modules()
    result = predict_frame(frame, pipeline)
    height, width = frame.shape[:2]
    boxes = getattr(result, 'boxes', None)
    keypoints = getattr(result, 'keypoints', None)
    coordinates = pipeline.tensor_to_list(getattr(keypoints, 'xy', None)) or []
    scores = pipeline.tensor_to_list(getattr(keypoints, 'conf', None)) or []
    bounds = pipeline.tensor_to_list(getattr(boxes, 'xyxy', None)) or []
    confidences = pipeline.tensor_to_list(getattr(boxes, 'conf', None)) or []
    candidates = []
    for index in range(max(len(coordinates), len(bounds))):
        points = coordinates[index] if index < len(coordinates) else []
        confidence = scores[index] if index < len(scores) else []
        box = bounds[index] if index < len(bounds) else None
        pose = describe_pose(points, confidence, width, height, pipeline.KEYPOINT_CONFIDENCE, box)
        if pose is not None:
            rank = confidences[index] if index < len(confidences) else max(confidence, default=0)
            candidates.append((rank, pose))
    if not candidates:
        raise ValueError(TRACKING_LOST)
    if previous is None:
        return max(candidates, key=lambda pair: pair[0])[1]
    return min(candidates, key=lambda pair: (math.dist(previous, pair[1]['body_centre']), -pair[0]))[1]


def describe_pose(points, confidence, width, height, threshold, box=None):
    joints = [None] * 17
    for index, ((x, y), score) in enumerate(zip(points[:17], confidence)):
        if score >= threshold and 0 <= x < width and 0 <= y < height:
            joints[index] = [float(x / width), float(y / height)]

    if joints[11] is not None and joints[12] is not None:
        centre = midpoint(joints[11], joints[12])
        mode = 'Tracking hips'
    elif joints[5] is not None and joints[6] is not None:
        centre = midpoint(joints[5], joints[6])
        mode = 'Tracking upper body'
    else:
        visible = [(joints[index], weight * confidence[index]) for index, weight in TORSO_WEIGHTS.items()
                   if joints[index] is not None]
        if visible:
            total = sum(weight for _, weight in visible)
            centre = [sum(point[axis] * weight for point, weight in visible) / total for axis in (0, 1)]
            mode = 'Tracking upper body'
        else:
            centre = box_centre(box, width, height)
            if centre is None:
                return None
            mode = 'Tracking person body'
    return {'joints': joints, 'body_centre': centre, 'frame_size': [width, height], 'tracking_mode': mode}


def midpoint(left, right):
    return [(a + b) / 2 for a, b in zip(left, right)]


def box_centre(box, width, height):
    if box is None or len(box) != 4 or not all(math.isfinite(value) for value in box):
        return None
    left, top, right, bottom = box
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if left >= right or top >= bottom:
        return None
    return midpoint([left / width, top / height], [right / width, bottom / height])


def _svg(label, content, width, height):
    return (
        f'<svg role="img" aria-label="{label}" viewBox="0 0 {width} {height}" '
        f'width="100%" style="display:block;max-height:260px">'
        f'<rect width="{width}" height="{height}" rx="8" fill="#151515"/>'
        f'{content}</svg>'
    )


def pose_diagram(pose):
    if pose is None:
        return ''
    frame_width, frame_height = pose['frame_size']
    scale = 240 / max(frame_width, frame_height)
    width, height = frame_width * scale, frame_height * scale
    joints = pose['joints']
    lines = []
    for a, b in BODY_EDGES:
        if joints[a] is not None and joints[b] is not None:
            x1, y1 = joints[a]
            x2, y2 = joints[b]
            lines.append(f'<line x1="{x1 * width:.2f}" y1="{y1 * height:.2f}" '
                         f'x2="{x2 * width:.2f}" y2="{y2 * height:.2f}"/>')
    x, y = pose['body_centre']
    content = (
        f'<g fill="none" stroke="#f5f3f0" stroke-width="2.5" stroke-linecap="round">{"".join(lines)}</g>'
        f'<circle cx="{x * width:.2f}" cy="{y * height:.2f}" r="4" fill="#d9a475"/>'
    )
    return _svg('Captured body pose with the tracking anchor highlighted', content, width, height)
