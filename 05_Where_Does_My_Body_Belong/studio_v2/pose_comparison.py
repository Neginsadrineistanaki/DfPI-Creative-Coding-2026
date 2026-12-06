"""Presentation-only comparison of the two poses already chosen by Stage 1."""

import json
import math

from .paintings import _pose_rows


CONFIDENCE = .25
SHOULDERS = (5, 6)
HIPS = (11, 12)
ARMS = ((5, 9), (6, 10))
LOWER_BODY = {13, 14, 15, 16}
JOINTS = set(range(5, 13))
CONNECTIONS = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


def visible_points(points, confidences):
    visible = {}
    for i, (point, confidence) in enumerate(zip(points[:17], confidences)):
        if point is None or len(point) != 2 or confidence is None or not math.isfinite(confidence):
            continue
        x, y = point
        if confidence >= CONFIDENCE and all(math.isfinite(value) for value in point) and (x, y) != (0, 0):
            visible[i] = (x, y)
    return visible


def midpoint(pose, pair):
    return tuple((first + second) / 2 for first, second in zip(*(pose[i] for i in pair)))


def normalize_pair(user, painting):
    poses = (user, painting)
    if not all(set(SHOULDERS) <= pose.keys() for pose in poses):
        return None
    use_torso = all(set(HIPS) <= pose.keys() for pose in poses)
    normalized = []
    for pose in poses:
        origin = midpoint(pose, SHOULDERS)
        scale = (math.dist(origin, midpoint(pose, HIPS)) if use_torso
                 else math.dist(*(pose[i] for i in SHOULDERS)))
        if scale <= 0:
            return None
        normalized.append({i: ((x - origin[0]) / scale, (y - origin[1]) / scale)
                           for i, (x, y) in pose.items()})
    return tuple(normalized)


def similarities(user, painting):
    poses = (user, painting)
    ranked = []

    def compare(label, difference, tolerance):
        if difference <= tolerance:
            ranked.append((difference / tolerance, label))

    def angle_offsets(angles):
        return abs(math.remainder(angles[0] - angles[1], 360))

    angles = []
    for pose in poses:
        left, right = (pose[i] for i in SHOULDERS)
        angles.append(math.degrees(math.atan2(right[1] - left[1], right[0] - left[0])))
    compare('Similar shoulder angle', angle_offsets(angles), 20)

    if all(set(HIPS) <= pose.keys() for pose in poses):
        angles = []
        for pose in poses:
            shoulder_x, shoulder_y = midpoint(pose, SHOULDERS)
            hip_x, hip_y = midpoint(pose, HIPS)
            angles.append(math.degrees(math.atan2(shoulder_x - hip_x, hip_y - shoulder_y)))
        compare('Similar torso lean', angle_offsets(angles), 18)

    raised = []
    for shoulder, wrist in ARMS:
        if all(wrist in pose for pose in poses):
            lifts = [pose[shoulder][1] - pose[wrist][1] for pose in poses]
            if min(lifts) >= .12:
                raised.append(abs(lifts[0] - lifts[1]))
    if raised:
        compare('Similar raised-arm gesture', min(raised), .45)

    if all({9, 10} <= pose.keys() for pose in poses):
        spans = []
        for pose in poses:
            left, right = sorted(ARMS, key=lambda pair: pose[pair[0]][0])
            if pose[left[0]][0] - pose[left[1]][0] < .12 or pose[right[1]][0] - pose[right[0]][0] < .12:
                break
            spans.append(pose[right[1]][0] - pose[left[1]][0])
        if len(spans) == 2:
            compare('Similar open-arm silhouette', abs(spans[0] - spans[1]), .5)

    return [label for _, label in sorted(ranked, key=lambda item: item[0])[:3]]


def silhouettes(user, painting):
    upper_only = any(not (LOWER_BODY & pose.keys()) for pose in (user, painting))
    if upper_only:
        user, painting = ({i: point for i, point in pose.items() if i not in LOWER_BODY}
                          for pose in (user, painting))
    poses = normalize_pair(user, painting)
    if poses is None:
        return ''
    user, painting = poses
    matching = JOINTS & user.keys() & painting.keys()
    xs, ys = zip(*user.values(), *painting.values())
    scale = min(88 / max(max(xs) - min(xs), .01), 108 / max(max(ys) - min(ys), .01))
    center_x, center_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2

    def figure(pose, role, label):
        points = {i: (50 + (x - center_x) * scale, 60 + (y - center_y) * scale)
                  for i, (x, y) in pose.items()}
        lines = []
        for start, end in CONNECTIONS:
            if start in points and end in points:
                x1, y1 = points[start]
                x2, y2 = points[end]
                lines.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" pathLength="1"/>')
        dots = [f'<circle cx="{points[i][0]:.2f}" cy="{points[i][1]:.2f}" r="2"/>'
                for i in sorted(matching)]
        return (f'<figure class="studio-pose-{role}"><svg viewBox="0 0 100 120" aria-hidden="true" '
                f'focusable="false">{"".join(lines + dots)}</svg><figcaption>{label}</figcaption></figure>')

    highlights = similarities(user, painting)
    labels = ('<ul>' + ''.join(f'<li>{label}</li>' for label in highlights) + '</ul>') if highlights else ''
    note = '<p>Upper-body comparison — lower body was not visible.</p>' if upper_only else ''
    return (
        '<section class="studio-pose-comparison" aria-label="Pose comparison"><h3>Pose comparison</h3>'
        '<div class="studio-pose-pair">'
        + figure(user, 'user', 'Your pose') + figure(painting, 'painting', 'Painting figure')
        + '</div>' + note + labels
        + '<details><summary>How is this compared?</summary>'
          '<p>The comparison uses the visible body landmarks and normalized pose geometry.</p></details></section>'
    )


def pose_comparison(painting, participant):
    if not painting or not participant or participant.get('pose_similarity') is None:
        return ''
    reference_id = participant.get('reference_pose_id')
    if not reference_id:
        return ''
    for row in _pose_rows():
        if (row['filename'], row['pose_id']) == (painting['filename'], reference_id):
            # The reference and photo pixel landmarks share an isotropic drawing frame
            # after normalization. This avoids distortion from different image aspect ratios.
            return silhouettes(
                visible_points(participant.get('keypoints_px', ()), participant.get('keypoint_confidences', ())),
                visible_points(json.loads(row['keypoints_json']), json.loads(row['keypoint_confidences_json'])),
            )
    return ''
