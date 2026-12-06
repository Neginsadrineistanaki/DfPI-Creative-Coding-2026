"""Map camera-space body motion to the painting world's deformation controls."""

import math


REGIONS = {
    'FIELD': ('#945331', 'Stretch, tilt and thicken the ground and base surface.'),
    'RIBBONS': ('#176b77', 'Stretch, rotate and thicken the surrounding curved forms.'),
    'CREST': ('#97335d', 'Raise, stretch and tilt the focal folded form.'),
    'OPENING': ('#5146a0', 'Widen or deepen the central aperture by moving its bordering surfaces.'),
}
ZONES = tuple(REGIONS)
LEGACY_ZONES = {'Central Crest': 'CREST', 'Left Ribbon': 'RIBBONS',
                'Right Ribbon': 'RIBBONS', 'Central Opening': 'OPENING'}
LIGHTS = ('Key', 'Fill', 'Accent')
BODY_GAIN = 6
EMA_ALPHA = .45
NEUTRAL = {'scale': 1, 'opening': 1, 'height': 1, 'rotation': 0, 'tilt': 0, 'energy': 0}
LIMITS = {'scale': (.5, 3), 'opening': (.5, 2.8), 'height': (.5, 3.5),
          'rotation': (-35, 35), 'tilt': (-1, 1), 'energy': (0, 1)}


def offset_controls(base, target):
    controls = target.copy()
    for key, (low, high) in LIMITS.items():
        if key == 'energy':
            continue
        neutral = NEUTRAL[key]
        origin = clamp(base[key], low, high)
        delta = target[key] - neutral
        if delta >= 0:
            controls[key] = origin + delta * (high - origin) / (high - neutral)
        else:
            controls[key] = origin + delta * (origin - low) / (neutral - low)
    return controls


def axis_scale(signal, key):
    low, high = LIMITS[key]
    return 1 + signal * (high - 1 if signal >= 0 else 1 - low)


def dead_zone(value, threshold, full):
    if abs(value) <= threshold + 1e-9:
        return 0.0
    return math.copysign(clamp((abs(value) - threshold) / (full - threshold), 0, 1), value)


def interpolate_controls(current, target, fraction=EMA_ALPHA):
    return {key: target[key] if abs(target[key] - value) < .0001
            else round(value + fraction * (target[key] - value), 5)
            for key, value in current.items()}


def clamp(value, low, high):
    return min(high, max(low, value))


def shoulder_angle(pose):
    joints = pose.get('joints', ())
    if len(joints) <= 6 or joints[5] is None or joints[6] is None:
        return None
    left, right = sorted((joints[5], joints[6]))
    width, height = pose['frame_size']
    return math.degrees(math.atan2((right[1] - left[1]) * height, (right[0] - left[0]) * width))


def deformation_controls(start, current, energy):
    x, y = start['body_centre']
    current_x, current_y = current['body_centre']
    horizontal = dead_zone((current_x - x) * BODY_GAIN, .06, 1)
    vertical = dead_zone((y - current_y) * BODY_GAIN, .06, 1)
    energy = clamp(energy, 0, 1)
    angle = shoulder_angle(current)
    baseline = shoulder_angle(start)
    tilt = 0 if angle is None or baseline is None else dead_zone(angle - baseline, 3, 30)
    return {
        'scale': axis_scale(horizontal, 'scale'),
        'rotation': horizontal * LIMITS['rotation'][1],
        'opening': axis_scale(vertical, 'opening'),
        'height': axis_scale(vertical, 'height'),
        'energy': energy,
        'tilt': tilt,
    }


def snapshot_controls(start, end):
    start_width, start_height = start['frame_size']
    end_width, end_height = end['frame_size']
    if not math.isclose(start_width / start_height, end_width / end_height, rel_tol=.02):
        raise ValueError('The camera framing changed. Keep the same camera setup and capture both positions again.')
    displacement = math.dist(start['body_centre'], end['body_centre'])
    return deformation_controls(start, end, displacement / .45)
