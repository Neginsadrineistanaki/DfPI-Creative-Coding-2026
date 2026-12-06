"""Shared world locations and colour mapping for Studio and Blender."""

import colorsys

LIGHT_LOOKS = {
    'Key': ((1, .72, .43), (-3.5, -4.5, 5.5), (-.24, -.13), 1400, 3.5),
    'Fill': ((.52, .76, 1), (4.5, -.5, 4), (.27, .04), 850, 3),
    'Accent': ((.88, .52, 1), (0, 4, 3.4), (.03, .33), 320, 2),
}

BUILD_POINTS = {
    'FRONT LEFT': (-.28, -.34),
    'FRONT RIGHT': (.28, -.34),
    'CENTRE': (0, 0),
    'BACK LEFT': (-.30, .29),
    'BACK RIGHT': (.30, .29),
}

COLOUR_MODES = (
    ('Near silence', 0, 'Desaturated greys'),
    ('Quiet sound', .34, 'Original painting palette'),
    ('Normal voice', .72, 'Stronger saturation'),
    ('Loud voice', 1, 'Maximum saturation and soft glow'),
)


def build_position(point, layout):
    x, y = BUILD_POINTS[point]
    return (x * layout['width'], y * layout['depth'], 0)


def colour_mode(level):
    if level < .15:
        return COLOUR_MODES[0][0]
    if level < .55:
        return COLOUR_MODES[1][0]
    if level < .87:
        return COLOUR_MODES[2][0]
    return COLOUR_MODES[3][0]


def sound_colour(rgb, level):
    hue, saturation, value = colorsys.rgb_to_hsv(*rgb)
    gain = level / .34 if level <= .34 else 1 + .65 * (level - .34) / .66
    lift = .20 * max(0, level - .55) / .45
    return colorsys.hsv_to_rgb(hue, min(1, saturation * gain), value + (1 - value) * lift)


def cool_painting_colour(rgb):
    """Carry the painting's lightness and chroma into a blue-violet range."""
    hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
    return colorsys.hls_to_rgb(.57 + .16 * hue, lightness, .28 + .64 * saturation)
