"""Hand gesture smoothing and volumetric growth for the painting world."""

import math
from dataclasses import dataclass, field

from .deformation import clamp
from .live import FrameCapture

SHOW_HANDS = 'Show one hand clearly to grow the sculpture.'


@dataclass
class SculptCapture(FrameCapture):
    tracker: object = None
    sculpture_id: str | None = None
    status: str = 'Waiting for webcam frames.'
    build_point: str | None = None
    origin_palm: list | None = None
    sections: list = field(default_factory=list)
    volume: float = 0
    openness: float | None = None
    distance: float | None = None
    energy: float = 0
    raw_palm: list | None = None
    palm: list | None = None
    last_hand_at: float | None = None
    last_section: dict | None = None
    interrupted: bool = False
    publish_pending: bool = False

    def observe(self, hands, now, layout):
        if not hands:
            self.status = SHOW_HANDS
            self.openness = self.distance = None
            self.energy = 0
            if self.last_hand_at is not None and now - self.last_hand_at > .75:
                self.interrupted = True
            return False

        if self.last_hand_at is not None and now - self.last_hand_at > .75:
            self.interrupted = True
        if self.interrupted:
            self.raw_palm = self.palm = self.last_section = None
            self.energy = 0
            self.interrupted = False
        hand = (min(hands, key=lambda item: math.dist(item['palm'], self.raw_palm))
                if self.raw_palm is not None else hands[0])
        palm = hand['palm']
        if self.raw_palm is not None and math.dist(palm, self.raw_palm) > .27:
            self.status = 'Sudden hand jump ignored. Move more slowly.'
            return False

        previous = self.palm
        self.raw_palm = palm
        self.palm = [old + .45 * (new - old) for old, new in zip(previous, palm)] if previous else list(palm)
        if previous is not None:
            elapsed = max(.15, now - self.last_hand_at)
            speed = math.dist(previous, self.palm) / elapsed
            self.energy += .55 * (clamp((speed - .02) / .50, 0, 1) - self.energy)
        self.last_hand_at = now
        openness = hand['openness']
        self.openness = openness if self.openness is None else self.openness + .4 * (openness - self.openness)
        distance = math.dist(hands[0]['palm'], hands[1]['palm']) if len(hands) >= 2 else None
        self.distance = (None if distance is None else distance if self.distance is None else
                         self.distance + .4 * (distance - self.distance))
        self.status = 'Tracking two hands.' if self.distance is not None else 'Tracking one hand.'
        x, y = self.palm
        if self.build_point:
            if self.origin_palm is None:
                self.origin_palm = list(self.palm)
            origin_x, origin_y = self.origin_palm
            position = [clamp((x - origin_x) * 3.8, -.9, .9),
                        clamp((origin_y - y) * 2.2, -.65, .65),
                        clamp(.65 + (origin_y - y) * 2 + .9 * self.energy, .38, 2.4)]
        else:
            # Older sessions stored their sections in world coordinates.
            position = [(x - .5) * layout['width'] * .85, (.5 - y) * layout['depth'] * .65, .5 + (1 - y) * 2.1]
        opening = clamp((self.distance or 0) / .65, 0, 1)
        section = {
            'position': position,
            'width': .70 + .95 * self.openness + 1.45 * opening + .32 * self.energy,
            'height': .38 + .80 * self.energy + .17 * (1 - y),
            'depth': .25 + .55 * self.energy,
            'softness': self.openness,
            'lean': clamp((hand['index'][0] - hand['wrist'][0]) * 2, -.5, .5),
            'start': self.last_section is None,
        }
        if self.last_section is None:
            self.last_section = section
            return False
        travel = math.dist(position, self.last_section['position'])
        if travel < .075:
            return False
        if self.last_section['start']:
            self.sections.append(self.last_section)
        self.sections.append(section)
        mean_area = sum(item['width'] * (item['height'] + .55 * item['depth'])
                        for item in (section, self.last_section)) / 2
        self.volume += math.pi / 4 * travel * mean_area
        self.last_section = section
        return True
