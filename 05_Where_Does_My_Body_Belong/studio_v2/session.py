"""Persist the guided experience independently of Studio and Blender."""

import json
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4

from .deformation import LEGACY_ZONES, LIGHTS, NEUTRAL, ZONES, deformation_controls, interpolate_controls, offset_controls, snapshot_controls
from .spatial import BUILD_POINTS


class Stage(IntEnum):
    FIND_BODY = 1
    DECIDE_WORLD = 2
    CHOOSE_WORLD = 3
    ENTER_PAINTING = 4
    WALK = 5
    LIGHT = 6
    SOUND = 7
    SCULPT = 8
    INVITE = 9
    SHARED_SPACE = 10


STAGE_TITLES = (
    'Find My Painted Body',
    'Do I Want This World?',
    'Choose Another World',
    'Enter the Painting',
    'Move to Shape a Zone',
    'Set the Light',
    'Colour the World with Sound',
    'Sculpt the World with Your Hands',
    'Invite Another Body',
    'Build Shared Space',
)

NEXT_STAGE = {
    Stage.WALK: Stage.LIGHT,
    Stage.LIGHT: Stage.SOUND,
    Stage.SOUND: Stage.SCULPT,
    Stage.SCULPT: Stage.INVITE,
}


@dataclass
class Session:
    session_id: str
    current_stage: Stage = Stage.FIND_BODY
    selected_figure_painting: dict | None = None
    selected_environment_painting: dict | None = None
    world_choice: str | None = None
    participant_1: dict | None = None
    participant_2: dict | None = None
    selected_light: str | None = None
    light_openness: dict = field(default_factory=dict)
    sound_colour_intensity: float | None = None
    sound_save_pending: bool = False
    sound_microphone_unavailable: bool = False
    sound_note: str = ''
    light_control_status: str = 'pending'
    light_control_note: str = ''
    hand_sculptures: dict = field(default_factory=dict)
    sculpture_sequence: int = 0
    build_points: dict = field(default_factory=dict)
    sculpture_save_pending: str | None = None
    sculpting_unavailable: bool = False
    sculpting_note: str = ''
    blender_build_status: str = 'not_requested'
    entered_world: dict | None = None
    walking_start: dict | None = None
    walking_end: dict | None = None
    walking_base: dict = field(default_factory=lambda: dict(NEUTRAL))
    selected_zone: str | None = None
    second_zone: str | None = None
    zone_deformations: dict = field(default_factory=dict)
    movement_captured: bool = False
    world_layout: dict | None = None
    world_file: str | None = None
    world_preview: str | None = None
    world_error: str | None = None
    movement_save_pending: bool = False
    movement_save_note: str = ''
    parent_session_id: str | None = None
    body_b_id: str | None = None
    participant_view: str = 'A'
    completed_preview: str | None = None
    shared_world_file: str | None = None

    @property
    def participant_slot(self):
        return 'B' if self.parent_session_id else 'A'

    @property
    def chosen_world(self):
        if self.world_choice == 'accepted':
            return self.selected_figure_painting
        return self.selected_environment_painting

    def _require(self, stage):
        if self.current_stage != stage:
            raise ValueError('This action is unavailable at the current stage.')

    def record_match(self, painting, participant):
        self._require(Stage.FIND_BODY)
        if painting.get('dataset_key') != 'figure_paintings' or not participant:
            raise ValueError('A figure match and participant record are required.')
        self.selected_figure_painting = painting
        self.participant_1 = participant
        self.current_stage = Stage.DECIDE_WORLD

    def decide(self, accepted):
        self._require(Stage.DECIDE_WORLD)
        self.world_choice = 'accepted' if accepted else 'rejected'
        self.current_stage = Stage.ENTER_PAINTING if accepted else Stage.CHOOSE_WORLD

    def select_environment(self, painting):
        self._require(Stage.CHOOSE_WORLD)
        if not painting or painting.get('dataset_key') != 'human_absent_paintings':
            raise ValueError('Choose a painting from the human-absent catalogue.')
        self.selected_environment_painting = painting
        self.current_stage = Stage.ENTER_PAINTING

    def enter_world(self):
        self._require(Stage.ENTER_PAINTING)
        if not self.chosen_world:
            raise ValueError('Choose a painting before entering the world.')
        if not self.world_file or not self.world_preview or self.world_error:
            raise ValueError('Create the Blender world before continuing to Stage 5.')
        self.entered_world = self.chosen_world.copy()
        self.current_stage = Stage.WALK

    @property
    def active_zone(self):
        return self.selected_zone

    def select_zone(self, zone):
        self.require_body_stage()
        if zone not in ZONES:
            raise ValueError('Select a region in the Control Map.')
        if self.active_zone == zone:
            return
        self.selected_zone = zone
        self.walking_start = self.walking_end = None

    def require_body_stage(self):
        if self.current_stage != Stage.WALK:
            raise ValueError('Body control is unavailable at the current stage.')

    def require_zone(self):
        self.require_body_stage()
        if self.active_zone not in ZONES:
            raise ValueError('Select a region in the Control Map before starting body control.')
        return self.active_zone

    def reset_zones(self, *, all_zones=False):
        self.require_body_stage()
        if all_zones:
            self.zone_deformations.clear()
        else:
            self.zone_deformations.pop(self.require_zone(), None)
        self.walking_start = self.walking_end = None

    def select_light(self, light):
        self._require(Stage.LIGHT)
        if light not in LIGHTS:
            raise ValueError('Select a light in the Control Map.')
        self.selected_light = light

    @property
    def hand_light_value(self):
        return self.light_openness.get(self.selected_light)

    def record_walking_start(self, pose):
        self.require_zone()
        if not self.entered_world:
            raise ValueError('Enter a world before capturing your position.')
        self.walking_start = pose
        self.walking_end = None

    def record_walking_end(self, pose):
        zone = self.require_zone()
        if self.walking_start is None:
            raise ValueError('Capture your starting position first.')
        self.zone_deformations[zone] = snapshot_controls(self.walking_start, pose)
        self.walking_end = pose
        self.movement_captured = True

    @property
    def sculpt_slot(self):
        return self.participant_slot

    @property
    def selected_build_point(self):
        return self.build_points.get(self.sculpt_slot)

    @property
    def completed_sculptures(self):
        prefix = f'HandSculpture_{self.sculpt_slot}_'
        return {key: form for key, form in self.hand_sculptures.items()
                if key != self.sculpture_save_pending and key.startswith(prefix) and form.get('complete')}

    def select_build_point(self, point):
        if self.current_stage != Stage.SCULPT or point not in BUILD_POINTS:
            raise ValueError('Choose a valid point on the build map.')
        self.build_points[self.sculpt_slot] = point

    def begin_sculpture(self):
        self._require(Stage.SCULPT)
        self.sculpture_sequence += 1
        identifier = f'HandSculpture_{self.sculpt_slot}_{self.sculpture_sequence:02d}'
        self.hand_sculptures[identifier] = {
            'build_point': self.selected_build_point, 'sections': [], 'volume': 0, 'complete': False,
        }
        self.sculpture_save_pending = identifier
        return identifier

    def record_live_pose(self, pose, energy):
        zone = self.require_zone()
        if self.walking_start is None:
            self.walking_start = pose
            self.walking_base = self.zone_deformations.get(zone, NEUTRAL).copy()
            return
        self.walking_end = pose
        self.movement_captured = True
        target = offset_controls(self.walking_base, deformation_controls(self.walking_start, pose, energy))
        current = self.zone_deformations.get(zone, NEUTRAL)
        controls = interpolate_controls(current, target)
        if controls != current:
            self.zone_deformations[zone] = controls

    def advance(self, expected_stage):
        self._require(expected_stage)
        if self.current_stage not in NEXT_STAGE:
            raise ValueError('Complete the current step before continuing.')
        if self.current_stage == Stage.WALK and not self.movement_captured:
            raise ValueError('Move with live capture or capture both positions before continuing.')
        if self.current_stage == Stage.WALK and self.movement_save_pending:
            raise ValueError('Save the Blender world before continuing.')
        if self.current_stage == Stage.LIGHT and self.light_control_status not in ('complete', 'skipped'):
            raise ValueError('Finish light control or explicitly skip this stage.')
        if self.current_stage == Stage.SOUND and self.sound_save_pending:
            raise ValueError('Save your colour settings before continuing.')
        if self.current_stage == Stage.SCULPT and (self.sculpture_save_pending or (not self.completed_sculptures and not self.sculpting_unavailable)):
            raise ValueError('Grow and save a hand sculpture before continuing.')
        self.current_stage = NEXT_STAGE[self.current_stage]
        if self.current_stage == Stage.INVITE:
            self.walking_start = self.walking_end = None

    def invite(self):
        self._require(Stage.INVITE)
        if self.movement_save_pending:
            raise ValueError('Save the Blender world before continuing.')
        if self.sculpture_save_pending:
            raise ValueError('Save the sculpture before continuing.')
        self.current_stage = Stage.SHARED_SPACE

    def defer_build(self):
        self._require(Stage.SHARED_SPACE)
        self.blender_build_status = 'deferred'


class SessionStore:
    def __init__(self, directory):
        self.directory = Path(directory)

    def _path(self, session_id):
        if not isinstance(session_id, str) or str(UUID(session_id)) != session_id:
            raise ValueError('Invalid session ID.')
        return self.directory / f'{session_id}.json'

    def create(self, *, parent_session_id=None):
        session = Session(str(uuid4()), parent_session_id=parent_session_id)
        self.save(session)
        return session

    def save(self, session):
        destination = self._path(session.session_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.directory,
                                prefix='.session-', delete=False) as temporary:
            path = Path(temporary.name)
            try:
                json.dump(asdict(session), temporary, ensure_ascii=False, indent=2)
                temporary.write('\n')
                temporary.close()
                path.replace(destination)
            finally:
                path.unlink(missing_ok=True)

    def load(self, session_id):
        with self._path(session_id).open(encoding='utf-8') as source:
            data = json.load(source)
        if data['session_id'] != session_id:
            raise ValueError('Session ID does not match its file.')
        stage = data['current_stage']
        if 'sound_colour_intensity' not in data and stage >= 7:
            stage += 1
        data['current_stage'] = Stage(stage)
        data.pop('body_imprints', None)
        data.pop('imprint_pending', None)
        data.pop('yellow_object_trace', None)
        data.pop('walking_path', None)
        data.pop('space_completion_value', None)
        data.pop('deformation', None)
        old_light = data.pop('hand_light_value', None)
        if old_light is not None and 'light_openness' not in data:
            data['light_openness'] = {'Key': old_light}
        data.setdefault('movement_captured', data.get('walking_end') is not None)
        for field_name in ('selected_zone', 'second_zone'):
            zone = data.get(field_name)
            if zone in LEGACY_ZONES:
                data[field_name] = LEGACY_ZONES[zone]
        zones = data.get('zone_deformations', {})
        for old_name, region in LEGACY_ZONES.items():
            if old_name in zones:
                zones.setdefault(region, zones.pop(old_name))
        sculptures = data.get('hand_sculptures', {})
        for slot in ('A', 'B'):
            if slot not in sculptures:
                continue
            identifier = f'HandSculpture_{slot}_01'
            pending = data.get('sculpture_save_pending') == slot
            form = sculptures.pop(slot)
            sculptures.setdefault(identifier, {**form, 'complete': not pending})
            if pending:
                data['sculpture_save_pending'] = identifier
            point = sculptures[identifier].get('build_point')
            if point:
                data.setdefault('build_points', {}).setdefault(slot, point)
        slot = 'B' if data.get('parent_session_id') else 'A'
        prefix = f'HandSculpture_{slot}_'
        data['sculpture_sequence'] = max(
            [data.get('sculpture_sequence', 0), *(int(key[len(prefix):]) for key in sculptures if key.startswith(prefix))]
        )
        session = Session(**data)
        if 'entered_world' not in data and session.current_stage >= Stage.WALK and session.chosen_world:
            # Phase 1 used Continue to enter the chosen world.
            session.entered_world = session.chosen_world.copy()
        return session
