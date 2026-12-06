import json
import tempfile
import unittest
from pathlib import Path
from uuid import UUID

from studio_v2.session import SessionStore, Stage


FIGURE = {'dataset_key': 'figure_paintings', 'filename': 'figure.jpg'}
ENVIRONMENT = {'dataset_key': 'human_absent_paintings', 'filename': 'room.jpg'}
PARTICIPANT = {'source': 'test fixture', 'keypoints_px': [[10, 20]]}
START = {'frame_size': [640, 480], 'body_centre': [.25, .5]}
END = {'frame_size': [640, 480], 'body_centre': [.5, .5]}


class SessionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.store = SessionStore(self.directory)

    def enter_created_world(self, session):
        with self.assertRaisesRegex(ValueError, 'Create the Blender world'):
            session.enter_world()
        session.world_file = 'world.blend'
        session.world_preview = 'preview.png'
        session.enter_world()

    def test_new_sessions_have_unique_ids_and_separate_files(self):
        first, second = self.store.create(), self.store.create()
        self.assertEqual(UUID(first.session_id).version, 4)
        self.assertNotEqual(first.session_id, second.session_id)
        self.assertEqual(first.current_stage, Stage.FIND_BODY)
        self.assertEqual(self.store.load(first.session_id), first)
        self.assertEqual(self.store.load(second.session_id), second)
        self.assertEqual(len(list(self.directory.glob('*.json'))), 2)

    def test_yes_skips_environment_and_continues_to_shared_space(self):
        session = self.store.create()
        session.record_match(FIGURE, PARTICIPANT)
        self.assertEqual(session.current_stage, Stage.DECIDE_WORLD)
        session.decide(True)
        self.assertEqual(session.current_stage, Stage.ENTER_PAINTING)
        self.assertEqual(session.world_choice, 'accepted')
        self.assertEqual(session.chosen_world, FIGURE)
        self.assertIsNone(session.selected_environment_painting)
        self.enter_created_world(session)
        self.assertEqual(session.current_stage, Stage.WALK)
        self.assertEqual(session.entered_world, FIGURE)
        session.select_zone('CREST')
        session.record_walking_start(START)
        session.record_walking_end(END)
        for current, following in (
            (Stage.WALK, Stage.LIGHT),
            (Stage.LIGHT, Stage.SOUND),
            (Stage.SOUND, Stage.SCULPT),
            (Stage.SCULPT, Stage.INVITE),
        ):
            if current == Stage.LIGHT:
                with self.assertRaisesRegex(ValueError, 'explicitly skip'):
                    session.advance(current)
                session.light_control_status = 'skipped'
            if current == Stage.SCULPT:
                with self.assertRaisesRegex(ValueError, 'Grow and save'):
                    session.advance(current)
                session.hand_sculptures['HandSculpture_A_01'] = {'width': 1.5, 'complete': True}
            session.advance(current)
            self.assertEqual(session.current_stage, following)
        session.invite()
        self.assertEqual(session.current_stage, Stage.SHARED_SPACE)
        self.assertIsNone(session.participant_2)
        session.defer_build()
        self.assertEqual(session.blender_build_status, 'deferred')

    def test_no_requires_environment_and_retains_the_figure(self):
        session = self.store.create()
        session.record_match(FIGURE, PARTICIPANT)
        session.decide(False)
        self.assertEqual(session.current_stage, Stage.CHOOSE_WORLD)
        self.assertIsNone(session.chosen_world)
        with self.assertRaises(ValueError):
            session.select_environment(FIGURE)
        session.select_environment(ENVIRONMENT)
        self.assertEqual(session.current_stage, Stage.ENTER_PAINTING)
        self.assertEqual(session.world_choice, 'rejected')
        self.assertEqual(session.chosen_world, ENVIRONMENT)
        self.assertEqual(session.selected_figure_painting, FIGURE)
        self.enter_created_world(session)
        self.assertEqual(session.entered_world, ENVIRONMENT)

    def test_repeated_or_out_of_order_actions_are_rejected(self):
        session = self.store.create()
        for action in (session.invite, session.defer_build, lambda: session.decide(True)):
            with self.assertRaises(ValueError):
                action()
        session.record_match(FIGURE, PARTICIPANT)
        session.decide(True)
        self.enter_created_world(session)
        with self.assertRaises(ValueError):
            session.enter_world()
        self.assertEqual(session.current_stage, Stage.WALK)

    def test_snapshots_require_order_and_recapture_resets_the_end_pose(self):
        session = self.store.create()
        session.record_match(FIGURE, PARTICIPANT)
        session.decide(True)
        self.enter_created_world(session)
        session.select_zone('CREST')
        with self.assertRaisesRegex(ValueError, 'starting position first'):
            session.record_walking_end(END)
        with self.assertRaisesRegex(ValueError, 'both positions'):
            session.advance(Stage.WALK)
        session.record_walking_start(START)
        session.record_walking_end(END)
        self.assertGreater(session.zone_deformations['CREST']['scale'], 1.2)
        self.assertGreater(session.zone_deformations['CREST']['energy'], .5)
        self.store.save(session)
        self.assertEqual(self.store.load(session.session_id), session)
        session.record_walking_start(END)
        self.assertIsNone(session.walking_end)
        self.assertEqual(session.walking_start, END)

    def test_phase_one_session_at_walking_keeps_its_chosen_world(self):
        session = self.store.create()
        path = self.directory / f'{session.session_id}.json'
        data = json.loads(path.read_text())
        data.pop('entered_world')
        data.update(current_stage=Stage.WALK, selected_figure_painting=FIGURE, world_choice='accepted')
        path.write_text(json.dumps(data))
        restored = self.store.load(session.session_id)
        self.assertEqual(restored.entered_world, FIGURE)
        self.assertIsNone(restored.walking_start)

    def test_previous_path_session_drops_global_deformation_and_retains_progress(self):
        session = self.store.create()
        path = self.directory / f'{session.session_id}.json'
        data = json.loads(path.read_text())
        data.pop('movement_captured')
        data.update(walking_start=START, walking_end=END,
                    walking_path=[START['body_centre'], END['body_centre']],
                    space_completion_value=.25, deformation={'scale': 2.5})
        path.write_text(json.dumps(data))

        restored = self.store.load(session.session_id)
        self.assertEqual(restored.zone_deformations, {})
        self.assertTrue(restored.movement_captured)
        self.store.save(restored)
        self.assertNotIn('walking_path', json.loads(path.read_text()))

    def test_save_and_load_all_session_fields(self):
        session = self.store.create()
        session.record_match(FIGURE, PARTICIPANT)
        session.decide(False)
        session.select_environment(ENVIRONMENT)
        session.participant_2 = {'source': 'test fixture'}
        session.zone_deformations = {'CREST': {'scale': 1.2}}
        session.light_openness = {'Fill': .5}
        session.sculpture_sequence = 1
        session.hand_sculptures = {'HandSculpture_A_01': {'width': 1.5, 'complete': True}}
        self.store.save(session)
        path = self.directory / f'{session.session_id}.json'
        self.assertEqual(json.loads(path.read_text())['current_stage'], Stage.ENTER_PAINTING.value)
        self.assertEqual(SessionStore(self.directory).load(session.session_id), session)
        self.assertEqual(list(self.directory.iterdir()), [path])

    def test_invalid_or_missing_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.load('../outside')
        with self.assertRaises(FileNotFoundError):
            self.store.load('00000000-0000-0000-0000-000000000000')


if __name__ == '__main__':
    unittest.main()
