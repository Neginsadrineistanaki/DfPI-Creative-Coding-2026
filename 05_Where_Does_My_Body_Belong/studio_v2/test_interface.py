import base64
import re
import json
import os
import subprocess
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import unittest
from pathlib import Path
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr
import numpy as np
from gradio.state_holder import SessionState
from gradio.data_classes import FileData, ImageData
from PIL import Image
from starlette.testclient import TestClient

from studio_v2.app import main, make_app, read_stage_one_image
from studio_v2.live import BODY_CAMERA_UNAVAILABLE, normalize_frame
from studio_v2.paintings import FIGURES, ROOT, _pose_modules, figure_archive
from studio_v2.presentation import masthead, progress, selected_accent
from studio_v2.session import SessionStore, Stage
from studio_v2.test_hand import synthetic_hand
from studio_v2.test_sculpt import hand_at
from studio_v2.world import WorldBridge


class InterfaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = SessionStore(directory.name)
        self.bridge = Mock()
        self.bridge.status.return_value = 'Blender connected.'
        self.bridge.guide_visibility = {}
        self.bridge.region_targets.return_value = {'CREST': ['Folded Crest']}
        self.bridge.create.side_effect = lambda session: (
            str(self.store.directory / session.session_id / 'world.blend'),
            str(self.store.directory / session.session_id / 'preview.png'),
        )
        self.bridge.save.side_effect = lambda session, **options: session.world_file
        self.bridge.snapshot.side_effect = lambda session: str(self.store.directory / session.session_id / 'completed.png')
        self.bridge.save_shared.side_effect = lambda owner, guest: str(
            self.store.directory / owner.session_id / 'shared/world.blend')
        self.app = make_app(self.store, bridge=self.bridge)
        self.components = {
            component['id']: component for component in self.app.config['components']
        }
        self.match_event = self.button_event('Find my painted body')

    def button_event(self, label):
        if label in ('FIELD', 'RIBBONS', 'CREST', 'OPENING'):
            label = label.title()
        if label in ('FRONT LEFT', 'FRONT RIGHT', 'CENTRE', 'BACK LEFT', 'BACK RIGHT'):
            label = label.capitalize()
        component_id = next(
            key for key, component in self.components.items()
            if component['type'] == 'button' and component['props'].get('value') == label
        )
        return next(
            event for event in self.app.config['dependencies']
            if (component_id, 'click') in event['targets']
        )

    def click(self, label, identifier, *values):
        return self.app.fns[self.button_event(label)['id']].fn(identifier, *values)

    def create_after(self, label, identifier):
        decision = self.button_event(label)
        creation = next(event for event in self.app.config['dependencies']
                        if event['trigger_after'] == decision['id'])
        self.assertTrue(creation['trigger_only_on_success'])
        return self.app.fns[creation['id']].fn(identifier)

    def enter_sample(self, session, *, select=True):
        self.click('Use Saved Sample', session.session_id)
        self.click('Yes — enter this world', session.session_id)
        self.create_after('Yes — enter this world', session.session_id)
        self.click('Enter this world', session.session_id)
        if select:
            self.click('CREST', session.session_id)
            self.bridge.publish.reset_mock()

    def enter_lighting(self, session):
        self.enter_sample(session)
        saved = self.store.load(session.session_id)
        saved.record_walking_start({'frame_size': [640, 480], 'body_centre': [.25, .5], 'joints': [None] * 17})
        saved.record_walking_end({'frame_size': [640, 480], 'body_centre': [.5, .5], 'joints': [None] * 17})
        saved.advance(Stage.WALK)
        saved.select_light('Key')
        self.store.save(saved)
        return saved

    def stream_event(self):
        return next(event for event in self.app.config['dependencies']
                    if any(event_type == 'stream' for _, event_type in event['targets']))

    @staticmethod
    def webcam_payload():
        buffer = BytesIO()
        Image.new('RGB', (8, 6), 'black').save(buffer, format='JPEG')
        return {'url': 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()}

    async def test_launch_configures_white_theme_and_progress_css(self):
        with patch('sys.argv', ['studio_v2.app']), patch.object(gr.Blocks, 'launch') as launch:
            main()
        launch.assert_called_once()
        options = launch.call_args.kwargs
        self.assertIn('color-scheme: light', options['css'])
        self.assertIn('accent-color: var(--studio-accent)', options['css'])
        self.assertIn('max-width: 1440px', options['css'])
        self.assertIn('prefers-reduced-motion', options['css'])
        theme = options['theme'].to_dict()['theme']
        for suffix in ('', '_dark'):
            self.assertEqual(theme[f'body_background_fill{suffix}'], '#ffffff')
            self.assertEqual(theme[f'panel_background_fill{suffix}'], '#ffffff')
            self.assertEqual(theme[f'body_text_color{suffix}'], '#222222')
            self.assertEqual(theme[f'body_text_color_subdued{suffix}'], '#626262')
            self.assertEqual(theme[f'button_primary_background_fill{suffix}'], '#ffffff')
            self.assertEqual(theme[f'button_primary_border_color{suffix}'], theme['color_accent'])

    def test_installation_keeps_one_preview_per_column_and_body_actions_below_webcam(self):
        from studio_v2.presentation import CSS

        def layout_index(node, parent=None):
            yield node['id'], parent
            for child in node.get('children', ()):
                yield from layout_index(child, node['id'])

        parents = dict(layout_index(self.app.config['layout']))
        classes = {name: item['id'] for item in self.components.values()
                   for name in item['props'].get('elem_classes', ())}
        elements = {item['props'].get('elem_id'): item for item in self.components.values()}
        preview = elements['studio-world-render']['id']
        camera = elements['studio-v2-live-webcam']['id']
        self.assertEqual(parents[preview], classes['studio-preview-pane'])
        self.assertEqual(parents[camera], classes['studio-camera-media'])
        self.assertEqual(parents[classes['studio-zone-cards']], classes['studio-webcam-pane'])
        self.assertEqual(parents[classes['studio-preview-pane']], classes['studio-canvas'])
        self.assertEqual(parents[classes['studio-webcam-pane']], classes['studio-controls'])
        for label in ('Start Body Control', 'Stop Body Control'):
            self.assertEqual(parents[parents[self.button_event(label)['targets'][0][0]]],
                             classes['studio-webcam-pane'])
        self.assertEqual(sum(c['props'].get('streaming') is True for c in self.components.values()), 1)
        self.assertIn('aspect-ratio: 4 / 3', CSS)
        self.assertNotIn('position: absolute', CSS)
        self.assertIn('object-fit: cover', CSS)
        session = self.store.create()
        self.enter_sample(session)
        event = self.button_event('Start Body Control')
        result = self.click('Start Body Control', session.session_id)
        saved = self.store.load(session.session_id)
        self.assertEqual(result[event['outputs'].index(preview)], gr.update(value=saved.world_preview, visible=True))
        self.assertEqual(result[event['outputs'].index(camera)], gr.skip())
        self.assertFalse(any('studio-region-marker' in item for item in result if isinstance(item, str)))

    def test_interaction_column_stacks_and_grid_cards_have_room_to_wrap(self):
        from studio_v2.presentation import CSS

        self.assertIn('grid-template-columns: minmax(0, 1fr) minmax(0, .62fr)', CSS)
        self.assertIn('@media (max-width: 899px)', CSS)
        self.assertIn('overflow-x: hidden', CSS)
        self.assertIn('overflow-wrap: anywhere', CSS)
        self.assertIn('min-height: 64px', CSS)
        self.assertIn('padding: 8px 12px', CSS)
        self.assertIn('gap: 16px', CSS)
        self.assertIn('[hidden], .hidden, .hide', CSS)
        self.assertIn('.studio-card:focus-visible', CSS)
        self.assertIn('.studio-light-diagram { grid-template-columns: minmax(0, 1fr)', CSS)
        cards = CSS.split('/* Shared presentation for the interactive stages.', 1)[1]
        for rule in ('display: flex', 'align-items: center', 'justify-content: center', 'text-align: center',
                     'gap: 12px', 'background: #fffdf9', 'border: 1px solid var(--tool-border)'):
            self.assertIn(rule, cards)

    def test_gallery_serves_one_workspace_and_only_active_layout_groups(self):
        from studio_v2.presentation import CSS, build_theme

        self.app.theme = build_theme()
        self.app.css = CSS
        self.app.config = self.app.get_config_file()
        with TestClient(self.app.app) as client:
            page = client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.text.count('<gradio-app'), 1)
        self.assertIn('studio-exhibit', page.text)
        self.assertIn('studio-technical', page.text)

        start_stage = self.store.create()
        self.enter_sample(start_stage)
        identifier = start_stage.session_id
        session = self.store.load(identifier)
        states = ((Stage.WALK, 'FIELD', 4), (Stage.LIGHT, 'Key', 3), (Stage.SOUND, 'Start Sound Control', 0),
                  (Stage.SCULPT, 'CENTRE', 5), (Stage.SHARED_SPACE, 'Save shared world', 0))

        def visible_components(node, updates):
            item = self.components.get(node['id'], {})
            props = {**item.get('props', {}), **updates.get(node['id'], {})}
            if props.get('visible') is False:
                return
            if item:
                yield item['type'], props
            for child in node.get('children', ()):
                yield from visible_components(child, updates)

        for stage, button, cards in states:
            with self.subTest(stage=stage):
                session.current_stage = stage
                self.store.save(session)
                event = self.button_event(button)
                result = self.click(button, identifier)
                updates = {index: value for index, value in zip(event['outputs'], result)
                           if isinstance(value, dict)}
                visible = tuple(visible_components(self.app.config['layout'], updates))
                classes = [name for _, props in visible for name in props.get('elem_classes', ())]
                self.assertEqual(classes.count('studio-card'), cards)
                self.assertEqual(classes.count('studio-technical'), 1)
                self.assertEqual(classes.count('studio-camera-media'), int(stage in (Stage.WALK, Stage.LIGHT, Stage.SCULPT)))
                self.assertEqual(classes.count('studio-preview-pane'), int(stage != Stage.SHARED_SPACE))
                self.assertEqual(classes.count('studio-status-card'), int(stage in (Stage.WALK, Stage.LIGHT, Stage.SCULPT)))
                self.assertEqual(classes.count('studio-scene-heading'), 1)

    def test_stage_cards_and_guides_are_independent_and_hidden_outside_their_stage(self):
        from studio_v2.presentation import CSS

        components = self.components
        card_labels = {c['props']['value'] for c in components.values()
                       if c['type'] == 'button' and 'studio-card' in c['props'].get('elem_classes', ())}
        expected = {'Field', 'Ribbons', 'Crest', 'Opening', 'Key', 'Fill', 'Accent',
                    'Front left', 'Front right', 'Centre', 'Back left', 'Back right'}
        self.assertEqual(card_labels, expected)
        cards = [c for c in components.values() if 'studio-card' in c['props'].get('elem_classes', ())]
        self.assertEqual(len(cards), 12)
        self.assertEqual(len({self.button_event(label)['id'] for label in card_labels}), 12)
        self.assertIn('white-space: normal', CSS)
        self.assertIn('overflow-wrap: anywhere', CSS)
        self.assertTrue(CSS.split('/* Living Archive */', 1)[0].rstrip().endswith('display: none !important; }'))

        toggle = next(c['id'] for c in components.values() if c['props'].get('label') == 'Show guide points')
        visibility = self.button_event('Start Body Control')['outputs']
        self.assertFalse(components[toggle]['props']['visible'])
        self.assertFalse(components[toggle]['props']['value'])
        event = next(d for d in self.app.config['dependencies'] if (toggle, 'input') in d['targets'])
        session = self.store.create()
        self.enter_sample(session)
        identifier = session.session_id
        before = self.store.load(identifier)
        self.assertEqual(self.app.fns[event['id']].fn(identifier, False), gr.update(value=False))
        self.assertFalse(self.bridge.guide_visibility[identifier])
        self.assertEqual(self.store.load(identifier), before)
        selection = self.click('CREST', identifier)
        self.assertEqual(selection[visibility.index(toggle)], gr.update(value=False, visible=True, interactive=True))

        # Inactive stage groups are explicitly hidden, including empty media wrappers.
        markup = next(str(val) for val in selection if isinstance(val, str) and 'data-stage-layout' in val)
        self.assertIn('data-stage-layout="walk"', markup)
        photo_input = next(c['id'] for c in components.values()
                           if c['props'].get('elem_id') == 'studio-v2-body-image')
        def ancestors(node, path=()):
            if node['id'] == photo_input:
                return path
            return next((result for child in node.get('children', ())
                         if (result := ancestors(child, (*path, node['id'])))), None)
        self.assertTrue(any(parent in visibility and selection[visibility.index(parent)] == gr.update(visible=False)
                            for parent in ancestors(self.app.config['layout'])))
        self.assertEqual(sum('Selected zone' in str(val) for val in selection), 1)

    def test_world_selection_shows_the_score_and_keeps_both_action_routes(self):
        figure = {'title': 'Test Painting', 'artist': 'Test Artist', 'path': 'test.jpg',
                  'dataset_key': 'figure_paintings', 'date': '1880', 'collection': 'Test Collection'}
        photo = np.zeros((8, 8, 3), dtype=np.uint8)
        callback = self.app.fns[self.match_event['id']].fn
        for label, next_stage in (('Yes — enter this world', Stage.ENTER_PAINTING),
                                  ('No — choose another world', Stage.CHOOSE_WORLD)):
            with self.subTest(label=label):
                session = self.store.create()
                with patch('studio_v2.app.match_upload', return_value=(figure, {'pose_similarity': .874})):
                    decision = callback(session.session_id, photo)
                self.assertIn('<cite>Test Painting</cite><span>Test Artist · 1880</span><small>Test Collection</small>', decision)
                self.assertTrue(any('<strong>87.4%</strong>' in item for item in decision if isinstance(item, str)))
                self.click(label, session.session_id)
                self.assertEqual(self.store.load(session.session_id).current_stage, next_stage)

    def test_pose_comparison_appears_with_the_matching_result_before_decision_actions(self):
        from bs4 import BeautifulSoup
        from studio_v2.paintings import sample_match
        from studio_v2.presentation import CSS, build_theme

        self.app.theme = build_theme()
        self.app.css = CSS
        self.app.config = self.app.get_config_file()
        with TestClient(self.app.app) as client:
            page = client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('studio-pose-comparison', page.text)

        def by_element(name):
            return next(c for c in self.components.values() if c['props'].get('elem_id') == name)

        comparison = by_element('studio-pose-comparison')
        score = by_element('studio-pose-similarity')
        self.assertFalse(comparison['props']['visible'])
        load = next(dependency for dependency in self.app.config['dependencies']
                    if any(kind == 'load' for _, kind in dependency['targets']))
        initial = self.app.fns[load['id']].fn()
        self.assertEqual(initial[load['outputs'].index(comparison['id'])], gr.update(value='', visible=False))
        painting, participant = sample_match()
        participant = {**participant, 'pose_similarity': .874, 'source': 'uploaded photo'}
        with patch('studio_v2.app.match_upload', return_value=(painting, participant)):
            result = self.app.fns[self.match_event['id']].fn(initial[0], np.zeros((5, 5, 3), dtype=np.uint8))
        output = dict(zip(self.match_event['outputs'], result))
        self.assertTrue(output[comparison['id']]['visible'])
        markup = BeautifulSoup(output[comparison['id']]['value'], 'html.parser')
        self.assertEqual([caption.get_text() for caption in markup.select('figcaption')],
                         ['Your pose', 'Painting figure'])
        self.assertFalse(markup.select('img'))
        self.assertIn('<strong>87.4%</strong>', output[score['id']])
        from studio_v2.archive import work_key
        masthead_html = output[by_element('studio-topbar')['id']]
        self.assertIn(f'data-matched-work="{work_key(painting)}"', masthead_html)
        self.assertIn('data-similarity="87.4%"', masthead_html)
        self.assertTrue(any(isinstance(value, str) and f'<cite>{painting["title"]}</cite>' in value
                            for value in output.values()))
        self.assertTrue(any(isinstance(value, dict) and value.get('visible')
                            and str(value.get('value', '')).endswith(painting['path'])
                            for value in output.values()))
        self.assertEqual(self.store.load(initial[0]).participant_1, participant)

        def containers(node):
            yield [child['id'] for child in node.get('children', [])]
            for child in node.get('children', []):
                yield from containers(child)
        siblings = next(ids for ids in containers(self.app.config['layout']) if comparison['id'] in ids)
        self.assertEqual(siblings[:3], [siblings[0], score['id'], comparison['id']])
        self.assertGreater(len(siblings), 3)
        self.assertIn('grid-template-columns: repeat(2, minmax(0, 1fr))', CSS)
        card = CSS.split('#studio-v2 .studio-pose-comparison {', 1)[1].split('}', 1)[0]
        self.assertNotIn('position:', card)
        self.assertIn('animation: none;', CSS.split('/* The matched pose result', 1)[1])

    def test_timeline_uses_selected_palette_and_masthead_reports_session(self):
        session = self.store.create()
        session.world_layout = {'palette': [[.6, .15, .13]]}
        red = selected_accent(session)
        session.world_layout = {'palette': [[.13, .25, .78]]}
        blue = selected_accent(session)
        self.assertNotEqual(red, blue)
        document = progress(session, blue)
        self.assertEqual(document.count('<progress'), 1)
        self.assertNotIn('<li', document)
        self.assertIn(f'--studio-accent: {blue}', document)
        event = next(item for item in self.app.config['dependencies']
                     if item['js'] and 'getVideoTracks' in item['js'])
        self.assertEqual(self.app.fns[event['id']].fn(session.session_id, 'preview'), gr.skip())
        session.current_stage = Stage.DECIDE_WORLD
        self.store.save(session)
        result = self.app.fns[event['id']].fn(session.session_id, 'preview')
        self.assertIn(session.session_id, result)
        self.assertIn('<dt>Blender</dt><dd>Connected', result)
        self.assertIn('<dt>Camera</dt><dd>Preview', result)
        self.assertIn('<dt>Microphone</dt><dd>Idle', result)

    def test_navigation_has_one_stage_counter_and_one_progress_line(self):
        session = self.store.create()
        session.current_stage = Stage.WALK
        document = progress(session)
        self.assertIn('aria-label="Stage 5 of 10" value="5" max="10"', document)
        self.assertNotIn('<details', document)
        self.assertNotIn('<li', document)
        header = masthead(Stage.WALK, archive=False)
        self.assertIn('>05 / 10</span>', header)
        self.assertNotIn('data-archive', header)

    def test_initial_load_and_stage_switch_keep_artwork_in_the_scene(self):
        load = next(item for item in self.app.config['dependencies'] if any(kind == 'load' for _, kind in item['targets']))
        result = self.app.fns[load['id']].fn()
        identifier = result[0]
        self.assertEqual(self.store.load(identifier).current_stage, Stage.FIND_BODY)
        self.assertIn(masthead(), result)
        discovery = next(c for c in self.components.values() if c['props'].get('elem_id') == 'studio-discovery-art')
        from studio_v2.archive import work_key

        self.assertIn(work_key(figure_archive()[1][0]), discovery['props']['value'])
        self.assertEqual(result[load['outputs'].index(discovery['id'])], gr.update(visible=True))
        sample = self.button_event('Use Saved Sample')
        next_scene = self.click('Use Saved Sample', identifier)
        self.assertIn(masthead(Stage.DECIDE_WORLD, archive=False), next_scene)
        matched = next(c for c in self.components.values()
                       if c['type'] == 'image' and c['props'].get('label') == 'Matched figure painting')
        self.assertTrue(next_scene[sample['outputs'].index(matched['id'])]['visible'])
        self.assertEqual(next_scene[sample['outputs'].index(discovery['id'])], gr.update(visible=False))

    def test_archive_assets_have_catalogue_captions_and_opaque_urls(self):
        from bs4 import BeautifulSoup
        from studio_v2.archive import display_title, work_key

        _, records = figure_archive()
        archive = next(c for c in self.components.values() if c['props'].get('elem_id') == 'studio-discovery-art')
        markup = archive['props']['value']
        tiles = BeautifulSoup(markup, 'html.parser').select('.studio-archive-tile')
        self.assertEqual([tile['data-work'] for tile in tiles], [work_key(record) for record in records])
        self.assertEqual(sum(tile['aria-pressed'] == 'true' for tile in tiles), 1)
        self.assertNotIn(str(ROOT), markup)
        self.assertNotRegex(markup, r'met_\d+\.jpg')
        with TestClient(self.app.app) as client:
            for index, (tile, record) in enumerate(zip(tiles, records)):
                url = tile.img['src']
                self.assertEqual(url, f'studio-archive/art/{work_key(record)}')
                caption = BeautifulSoup(tile.template.decode_contents(), 'html.parser')
                self.assertEqual(caption.cite.get_text(), display_title(record))
                for field in ('artist', 'date', 'collection'):
                    if record.get(field):
                        self.assertIn(record[field], caption.get_text())
                if index < 20:
                    response = client.get('/' + url)
                    self.assertEqual(response.status_code, 200)
                    with Image.open(BytesIO(response.content)) as artwork:
                        artwork.verify()
            self.assertEqual(client.get('/studio-archive/art/unknown').status_code, 404)

    def test_living_archive_markup_folders_controls_and_responsive_css(self):
        from bs4 import BeautifulSoup
        from studio_v2.archive import archive_drawer, archive_works, work_key
        from studio_v2.presentation import CSS

        by_id = {c['props'].get('elem_id'): c['props'] for c in self.components.values()}
        header = BeautifulSoup(by_id['studio-topbar']['value'], 'html.parser')
        opener = header.select_one('.studio-masthead button[data-open-archive]')
        self.assertEqual(opener.get_text(), 'OPEN THE LIVING ARCHIVE')
        props = by_id['studio-archive-host']
        markup = BeautifulSoup(props['value'], 'html.parser')
        dialog = markup.select_one('dialog')
        self.assertEqual(opener['aria-controls'], dialog['id'])
        self.assertFalse(dialog.has_attr('open'))
        self.assertEqual(dialog.select_one('[data-close]').get_text(), 'Close')
        self.assertEqual(dialog.select_one('[data-enter]').get_text(), 'Enter This World')
        self.assertTrue(dialog.select_one('input[type=search]'))
        self.assertEqual(dialog.select_one('[aria-pressed=true]').get_text(), 'All Works')
        index = json.loads(dialog.select_one('template').string)
        self.assertEqual(set(index), {work_key(work) for work in figure_archive()[1]})
        self.assertNotIn(str(ROOT), str(dialog))
        self.assertNotRegex(str(dialog), r'met_\d+\.jpg')
        self.assertNotRegex(dialog.get_text(), r'\b212\b')
        for component in self.components.values():
            if component['type'] == 'html':
                self.assertNotRegex(str(component['props'].get('value')), r'212\s+(?:works|paintings)')
        keys = list(archive_works())
        sample = {keys[0]: {**archive_works()[keys[0]], 'figures': 0, 'pose': [],
                            'artist': '', 'period': '', 'collection': ''}}
        with patch('studio_v2.archive.archive_works', return_value=sample):
            sparse = BeautifulSoup(archive_drawer(), 'html.parser')
        self.assertEqual([node['data-folder'] for node in sparse.select('[data-folder]')], ['all'])

        javascript = props['js_on_load']
        for fragment in ('dialog.showModal()', 'dialog.close()', 'inFolder(work)',
                         'results.slice(page * pageSize', 'wallTile?.click()', 'action.click()',
                         "addEventListener('pointerenter'", "addEventListener('focus'"):
            self.assertIn(fragment, javascript)
        self.assertNotRegex(javascript, r'location\.|window\.open')
        self.assertIn('close', javascript)
        css = CSS.split('/* Living Archive */', 1)[1]
        self.assertIn('minmax(9rem, 1fr) minmax(0, 4fr) minmax(11rem, 1.25fr)', css)
        self.assertIn('grid-template-columns: minmax(0, 1fr)', css)
        self.assertIn('padding: 32px 9%', css)
        self.assertIn('overflow: visible', css)
        hover = css.split('.studio-living-tile:is(:hover, :focus-visible) {', 1)[1].split('}', 1)[0]
        self.assertIn('transform: scale(1.24)', hover)
        self.assertIn('z-index: 10', hover)

    def test_living_archive_browser_script_interactions(self):
        from bs4 import BeautifulSoup

        executable = shutil.which('node')
        command = [executable] if executable else ['/usr/bin/osascript', '-l', 'JavaScript']
        if not Path(command[0]).is_file():
            self.skipTest('JavaScript runtime unavailable')
        props = next(c['props'] for c in self.components.values()
                     if c['props'].get('elem_id') == 'studio-archive-host')
        index = BeautifulSoup(props['value'], 'html.parser').select_one('template').string
        fixture = Path(__file__).with_name('test_archive_browser.js').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'archive-test.js'
            script.write_text(f'{fixture}\nexerciseArchive({index}, {json.dumps(props["js_on_load"])});',
                              encoding='utf-8')
            result = subprocess.run([*command, str(script)], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_archive_hover_previews_and_entry_uses_pinned_painting(self):
        archive = next(c for c in self.components.values() if c['props'].get('elem_id') == 'studio-discovery-art')
        javascript = archive['props']['js_on_load']
        for event in ('pointerenter', 'pointerleave', 'focus', 'click'):
            self.assertIn(f"addEventListener('{event}'", javascript)
        self.assertIn('hovered || focused || pinned', javascript)
        self.assertIn('dataset.pinned = pinned.dataset.work', javascript)
        self.assertIn("caption.replaceChildren(tile.querySelector('template').content.cloneNode(true))", javascript)
        self.assertIn("hovered = focused = null", javascript)
        self.assertIn("caption.style.setProperty('--preview-accent', tile.dataset.accent)", javascript)
        self.assertNotIn("image.decode()", javascript)
        self.assertNotIn('setInterval', javascript)
        self.assertNotIn('setTimeout', javascript)
        entry = self.button_event('Enter This World')
        self.assertIn('dataset.pinned', entry['js'])
        session = self.store.create()
        from studio_v2.archive import work_key
        from studio_v2.paintings import figure

        archive_input = self.app.blocks[entry['inputs'][1]]
        selected = archive_input.preprocess(work_key(figure('met_853198.jpg')))
        with patch('studio_v2.app.match_upload') as match:
            self.click('Enter This World', session.session_id, selected)
        match.assert_not_called()
        entered = self.store.load(session.session_id)
        self.assertEqual(entered.current_stage, Stage.ENTER_PAINTING)
        self.assertEqual(entered.chosen_world['filename'], 'met_853198.jpg')
        self.create_after('Enter This World', session.session_id)
        self.assertEqual(self.bridge.create.call_args.args[0].chosen_world['filename'], 'met_853198.jpg')

    def test_archive_caption_handles_missing_metadata(self):
        from studio_v2.presentation import artwork_caption

        self.assertEqual(artwork_caption({}), '<cite>Title unavailable</cite>')
        self.assertEqual(artwork_caption({'title': 'A < B', 'artist': '', 'date': None}),
                         '<cite>A &lt; B</cite>')

    def test_stage_one_wall_metadata_actions_and_responsive_grid(self):
        from bs4 import BeautifulSoup
        from studio_v2.presentation import CSS, build_theme

        load = next(event for event in self.app.config['dependencies'] if any(
            kind == 'load' for _, kind in event['targets']))
        result = self.app.fns[load['id']].fn()
        masthead = next(c for c in self.components.values() if c['props'].get('elem_id') == 'studio-topbar')
        for header in (masthead['props']['value'], result[load['outputs'].index(masthead['id'])]):
            self.assertIn('data-archive', header)
            self.assertNotIn('<dt>', header)

        self.app.theme = build_theme()
        self.app.css = CSS
        self.app.config = self.app.get_config_file()
        with TestClient(self.app.app) as client:
            response = client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn('studio-archive-wall', response.text)
        archive = next(c for c in self.components.values() if c['props'].get('elem_id') == 'studio-discovery-art')
        markup = BeautifulSoup(archive['props']['value'], 'html.parser')
        self.assertEqual(len(markup.select('.studio-archive-wall')), 1)
        self.assertFalse(markup.select('figure, figcaption, .studio-tile-caption'))
        pages = markup.select('.studio-archive-page')
        self.assertEqual(len(markup.select('.studio-archive-page:not([hidden]) .studio-archive-tile')), 20)
        self.assertTrue(all(16 <= len(page.select('button')) <= 24 for page in pages))
        self.assertTrue(all(tile.select_one('img') and tile.select_one('template')
                            for tile in markup.select('.studio-archive-tile')))
        self.assertTrue(all(tile.get('aria-label') for tile in markup.select('.studio-archive-tile')))
        self.assertEqual(len(markup.select('[data-archive-prev], [data-archive-next]')), 2)

        caption_components = [c for c in self.components.values() if c['type'] == 'html'
                              and 'class="studio-wall-details"' in str(c['props'].get('value'))]
        self.assertEqual(len(caption_components), 1)
        details = BeautifulSoup(caption_components[0]['props']['value'], 'html.parser')
        pinned = markup.select_one('.studio-archive-tile[aria-pressed="true"]')
        self.assertEqual(pinned['aria-label'], details.select_one('.studio-wall-caption cite').get_text())
        self.assertIn('Pose similarity', details.get_text())

        def ancestors(layout, path=()):
            yield layout['id'], path
            for child in layout.get('children', ()):
                yield from ancestors(child, (*path, layout['id']))
        ancestry = dict(ancestors(self.app.config['layout']))
        entry = next(c['id'] for c in self.components.values()
                     if 'studio-entry' in c['props'].get('elem_classes', ()))
        rail = next(c['id'] for c in self.components.values()
                    if 'studio-entry-rail' in c['props'].get('elem_classes', ()))
        self.assertIn(entry, ancestry[caption_components[0]['id']])
        self.assertIn(entry, ancestry[rail])
        actions = [self.button_event(label) for label in ('Enter This World', 'Use Camera', 'Upload Image', 'Use Saved Sample')]
        self.assertEqual(len({action['id'] for action in actions}), 4)
        self.assertEqual([self.components[action['targets'][0][0]]['props']['variant'] for action in actions],
                         ['primary', 'secondary', 'secondary', 'secondary'])
        self.assertTrue(all(rail in ancestry[action['targets'][0][0]] for action in actions))

        styles = CSS.split('/* Stage 1 archive wall', 1)[1].split('#studio-v2 .studio-participant-cards', 1)[0]
        for declaration in ('max-width: 1440px', 'minmax(0, 62fr) minmax(0, 38fr)',
                            'grid-auto-flow: row dense', 'grid-column: span 3', 'grid-row: span 2',
                            'grid-column: span 1', 'grid-template-columns: minmax(0, 1fr)',
                            'object-fit: cover', 'background: #fffcf7', 'background: var(--entry-fill)',
                            'overflow: visible !important', 'contain: none', 'padding-inline: 10%',
                            'align-items: center', 'justify-content: center', 'text-align: center',
                            'min-height: 64px'):
            self.assertIn(declaration, styles)
        hover = styles.split('.studio-archive-tile:is(:hover, :focus-visible) {', 1)[1].split('}', 1)[0]
        self.assertIn('transform: scale(1.24)', hover)
        self.assertIn('z-index: 10', hover)
        self.assertIn('box-shadow:', hover)
        self.assertIn('outline:', hover)
        self.assertNotIn('overflow: hidden', styles)
        self.assertNotRegex(hover, r'width:|height:|margin:|padding:|grid-')
        self.assertIn('@media (max-width: 899px)', styles)
        self.assertIn('@media (prefers-reduced-motion: reduce)', styles)
        self.assertIn('animation: none', styles)
        self.assertNotRegex(styles, r'(?<![-\w])height:\s*\d+(?:px|vh)')
        self.assertNotIn('position: absolute', styles)
        self.assertIn('overflow-x: hidden', CSS)

    def test_match_input_accepts_upload_and_webcam_capture(self):
        image = self.components[self.match_event['inputs'][1]]
        self.assertEqual(image['type'], 'image')
        self.assertEqual(set(image['props']['sources']), {'upload', 'webcam'})
        self.assertEqual(image['props']['type'], 'numpy')
        self.assertFalse(image['props']['streaming'])
        self.assertEqual(image['props']['placeholder'], 'Upload photo')
        self.assertFalse(image['props']['show_label'])
        self.assertEqual(len(self.button_event('Use Saved Sample')['inputs']), 1)
        camera = self.button_event('Use Camera')['js']
        upload = self.button_event('Upload Image')['js']
        self.assertIn("'camera' === 'camera'", camera)
        self.assertIn('button[aria-label="Capture from camera"]', camera)
        self.assertIn("'upload' === 'camera'", upload)
        self.assertIn('input[type="file"]', upload)

    def test_missing_image_reports_error_without_using_sample(self):
        session = self.store.create()
        callback = self.app.fns[self.match_event['id']].fn
        with patch('studio_v2.app.match_upload') as match, patch('studio_v2.app.sample_match') as sample:
            with self.assertRaisesRegex(gr.Error, 'Capture a webcam frame or upload a full-body photo'):
                callback(session.session_id, None)
        match.assert_not_called()
        sample.assert_not_called()
        self.assertEqual(self.store.load(session.session_id), session)

    def test_captured_or_uploaded_array_reaches_existing_matcher(self):
        session = self.store.create()
        callback = self.app.fns[self.match_event['id']].fn
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        painting = {
            'dataset_key': 'figure_paintings', 'path': 'figure.jpg',
            'title': 'Figure', 'artist': '',
        }
        with patch('studio_v2.app.match_upload', return_value=(painting, {'source': 'test'})) as match:
            callback(session.session_id, image)
        match.assert_called_once()
        self.assertIs(match.call_args.args[0], image)
        self.assertEqual(self.store.load(session.session_id).current_stage, Stage.DECIDE_WORLD)

    async def test_gradio_filedata_reaches_callback_and_decodes_standard_images(self):
        event = self.app.fns[self.match_event['id']]
        self.assertFalse(event.preprocess)
        with tempfile.TemporaryDirectory() as directory:
            for suffix in ('.jpg', '.jpeg', '.png'):
                with self.subTest(suffix=suffix):
                    path = Path(directory) / f'capture{suffix}'
                    Image.new('RGB', (4, 3)).save(path)
                    session = self.store.create()
                    state = SessionState(self.app)
                    state[event.inputs[0]._id] = session.session_id
                    payload = {'path': str(path), 'meta': {'_type': 'gradio.FileData'}}
                    args = await self.app.preprocess_data(event, [None, payload], state, explicit_call=True)
                    self.assertIsInstance(args[1], dict)
                    with patch('studio_v2.app.match_upload', return_value=(
                        {'dataset_key': 'figure_paintings', 'path': 'figure.jpg', 'title': 'Figure', 'artist': ''},
                        {'source': 'test'},
                    )) as match:
                        event.fn(*args)
                    np.testing.assert_array_equal(match.call_args.args[0], np.zeros((3, 4, 3), dtype=np.uint8))
                    self.assertEqual(self.store.load(session.session_id).current_stage, Stage.DECIDE_WORLD)

    def test_heic_and_heif_are_converted_before_matching(self):
        callback = self.app.fns[self.match_event['id']].fn
        painting = {'dataset_key': 'figure_paintings', 'path': 'figure.jpg', 'title': 'Figure', 'artist': ''}
        for name, payload in (
            ('capture.HEIC', {}),
            ('cached_upload', {'orig_name': 'capture.heif'}),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                session = self.store.create()
                path = Path(directory) / name
                path.touch()
                payload['path'] = str(path)

                def convert(command, **options):
                    self.assertEqual(command[:6], ['/usr/bin/sips', '-s', 'format', 'png', str(path), '--out'])
                    self.assertTrue(options['check'])
                    Image.new('RGB', (4, 3), 'red').save(command[-1])

                with patch('studio_v2.app.subprocess.run', side_effect=convert) as sips, \
                        patch('studio_v2.app.match_upload', return_value=(painting, {'source': 'test'})) as match:
                    callback(session.session_id, payload)
                sips.assert_called_once()
                self.assertFalse(Path(sips.call_args.args[0][-1]).exists())
                self.assertEqual(match.call_args.args[0][0, 0].tolist(), [255, 0, 0])
                self.assertEqual(self.store.load(session.session_id).current_stage, Stage.DECIDE_WORLD)

    def test_failed_heic_conversion_shows_readable_error(self):
        session = self.store.create()
        callback = self.app.fns[self.match_event['id']].fn
        with patch('studio_v2.app.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'sips')), \
                patch('studio_v2.app.match_upload') as match:
            with self.assertRaisesRegex(gr.Error, 'Could not convert this HEIC or HEIF image'):
                callback(session.session_id, {'path': 'capture.heic'})
        match.assert_not_called()
        self.assertEqual(self.store.load(session.session_id), session)

    def test_heic_uses_software_fallback_when_sips_output_is_unreadable(self):
        def convert(command, **options):
            Path(command[-1]).write_bytes(b'invalid image')

        def open_heif(path):
            self.assertEqual(path.name, 'capture.heic')
            return SimpleNamespace(to_pillow=lambda: Image.new('RGB', (4, 3), 'blue'))

        module = SimpleNamespace(open_heif=open_heif)
        with patch.dict('sys.modules', {'pillow_heif': module}), \
                patch('studio_v2.app.subprocess.run', side_effect=convert) as run:
            image = read_stage_one_image({'path': 'capture.heic'})
        run.assert_called_once()
        self.assertEqual(image[0, 0].tolist(), [0, 0, 255])

    def test_multi_person_frame_selects_highest_confidence_valid_pose(self):
        session = self.store.create()
        callback = self.app.fns[self.match_event['id']].fn
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        joints = [
            [50, 20], [45, 18], [55, 18], [40, 20], [60, 20],
            [40, 40], [60, 40], [35, 60], [65, 60], [30, 80], [70, 80],
            [43, 80], [57, 80], [42, 115], [58, 115], [40, 150], [60, 150],
        ]
        prediction = SimpleNamespace(
            keypoints=SimpleNamespace(
                xy=[[[x + offset, y] for x, y in joints] for offset in (0, 90, 180)],
                conf=[[1] * 9 + [0] + [1] * 7, [1] * 17, [0] * 5 + [1] * 12],
            ),
            boxes=SimpleNamespace(conf=[.99, .70, .90]),
        )
        pipeline, _ = _pose_modules()
        with patch.object(pipeline, 'predict_pose', return_value=prediction):
            callback(session.session_id, image)
        saved = self.store.load(session.session_id)
        self.assertEqual(saved.current_stage, Stage.DECIDE_WORLD)
        self.assertEqual(saved.participant_1['person_index'], 2)

    def test_missing_landmark_confidences_report_no_measurable_pose(self):
        session = self.store.create()
        callback = self.app.fns[self.match_event['id']].fn
        image = np.zeros((200, 300, 3), dtype=np.uint8)
        prediction = SimpleNamespace(
            keypoints=SimpleNamespace(xy=[[[20, 30]] * 17], conf=None),
            boxes=None,
        )
        pipeline, _ = _pose_modules()
        with patch.object(pipeline, 'predict_pose', return_value=prediction):
            with self.assertRaisesRegex(gr.Error, 'Show both shoulders'):
                callback(session.session_id, image)
        self.assertEqual(self.store.load(session.session_id), session)

    def test_enter_and_capture_callbacks_deform_the_world(self):
        session = self.store.create()
        sample = self.app.fns[self.button_event('Use Saved Sample')['id']].fn
        accept = self.app.fns[self.button_event('Yes — enter this world')['id']].fn
        enter = self.app.fns[self.button_event('Enter this world')['id']].fn
        sample(session.session_id)
        accept(session.session_id)
        self.assertIsNone(self.store.load(session.session_id).entered_world)
        with self.assertRaisesRegex(gr.Error, 'Create the Blender world'):
            enter(session.session_id)
        result = self.create_after('Yes — enter this world', session.session_id)
        created = self.store.load(session.session_id)
        self.assertEqual(created.current_stage, Stage.ENTER_PAINTING)
        self.assertIn('**World created**', result)
        self.assertIn(gr.update(value=created.world_preview, visible=True), result)
        self.assertIn(gr.update(value=created.world_file, visible=True), result)
        self.assertNotEqual(created.world_layout['figure_anchor'], [.5, .5])
        enter(session.session_id)
        self.click('CREST', session.session_id)
        self.click('Start Body Control', session.session_id)
        self.app.fns[self.camera_poll_event()['id']].fn(session.session_id, 'unavailable')

        start_event = self.button_event('Capture starting position')
        end_event = self.button_event('Capture ending position')
        camera = self.components[start_event['inputs'][1]]
        self.assertEqual(camera['props']['sources'], ['webcam'])
        self.assertFalse(camera['props']['streaming'])
        self.assertEqual(end_event['inputs'][1], camera['id'])
        self.assertEqual(start_event['outputs'][-1], camera['id'])

        start = {'joints': [[.2, .5]] * 17, 'body_centre': [.2, .5], 'frame_size': [640, 480]}
        end = {'joints': [[.5, .5]] * 17, 'body_centre': [.5, .5], 'frame_size': [640, 480]}
        start_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        end_frame = np.ones((480, 640, 3), dtype=np.uint8)
        with patch('studio_v2.app.snapshot_pose', side_effect=[start, end]) as estimate:
            first = self.app.fns[start_event['id']].fn(session.session_id, start_frame)
            final = self.app.fns[end_event['id']].fn(session.session_id, end_frame)
        self.assertIs(estimate.call_args_list[0].args[0], start_frame)
        self.assertIs(estimate.call_args_list[1].args[0], end_frame)
        self.assertIsNone(first[-1])
        self.assertIsNone(final[-1])
        combined = ' '.join(value for value in final if isinstance(value, str))
        self.assertEqual(combined.count('Captured body pose'), 2)
        readout = next(value['value'] for value in final if isinstance(value, dict)
                       and '**Selected zone**' in (value.get('value') or ''))
        self.assertIn('**Selected zone** · Crest', readout)
        self.assertIn('Body left to right<meter min="0" max="1" value="0.500"', readout)
        self.assertIn('Body top to bottom<meter min="0" max="1" value="0.500"', readout)
        self.assertNotIn('World scale:', readout)
        self.assertIn('Deformation amount<meter min="0" max="1" value="0.667"', readout)
        self.assertNotIn('polyline', combined)
        saved = self.store.load(session.session_id)
        self.assertEqual(saved.current_stage, Stage.WALK)
        self.assertEqual(saved.entered_world, saved.selected_figure_painting)
        self.assertEqual(self.bridge.save.call_args.args[0].zone_deformations, saved.zone_deformations)
        self.assertEqual(saved.zone_deformations['CREST']['rotation'], 35)

    def test_environment_creation_failure_stays_on_stage_four_and_can_retry(self):
        session = self.store.create()
        self.click('Use Saved Sample', session.session_id)
        self.click('No — choose another world', session.session_id)
        picker_id = next(component['id'] for component in self.components.values()
                         if component['props'].get('label') == 'Human-absent paintings')
        choose = next(event for event in self.app.config['dependencies']
                      if len(event['inputs']) == 2 and event['inputs'][1] == picker_id
                      and any(kind == 'click' for _, kind in event['targets']))
        self.app.fns[choose['id']].fn(session.session_id, 'met_10181.jpg')
        creation = next(event for event in self.app.config['dependencies'] if event['trigger_after'] == choose['id'])
        with patch.object(self.bridge, 'create', side_effect=RuntimeError('No active camera')):
            result = self.app.fns[creation['id']].fn(session.session_id)
        saved = self.store.load(session.session_id)
        self.assertEqual(saved.current_stage, Stage.ENTER_PAINTING)
        self.assertIsNone(saved.world_file)
        self.assertIn('The world could not be created. Check Technical details or retry.', result)
        self.assertTrue(any('<p>No active camera</p>' in value for value in result if isinstance(value, str)))
        retry_id = self.button_event('Retry Blender creation')['targets'][0][0]
        self.assertEqual(result[creation['outputs'].index(retry_id)], gr.update(visible=True))
        with self.assertRaisesRegex(gr.Error, 'Create the Blender world'):
            self.click('Enter this world', session.session_id)
        self.assertIn('**World created**', self.click('Retry Blender creation', session.session_id))
        self.click('Enter this world', session.session_id)
        self.assertEqual(self.store.load(session.session_id).current_stage, Stage.WALK)

    def test_walking_stream_processes_each_delivered_frame_and_keeps_sessions_separate(self):
        first = self.store.create()
        second = self.store.create()
        for session in (first, second):
            self.enter_sample(session)
        self.assertEqual(self.bridge.create.call_count, 2)
        self.bridge.publish.assert_not_called()
        initial_world = self.bridge.create.call_args.args[0]
        self.assertEqual(initial_world.session_id, second.session_id)
        self.assertEqual(len(initial_world.world_layout['palette']), 5)
        self.assertEqual(initial_world.chosen_world['filename'], 'met_10062.jpg')
        start_fn = self.app.fns[self.button_event('Start Body Control')['id']].fn
        stop_fn = self.app.fns[self.button_event('Stop Body Control')['id']].fn
        stream = self.stream_event()
        self.assertEqual(stream['stream_every'], .25)
        stream_fn = self.app.fns[stream['id']]
        self.assertNotEqual(stream_fn.concurrency_id,
                            self.app.fns[self.button_event('Stop Body Control')['id']].concurrency_id)
        camera = self.components[stream['inputs'][1]]
        self.assertEqual(camera['props']['sources'], ['webcam'])
        self.assertTrue(camera['props']['streaming'])
        frame = np.zeros((20, 20, 3), dtype=np.uint8)

        def pose(x):
            return {'joints': [[x, .5]] * 17, 'body_centre': [x, .5], 'frame_size': [20, 20],
                    'tracking_mode': 'Tracking upper body'}

        with patch('studio_v2.app.time.monotonic', return_value=0) as clock, \
                patch('studio_v2.app.live_pose', side_effect=[pose(.2), pose(.2), pose(.201), pose(.5), pose(.7)]) as infer:
            start_fn(first.session_id)
            start_fn(second.session_id)
            self.bridge.publish.reset_mock()
            stream_fn.fn(first.session_id, frame)
            clock.return_value = .1
            stream_fn.fn(first.session_id, frame)
            clock.return_value = .25
            stream_fn.fn(first.session_id, frame)
            clock.return_value = .5
            stream_fn.fn(first.session_id, frame)
            stream_fn.fn(second.session_id, frame)
            self.assertEqual(infer.call_count, 5)
            self.assertEqual(infer.call_args_list[1].args[1], [.2, .5])
            self.assertIsNone(infer.call_args_list[-1].args[1])
            self.assertEqual(self.bridge.publish.call_count, 5)
            with patch.object(self.bridge, 'save', side_effect=RuntimeError('Disk full')):
                failed = stop_fn(first.session_id)
            self.assertTrue(self.store.load(first.session_id).movement_save_pending)
            self.assertTrue(any('Disk full' in output for output in failed if isinstance(output, str)))
            clock.return_value = 1
            stream_fn.fn(first.session_id, frame)
            self.assertEqual(infer.call_count, 5)
            stop_fn(first.session_id)
            self.bridge.save.assert_called_once()
            self.assertFalse(self.store.load(first.session_id).movement_save_pending)

        saved = self.store.load(first.session_id)
        self.assertEqual(saved.walking_start['body_centre'], [.2, .5])
        np.testing.assert_allclose(saved.walking_end['body_centre'], [.5, .5])
        self.assertEqual(self.bridge.publish.call_args_list[-2].args[0].zone_deformations, saved.zone_deformations)
        self.assertGreater(saved.zone_deformations['CREST']['scale'], 1.85)
        self.assertEqual(self.store.load(second.session_id).walking_start['body_centre'], [.7, .5])

    async def test_gradio_stream_delivers_inline_jpeg_and_reports_each_stage(self):
        session = self.store.create()
        self.enter_sample(session)
        stream = self.stream_event()
        event = self.app.fns[stream['id']]
        start = self.button_event('Start Body Control')
        frontend_start = next(dep for dep in self.app.config['dependencies'] if dep['trigger_after'] == start['id'])
        self.assertIn('button.click()', frontend_start['js'])
        self.assertEqual(stream['connection'], 'stream')
        self.assertEqual(stream['trigger_mode'], 'multiple')
        self.assertTrue(stream['queue'])
        self.assertFalse(event.preprocess)
        capture_state = SessionState(self.app)
        capture_state[event.inputs[0]._id] = session.session_id
        payload = self.webcam_payload()
        pose = {'joints': [[.25, .5]] * 17, 'body_centre': [.25, .5], 'frame_size': [8, 6],
                'tracking_mode': 'Tracking hips'}

        with patch('studio_v2.app.live_pose', return_value=pose) as infer:
            await self.app.process_api(event, [None, payload], state=capture_state)
            infer.assert_not_called()
            starting = self.click('Start Body Control', session.session_id)
            self.assertTrue(any('Calibrating neutral position…' in (item.get('value') or '')
                                for item in starting if isinstance(item, dict)))
            self.bridge.publish.reset_mock()
            response = await self.app.process_api(event, [None, payload], state=capture_state)
            np.testing.assert_array_equal(infer.call_args.args[0], np.zeros((6, 8, 3), dtype=np.uint8))
            status = response['data'][-1]
            self.assertIn('**Webcam frames received** · 1', status)
            self.assertIn('**Tracking mode** · Tracking hips', status)
            self.assertIn('**Blender updates sent** · 1', status)
            self.assertIn('Move your body left, right, up, or down.', response['data'][2]['value'])
            self.assertEqual(self.store.load(session.session_id).walking_start['body_centre'], [.25, .5])
            self.bridge.publish.assert_called_once()
            self.bridge.save.assert_not_called()
            self.click('Stop Body Control', session.session_id)
            await self.app.process_api(event, [None, payload], state=capture_state)
            infer.assert_called_once()
            self.bridge.publish.assert_called_once()
            self.bridge.save.assert_called_once()

    def test_received_frame_without_pose_shows_framing_help(self):
        session = self.store.create()
        self.enter_sample(session)
        self.click('Start Body Control', session.session_id)
        self.bridge.publish.reset_mock()
        stream = self.app.fns[self.stream_event()['id']].fn
        with patch('studio_v2.app.live_pose', side_effect=ValueError('No body detected')):
            result = stream(session.session_id, self.webcam_payload())
        self.assertIn('**Webcam frames received** · 1', result[-1])
        self.assertIn('**Tracking mode** · Move partly into the camera view so your body can be tracked.', result[-1])
        self.assertIn('**Blender updates sent** · 1', result[-1])
        self.bridge.publish.assert_called_once()
        self.assertEqual(self.bridge.publish.call_args.args[0].zone_deformations, {})

    def test_stream_normalizes_gradio_models_pil_dictionaries_and_filepaths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'frame.png'
            image = Image.new('L', (8, 6), 21)
            image.save(path)
            for payload in (FileData(path=str(path)), ImageData(path=str(path)), {'path': str(path)},
                            image, path, str(path)):
                with self.subTest(kind=type(payload).__name__):
                    shape = (6, 8, 3)
                    np.testing.assert_array_equal(normalize_frame(payload), np.full(shape, 21, dtype=np.uint8))
            inline = ImageData(**self.webcam_payload())
            np.testing.assert_array_equal(normalize_frame(inline), np.zeros((6, 8, 3), dtype=np.uint8))

    def camera_poll_event(self):
        return next(event for event in self.app.config['dependencies']
                    if 'studioBodyCameraError' in (event['js'] or '') and
                    any(kind == 'tick' for _, kind in event['targets']))

    def test_fallback_requires_a_camera_failure_and_does_not_start_automatically(self):
        session = self.store.create()
        self.enter_sample(session)
        identifier = session.session_id
        fallback = next(c['id'] for c in self.components.values()
                        if c['props'].get('elem_id') == 'studio-camera-fallback')
        poll = self.camera_poll_event()
        start = self.button_event('Start Body Control')
        with self.assertRaisesRegex(gr.Error, 'after a live camera or stream failure'):
            self.click('Capture starting position', identifier, self.webcam_payload())
        with patch('studio_v2.app.time.monotonic', return_value=0) as clock:
            self.click('Start Body Control', identifier)
            clock.return_value = 2
            healthy = self.app.fns[poll['id']].fn(identifier, '')
            self.assertEqual(healthy[poll['outputs'].index(fallback)], gr.skip())
            clock.return_value = 11
            failed = self.app.fns[poll['id']].fn(identifier, '')
        self.assertIn(BODY_CAMERA_UNAVAILABLE, failed[0])
        self.assertEqual(failed[poll['outputs'].index(fallback)], gr.update(visible=True))
        self.assertEqual(failed[-1], 'stop')
        retry = self.click('Start Body Control', identifier)
        self.assertFalse(retry[start['outputs'].index(fallback)]['visible'])
        denied = self.app.fns[poll['id']].fn(identifier, 'unavailable')
        self.assertIn(BODY_CAMERA_UNAVAILABLE, denied[0])
        self.assertFalse(self.store.load(identifier).movement_save_pending)

    def test_stage_five_browser_queue_stream_reaches_real_pose_model_and_world_mailbox(self):
        # Exercise Gradio's browser HTTP routes in-process. No listener or Blender
        # instance is needed to check what the real model publishes to the mailbox.
        bridge = WorldBridge(self.store.directory / 'mailbox')
        bridge.directory.mkdir()
        heartbeat = bridge.directory / 'heartbeat-v16'
        heartbeat.touch()
        # The fixture stands in for Blender's continuously refreshed heartbeat.
        deadline = time.time() + 60
        os.utime(heartbeat, (deadline, deadline))
        app = make_app(self.store, bridge=bridge).queue()
        components = {row['id']: row for row in app.config['components']}
        dependencies = app.config['dependencies']

        def button(label):
            if label in ('FIELD', 'RIBBONS', 'CREST', 'OPENING'):
                label = label.title()
            component = next(row for row in components.values()
                             if row['type'] == 'button' and row['props'].get('value') == label)
            return next(event for event in dependencies if (component['id'], 'click') in event['targets'])

        def run(client, event, *data):
            response = client.post(f"/gradio_api/run/{event['api_name']}",
                                   json={'data': list(data), 'session_hash': 'stage-five-browser'})
            self.assertEqual(response.status_code, 200, response.text)
            return dict(zip(event['outputs'], response.json()['data']))

        session = self.store.create()
        paintings = ROOT / 'outputs' / f'verified_{FIGURES}'
        first = paintings / 'met_10062.jpg'
        second = paintings / 'met_10834.jpg'
        app.allowed_paths = [str(paintings)]
        session.current_stage = Stage.ENTER_PAINTING
        session.selected_figure_painting = {'path': str(first.relative_to(ROOT)), 'title': 'In the Laboratory', 'artist': ''}
        session.world_choice = 'accepted'
        session.world_file = str(self.store.directory / 'world.blend')
        session.world_preview = str(first)
        session.world_layout = {'width': 8, 'depth': 6}
        self.store.save(session)
        enter = button('Enter this world')
        start = button('Start Body Control')
        stop = button('Stop Body Control')
        webcam = next(i for i, row in components.items() if row['props'].get('elem_id') == 'studio-v2-live-webcam')
        fallback = next(i for i, row in components.items()
                        if row['props'].get('elem_id') == 'studio-camera-fallback')
        self.assertFalse(components[fallback]['props']['visible'])
        for name in ('Capture starting position', 'Capture ending position'):
            self.assertNotIn((webcam, 'stream'), button(name)['targets'])
        stream = next(event for event in dependencies if (webcam, 'stream') in event['targets'])
        self.assertEqual(stream['stream_every'], .25)

        with TestClient(app.app) as client:
            self.assertEqual(client.get('/gradio_api/startup-events').status_code, 200)
            app.state_holder['stage-five-browser'][enter['inputs'][0]] = session.session_id
            stage = run(client, enter, None)
            self.assertTrue(stage[webcam]['visible'])
            self.assertTrue(stage[start['targets'][0][0]]['visible'])
            self.assertTrue(stage[stop['targets'][0][0]]['visible'])
            self.assertFalse(stage[fallback]['visible'])
            fallback_branch = None
            pending = [app.config['layout']]
            while pending:
                node = pending.pop()
                if node['id'] == fallback:
                    fallback_branch = node
                    break
                pending.extend(node.get('children', ()))
            self.assertIsNotNone(fallback_branch)
            for label in ('Capture starting position', 'Capture ending position'):
                self.assertIn(f'"id": {button(label)["targets"][0][0]}}}', json.dumps(fallback_branch))
            for region in ('FIELD', 'RIBBONS', 'CREST', 'OPENING'):
                self.assertEqual(stage[button(region)['targets'][0][0]]['variant'], 'secondary')
            self.assertFalse(any('studio-region-marker' in value for value in stage.values() if isinstance(value, str)))
            run(client, button('CREST'), None)
            started = run(client, start, None)
            self.assertFalse(started[fallback]['visible'])
            self.assertTrue(started[stop['targets'][0][0]]['interactive'])
            self.assertTrue(any('Calibrating neutral position…' in (value.get('value') or '')
                                for value in started.values() if isinstance(value, dict)))

            first_frame = {'url': 'data:image/jpeg;base64,' + base64.b64encode(first.read_bytes()).decode()}
            queue = client.post('/gradio_api/queue/join', json={
                'session_hash': 'stage-five-browser', 'fn_index': stream['id'], 'data': [None, first_frame],
            })
            self.assertEqual(queue.status_code, 200, queue.text)
            event_id = queue.json()['event_id']
            try:
                deadline = time.monotonic() + 8
                while self.store.load(session.session_id).walking_start is None and time.monotonic() < deadline:
                    time.sleep(.025)
                baseline = self.store.load(session.session_id).walking_start
                self.assertIsNotNone(baseline)
                self.assertEqual(baseline['tracking_mode'], 'Tracking hips')
                request_dir = bridge.directory / session.session_id
                request = request_dir / 'request.json'

                def wait_for_request(previous_id):
                    until = time.monotonic() + 8
                    while time.monotonic() < until:
                        payload = json.loads(request.read_text())
                        if payload['id'] != previous_id:
                            return payload
                        time.sleep(.025)
                    self.fail('Gradio did not publish the next Blender request.')

                def deliver(path):
                    previous_id = json.loads(request.read_text())['id']
                    response = client.post(f'/gradio_api/stream/{event_id}', json={
                        'session_hash': 'stage-five-browser', 'fn_index': stream['id'],
                        'data': [None, FileData(path=str(path)).model_dump()],
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    return wait_for_request(previous_id)

                crest = deliver(second)
                self.assertEqual(set(crest['zones']), {'CREST'})
                self.assertGreater(crest['zones']['CREST']['height'], 2)
                self.assertGreater(crest['zones']['CREST']['energy'], .20)
                stationary = deliver(second)
                self.assertGreater(stationary['zones']['CREST']['energy'], .20)

                poll = next(dep for dep in dependencies if 'studioBodyCameraError' in (dep['js'] or '')
                            and any(kind == 'tick' for _, kind in dep['targets']))
                health = run(client, poll, None, '')
                self.assertIn('Live · 3 frames · Tracking', health[poll['outputs'][0]])

                # A browser pause past the former watchdog deadline must not end control.
                time.sleep(4.1)
                paused = run(client, poll, None, '')
                self.assertIn('Waiting for the stream to resume.', paused[poll['outputs'][0]])
                self.assertNotIn('Capture stopped', paused[poll['outputs'][0]])
                run(client, button('OPENING'), None)
                aperture = deliver(second)
                self.assertEqual(aperture['zones']['CREST'], stationary['zones']['CREST'])
                self.assertGreater(aperture['zones']['OPENING']['energy'], .20)
                self.assertGreater(aperture['zones']['OPENING']['opening'], 1.5)
                self.assertEqual(aperture['selected_region'], 'OPENING')

                for zone in ('FIELD', 'RIBBONS'):
                    run(client, button(zone), None)
                    self.assertGreater(deliver(second)['zones'][zone]['energy'], .20)

                # Acknowledge the save with the normal Blender mailbox contract.
                previous = json.loads(request.read_text())['id']
                with ThreadPoolExecutor(max_workers=1) as executor:
                    stopping = executor.submit(run, client, stop, None)
                    save = wait_for_request(previous)
                    self.assertTrue(save['save'])
                    (request_dir / 'world.blend').touch()
                    (request_dir / 'status.json').write_text(json.dumps({'id': save['id'], 'saved': True}))
                    result = stopping.result(timeout=5)
                self.assertTrue(result[start['targets'][0][0]]['interactive'])
                self.assertFalse(result[stop['targets'][0][0]]['interactive'])
                after_stop = run(client, stream, None, FileData(path=str(first)).model_dump())
                self.assertTrue(all(value.get('__type__') == 'update' for value in after_stop.values()))
                self.assertEqual(json.loads(request.read_text())['id'], save['id'])

            finally:
                client.post(f'/gradio_api/stream/{event_id}/close')

    def test_control_map_requires_selection_highlights_and_resets_zones(self):
        session = self.store.create()
        self.enter_sample(session, select=False)
        identifier = session.session_id
        with self.assertRaisesRegex(gr.Error, 'Select a region'):
            self.click('Start Body Control', identifier)
        button = self.button_event('RIBBONS')
        result = self.click('RIBBONS', identifier)
        self.assertEqual(result[button['outputs'].index(button['targets'][0][0])],
                         gr.update(variant='primary'))
        saved = self.store.load(identifier)
        self.assertEqual(saved.selected_zone, 'RIBBONS')
        for region in ('FIELD', 'RIBBONS', 'CREST', 'OPENING'):
            if region != 'RIBBONS':
                other = self.button_event(region)['targets'][0][0]
                self.assertEqual(result[button['outputs'].index(other)], gr.update(variant='secondary'))
        self.assertEqual(self.bridge.publish.call_args.args[0].active_zone, 'RIBBONS')
        saved.zone_deformations = {'RIBBONS': {'scale': 1.1}, 'FIELD': {'scale': 1.2}}
        self.store.save(saved)
        self.click('Reset Selected Zone', identifier)
        self.assertEqual(self.bridge.save.call_args.args[0].zone_deformations,
                         {'FIELD': {'scale': 1.2}})
        self.click('Reset All Zones', identifier)
        self.assertEqual(self.store.load(identifier).zone_deformations, {})

    def test_selected_light_changes_while_other_lights_hold(self):
        session = self.enter_lighting(self.store.create())
        identifier = session.session_id
        session.selected_light = None
        session.light_openness = {'Key': .2, 'Accent': .8}
        self.store.save(session)
        with self.assertRaisesRegex(gr.Error, 'Select a light'):
            self.click('Start Light Control', identifier)
        button = self.button_event('Fill')
        result = self.click('Fill', identifier)
        self.assertEqual(result[button['outputs'].index(button['targets'][0][0])],
                         gr.update(variant='primary'))
        tracker = Mock()
        tracker.landmarks.return_value = synthetic_hand(set(range(5)))
        stream = self.app.fns[self.stream_event()['id']].fn
        with patch('studio_v2.app.hand_tracker', return_value=tracker):
            self.click('Start Light Control', identifier)
            status = stream(identifier, self.webcam_payload())[-1]
        self.assertIn('**Selected light** · Fill', status)
        self.assertIn('Brightness<meter min="0" max="1" value="1.000"', status)
        self.assertEqual(self.store.load(identifier).light_openness, {'Key': .2, 'Fill': 1, 'Accent': .8})

    def enter_guest_world(self, owner):
        identifier = owner.session_id
        self.click('Invite Another Body', identifier)
        guest = self.store.load(self.store.load(identifier).body_b_id)
        self.assertEqual(guest.current_stage, Stage.FIND_BODY)
        self.assertIsNone(guest.chosen_world)
        _, records = figure_archive()
        choice = next(record['filename'] for record in records
                      if record['filename'] != owner.chosen_world['filename'])
        self.click('Enter This World', identifier, choice)
        self.create_after('Enter This World', identifier)
        self.click('Enter this world', identifier)
        return self.store.load(guest.session_id)

    def test_guest_gets_a_read_only_host_and_independent_body_controls(self):
        owner = self.enter_lighting(self.store.create())
        identifier = owner.session_id
        owner.current_stage = Stage.INVITE
        owner.sound_colour_intensity = .62
        owner.sculpture_sequence = 1
        owner.hand_sculptures['HandSculpture_A_01'] = {'build_point': 'FRONT LEFT', 'complete': True}
        self.store.save(owner)
        guest = self.enter_guest_world(owner)
        self.assertNotEqual(guest.chosen_world, owner.chosen_world)
        self.assertNotEqual(guest.world_layout['palette'], owner.world_layout['palette'])
        self.assertNotEqual(guest.world_file, owner.world_file)
        self.assertEqual(guest.parent_session_id, identifier)
        self.assertIsNone(guest.sound_colour_intensity)
        self.assertEqual(guest.light_openness, {})
        read_only = self.click('Body A', identifier)
        self.assertTrue(any('Participant A — completed' in value and 'Body B world' in value
                            for update in read_only if isinstance(update, dict)
                            if isinstance(value := update.get('value'), str)))
        with self.assertRaisesRegex(gr.Error, 'unavailable'):
            self.click('FIELD', identifier)
        self.assertEqual(self.store.load(guest.session_id), guest)
        guest_ui = self.click('Body B', identifier)
        markup = ''.join(text for value in guest_ui
                         if isinstance(text := value.get('value') if isinstance(value, dict) else value, str))
        self.assertIn('Participant B — setup in progress', markup)
        self.assertIn('#443a94', markup)
        self.assertIn('#82543f', markup)
        self.assertIn('Body B · Body Control', markup)

        with self.assertRaisesRegex(gr.Error, 'Select a region'):
            self.click('Start Body Control', identifier)
        self.click('RIBBONS', identifier)
        frame = self.webcam_payload()
        stream = self.app.fns[self.stream_event()['id']].fn
        poses = [{'joints': [[x, .5]] * 17, 'body_centre': [x, .5], 'frame_size': [20, 20],
                  'tracking_mode': 'Tracking hips'} for x in (.3, .55)]
        with (patch('studio_v2.app.time.monotonic', return_value=0) as clock,
              patch('studio_v2.app.live_pose', side_effect=poses)):
            self.click('Start Body Control', identifier)
            with self.assertRaisesRegex(gr.Error, 'Stop live capture'):
                self.click('Body A', identifier)
            stream(identifier, frame)
            clock.return_value = .25
            stream(identifier, frame)
            self.click('Stop Body Control', identifier)
        changed = self.store.load(guest.session_id)
        self.assertGreater(changed.zone_deformations['RIBBONS']['scale'], 1)
        self.assertNotIn('CREST', changed.zone_deformations)
        self.assertEqual(self.bridge.publish.call_args.args[0].session_id, guest.session_id)
        current_owner = asdict(self.store.load(identifier))
        original_owner = asdict(owner)
        for key in ('body_b_id', 'participant_view', 'completed_preview'):
            current_owner.pop(key)
            original_owner.pop(key)
        self.assertEqual(current_owner, original_owner)

    def test_light_stream_holds_on_hand_loss_and_saves_before_continuing(self):
        session = self.enter_lighting(self.store.create())
        tracker = Mock()
        tracker.landmarks.side_effect = [synthetic_hand(set()), synthetic_hand(set(range(5))), None]
        frame = self.webcam_payload()
        stream = self.app.fns[self.stream_event()['id']].fn
        with self.assertRaisesRegex(gr.Error, 'explicitly skip'):
            self.click('Continue to Colour the World', session.session_id)
        with patch('studio_v2.app.hand_tracker', return_value=tracker), \
                patch('studio_v2.app.live_pose') as body_pose, \
                patch('studio_v2.app.time.monotonic', return_value=0) as clock:
            self.click('Start Light Control', session.session_id)
            self.bridge.publish.reset_mock()
            dark = stream(session.session_id, frame)[-1]
            clock.return_value = .1
            stream(session.session_id, frame)
            clock.return_value = .25
            brighter = stream(session.session_id, frame)[-1]
            clock.return_value = .5
            lost = stream(session.session_id, frame)[-1]
            body_pose.assert_not_called()
            self.assertEqual(tracker.landmarks.call_count, 3)
            self.assertIn('Brightness<meter min="0" max="1" value="0.100"', dark)
            self.assertIn('**Selected light** · Key', dark)
            self.assertIn('Hand openness<meter min="0" max="1" value="0.320"', brighter)
            self.assertIn('**Tracking status** · Tracking one hand.', brighter)
            self.assertIn('Show one hand clearly to control the light.', lost)
            self.assertIn('Hand openness<meter min="0" max="1" value="0.320"', lost)
            self.assertEqual(self.bridge.publish.call_count, 2)
            self.assertEqual(self.bridge.publish.call_args.args[0].zone_deformations, session.zone_deformations)
            self.bridge.save.assert_not_called()
            with self.assertRaisesRegex(gr.Error, 'explicitly skip'):
                self.click('Continue to Colour the World', session.session_id)
            with patch.object(self.bridge, 'save', side_effect=RuntimeError('Disk full')):
                failed = self.click('Stop Light Control', session.session_id)
            self.assertTrue(any('Disk full' in value for value in failed if isinstance(value, str)))
            with self.assertRaisesRegex(gr.Error, 'explicitly skip'):
                self.click('Continue to Colour the World', session.session_id)
            self.click('Stop Light Control', session.session_id)
            stream(session.session_id, frame)
            self.assertEqual(tracker.landmarks.call_count, 3)
            self.bridge.save.assert_called_once()
            self.assertEqual(self.bridge.save.call_args.args[0].hand_light_value, .32)
        self.click('Continue to Colour the World', session.session_id)
        self.assertEqual(self.store.load(session.session_id).current_stage, Stage.SOUND)

    def test_light_can_be_explicitly_skipped_when_the_tracker_is_unavailable(self):
        session = self.enter_lighting(self.store.create())
        with patch('studio_v2.app.hand_tracker', side_effect=RuntimeError('Model unavailable')):
            response = self.click('Start Light Control', session.session_id)
        self.assertTrue(any('Model unavailable' in value for value in response if isinstance(value, str)))
        self.assertEqual(self.store.load(session.session_id).current_stage, Stage.LIGHT)
        self.click('Skip light control', session.session_id)
        self.assertEqual(self.store.load(session.session_id).current_stage, Stage.SOUND)
        self.assertEqual(self.store.load(session.session_id).light_control_status, 'skipped')

    def test_sound_stage_permission_failure_offers_manual_save_and_continues(self):
        session = self.enter_lighting(self.store.create())
        self.click('Skip light control', session.session_id)
        self.bridge.publish.reset_mock()
        with self.assertRaisesRegex(gr.Error, 'only when the microphone is unavailable'):
            self.click('Apply and save colour', session.session_id, 60)
        output = self.click('Start Sound Control', session.session_id)
        self.assertTrue(any('Stage 7 of 10' in item for item in output if isinstance(item, str)))
        self.assertIn('## Sound Control', output)
        start_outputs = self.button_event('Start Sound Control')['outputs']
        slider = next(item['id'] for item in self.components.values() if item['props'].get('label') == 'Colour intensity (%)')
        self.assertEqual(output[start_outputs.index(slider)], gr.update(interactive=False))
        with self.assertRaisesRegex(gr.Error, 'only when the microphone is unavailable'):
            self.click('Apply and save colour', session.session_id, 60)
        timer = next(event for event in self.app.config['dependencies']
                     if event['js'] and 'mean_square' in event['js'])
        tick = self.app.fns[timer['id']].fn
        result = tick(session.session_id, json.dumps({'status': 'denied'}))
        self.assertIn('Microphone permission was denied', result[0])
        self.assertEqual(result[1], gr.update(active=False))
        self.assertEqual(result[-2], gr.update(interactive=True))
        self.assertEqual(result[2]['value'], 'Retry Microphone')
        self.assertIn('<meter', result[-1])
        self.assertFalse(any(component['type'] == 'audio' for component in self.components.values()))
        self.bridge.publish.assert_not_called()
        self.click('Apply and save colour', session.session_id, 60)
        self.assertEqual(self.bridge.save.call_args.args[0].sound_colour_intensity, .6)
        result = self.click('Continue to Sculpt the World', session.session_id)
        self.assertTrue(any('Stage 8 of 10' in value for value in result if isinstance(value, str)))
        self.assertEqual(self.store.load(session.session_id).current_stage, Stage.SCULPT)

    def test_live_sound_sends_derived_colour_and_saves_on_stop(self):
        session = self.enter_lighting(self.store.create())
        self.click('Skip light control', session.session_id)
        self.bridge.publish.reset_mock()
        event = next(item for item in self.app.config['dependencies'] if item['js'] and 'mean_square' in item['js'])
        tick = self.app.fns[event['id']].fn
        with patch('studio_v2.app.time.monotonic', return_value=0) as clock:
            self.click('Start Sound Control', session.session_id)
            for index in range(1, 5):
                clock.return_value = index / 4
                calibration = tick(session.session_id, json.dumps({'status': 'tracking', 'mean_square': .002**2}))[0]
                self.assertIn('Calibrating ambient sound', calibration)
            self.bridge.publish.assert_not_called()
            clock.return_value = 1.25
            report, *_, meter = tick(session.session_id, json.dumps({'status': 'tracking', 'mean_square': .008**2}))
            self.assertIn('Current colour', meter)
            self.assertIn('>Loud<', meter)
            self.assertNotIn('RMS', report)
            self.assertEqual(meter.count('<meter'), 1)
            self.assertEqual(meter.count('<li'), 3)
            self.assertIn('Listening.', report)
            published = self.bridge.publish.call_args.args[0]
            self.assertGreater(published.sound_colour_intensity, .6)
            self.assertEqual(published.zone_deformations, session.zone_deformations)
            self.bridge.save.assert_not_called()
            self.click('Stop Sound Control', session.session_id)
            self.bridge.save.assert_called_once()
            with self.assertRaisesRegex(gr.Error, 'only when the microphone is unavailable'):
                self.click('Apply and save colour', session.session_id, 60)
            raw = (self.store.directory / f'{session.session_id}.json').read_text()
            self.assertNotIn('mean_square', raw)
            self.assertEqual(json.loads(raw)['sound_colour_intensity'], published.sound_colour_intensity)

    def test_live_sculpt_grows_and_saves_both_participants(self):
        session = self.enter_lighting(self.store.create())
        self.click('Skip light control', session.session_id)
        self.click('Continue to Sculpt the World', session.session_id)
        with self.assertRaisesRegex(gr.Error, 'Choose a point'):
            self.click('Start Hand Sculpting', session.session_id)
        points = ('FRONT LEFT', 'FRONT RIGHT', 'CENTRE', 'BACK LEFT', 'BACK RIGHT')
        for point in points:
            result = self.click(point, session.session_id)
            outputs = self.button_event(point)['outputs']
            for other in points:
                component = self.button_event(other)['targets'][0][0]
                self.assertEqual(result[outputs.index(component)], gr.update(
                    variant='primary' if other == point else 'secondary', interactive=True))
        self.click('FRONT LEFT', session.session_id)
        self.assertTrue(any('Selected build point** · FRONT LEFT' in value
                            for value in self.click('FRONT LEFT', session.session_id)
                            if isinstance(value, str)))
        self.bridge.publish.reset_mock()
        tracker = Mock()
        tracker.observations.side_effect = [
            [hand_at(.20)], [hand_at(.32), hand_at(.78)], [hand_at(.44), hand_at(.84)],
            [hand_at(.55)], [hand_at(.69)], [hand_at(.20)], [hand_at(.40)],
        ]
        stream = self.app.fns[self.stream_event()['id']].fn
        frame = self.webcam_payload()
        with (
            patch('studio_v2.app.time.monotonic', return_value=0) as clock,
            patch('studio_v2.app.hand_tracker', return_value=tracker) as factory,
            patch('studio_v2.app.live_pose') as body_tracker,
        ):
            result = self.click('Start Hand Sculpting', session.session_id)
            self.assertIn('## Hand Sculpting', result)
            factory.assert_called_once_with(2)
            with self.assertRaisesRegex(gr.Error, 'Finish the current capture'):
                self.click('BACK LEFT', session.session_id)
            stream(session.session_id, frame)
            self.bridge.publish.assert_called_once()
            pending = self.store.load(session.session_id)
            self.assertEqual(pending.sculpture_save_pending, 'HandSculpture_A_01')
            self.assertEqual(pending.hand_sculptures['HandSculpture_A_01']['sections'], [])
            clock.return_value = .25
            report = stream(session.session_id, frame)[-1]
            self.assertIn('Tracking two hands.', report)
            self.assertIn('Movement energy', report)
            self.assertIn('**Selected build point** · FRONT LEFT', report)
            clock.return_value = .50
            stream(session.session_id, frame)
            body_tracker.assert_not_called()
            self.assertEqual(self.bridge.publish.call_count, 3)
            self.bridge.save.assert_not_called()
            with self.assertRaisesRegex(gr.Error, 'Stop hand sculpting'):
                self.click('Continue to Invite Another Body', session.session_id)
            self.click('Stop Hand Sculpting', session.session_id)
            self.bridge.save.assert_called_once()
            stream(session.session_id, frame)
            self.assertEqual(tracker.observations.call_count, 3)
            first = self.store.load(session.session_id).hand_sculptures['HandSculpture_A_01']
            self.assertTrue(first['complete'])
            self.click('FRONT RIGHT', session.session_id)
            self.click('Start Hand Sculpting', session.session_id)
            clock.return_value = 1
            stream(session.session_id, frame)
            clock.return_value = 1.25
            stream(session.session_id, frame)
            self.click('Stop Hand Sculpting', session.session_id)
            both = self.store.load(session.session_id).hand_sculptures
            self.assertEqual(both['HandSculpture_A_01'], first)
            self.assertEqual(both['HandSculpture_A_02']['build_point'], 'FRONT RIGHT')
            self.assertTrue(both['HandSculpture_A_02']['complete'])
            self.click('Continue to Invite Another Body', session.session_id)
            guest = self.enter_guest_world(self.store.load(session.session_id))
            guest.select_zone('OPENING')
            guest.movement_captured = True
            guest.advance(Stage.WALK)
            self.store.save(guest)
            self.click('Skip light control', session.session_id)
            self.click('Continue to Sculpt the World', session.session_id)
            self.click('BACK RIGHT', session.session_id)
            self.click('Start Hand Sculpting', session.session_id)
            clock.return_value = 2
            stream(session.session_id, frame)
            clock.return_value = 2.25
            stream(session.session_id, frame)
            self.click('Stop Hand Sculpting', session.session_id)
            summary = self.click('Continue to Invite Another Body', session.session_id)
        self.assertIn('## Shared World', summary)
        result = self.click('Save shared world', session.session_id)
        self.assertTrue(any('Shared world saved' in value and 'Body B painting' in value
                            and 'Body A environment' in value for value in result if isinstance(value, str)))
        final = self.store.load(session.session_id)
        final_guest = self.store.load(guest.session_id)
        self.assertEqual(final.current_stage, Stage.SHARED_SPACE)
        self.assertEqual(final.hand_sculptures, both)
        self.assertEqual(first['build_point'], 'FRONT LEFT')
        self.assertEqual(set(final_guest.hand_sculptures), {'HandSculpture_B_01'})
        self.assertEqual(final_guest.hand_sculptures['HandSculpture_B_01']['build_point'], 'BACK RIGHT')
        self.assertEqual(final.zone_deformations, session.zone_deformations)
        self.assertNotEqual(final.shared_world_file, final.world_file)
        self.bridge.save_shared.assert_called_once()
        self.assertEqual(self.bridge.save_shared.call_args.args[1], final_guest)

    def test_sculpt_reports_unavailable_tracking_and_allows_continue(self):
        session = self.enter_lighting(self.store.create())
        self.click('Skip light control', session.session_id)
        self.click('Continue to Sculpt the World', session.session_id)
        self.click('CENTRE', session.session_id)
        with patch('studio_v2.app.hand_tracker', side_effect=RuntimeError('Model unavailable')):
            result = self.click('Start Hand Sculpting', session.session_id)
        self.assertTrue(any('Hand tracking unavailable. Model unavailable' in item for item in result if isinstance(item, str)))
        self.bridge.save.assert_not_called()
        self.click('Continue to Invite Another Body', session.session_id)
        self.assertEqual(self.store.load(session.session_id).current_stage, Stage.INVITE)
