"""Guided Studio experience with Blender world creation and live spatial controls."""

import argparse
import logging
import math
import subprocess
import time
from collections import defaultdict
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import quote

import gradio as gr
import numpy as np
from gradio.data_classes import FileData, ImageData
from PIL import Image, ImageOps

from .deformation import BODY_GAIN, LIGHTS, NEUTRAL, ZONES
from .hand import SHOW_HAND, hand_openness, hand_tracker, light_intensity, smooth_openness
from .live import (
    BODY_CAMERA_UNAVAILABLE, LIVE_CAMERA_ID, READ_BODY_CAMERA,
    REQUEST_BODY_CAMERA, START_WEBCAM_STREAM, STOP_BODY_CAMERA_ON_FAILURE, STOP_WEBCAM_STREAM,
    LightCapture, LiveCapture, normalize_frame,
)
from .archive import ARCHIVE_BROWSER_JS, ARCHIVE_ROUTES, archive_drawer, archive_filename, work_key
from .paintings import (
    ENVIRONMENTS, FIGURES, ROOT, environment, figure, figure_archive, match_upload, painted_figure_anchor,
    sample_match, search_environments,
)
from .pose_comparison import pose_comparison
from .presentation import (
    ARCHIVE_ENTRY_JS, ARCHIVE_JS, ARCHIVE_WALL_JS, CSS, READ_CAMERA_PREVIEW, archive_gallery, masthead,
    archive_source_js, archive_wall_metadata, artwork_caption,
    build_theme, progress, selected_accent, technical_readout,
)
from .sculpt import SculptCapture
from .session import STAGE_TITLES, SessionStore, Stage
from .sound import READ_MICROPHONE, REFERENCE_RMS, START_MICROPHONE, STOP_MICROPHONE, SoundCapture
from .spatial import BUILD_POINTS, colour_mode, cool_painting_colour, sound_colour
from .walking import TRACKING_LOST, live_pose, pose_diagram, snapshot_pose
from .world import GUIDE_STAGES, WorldBridge, painting_layout

REQUEST_HAND_CAMERA = """
(session) => {
    const app = document.querySelector('gradio-app');
    const input = document.getElementById('studio-v2-live-webcam')
        || app?.shadowRoot?.getElementById('studio-v2-live-webcam');
    input?.querySelector('[title="grant webcam access"] button')?.click();
    return [session];
}
"""


SESSION_DIR = ROOT / 'analysis/studio_v2/sessions'
log = logging.getLogger(__name__)
def image_path(painting):
    return str(ROOT / painting['path']) if painting else None


def caption(painting):
    if not painting:
        return ''
    return ' — '.join(escape(value) for value in (painting['title'], painting['artist']) if value)


def read_stage_one_image(photo):
    if isinstance(photo, np.ndarray):
        return photo
    if isinstance(photo, (FileData, ImageData)):
        photo = photo.model_dump()
    if not isinstance(photo, dict) or not isinstance(photo.get('path'), str) or not photo['path']:
        raise ValueError('Capture a webcam frame or upload a full-body photo before finding your painted body.')

    path = Path(photo['path']).absolute()
    original = Path(photo.get('orig_name') or path.name)
    heif = {'.heic', '.heif'}
    if path.suffix.lower() in heif or original.suffix.lower() in heif:
        try:
            return read_heif_image(path)
        except (ImportError, OSError, ValueError, EOFError, SyntaxError, RuntimeError,
                subprocess.SubprocessError, Image.DecompressionBombError) as error:
            raise ValueError('Could not convert this HEIC or HEIF image. Try another capture or upload a JPG or PNG.') from error
    try:
        return read_rgb_image(path)
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError('Could not open this image. Try another capture or upload a JPG or PNG.') from error


def read_heif_image(path):
    with TemporaryDirectory() as directory:
        converted = Path(directory) / 'capture.png'
        try:
            subprocess.run(
                ['/usr/bin/sips', '-s', 'format', 'png', str(path), '--out', str(converted)],
                check=True, capture_output=True, timeout=30,
            )
            return read_rgb_image(converted)
        except (OSError, subprocess.SubprocessError):
            # Decode the primary photo, including tiled iPhone HEIC images.
            from pillow_heif import open_heif

            with open_heif(path).to_pillow() as image:
                image.save(converted, format='PNG')
            return read_rgb_image(converted)


def read_rgb_image(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert('RGB'))


def make_app(store=None, bridge=None):
    if store is None:
        store = SessionStore(SESSION_DIR)
    if bridge is None:
        bridge = WorldBridge(store.directory.parent / 'worlds')
    captures = {}
    camera_failures = {}
    light_captures = {}
    sound_captures = {}
    sculpt_captures = {}
    session_locks = defaultdict(Lock)
    panels = {}
    _, archive_records = figure_archive()

    def release_capture(identifier):
        lock = session_locks.get(identifier)
        if lock is not None:
            with lock:
                try:
                    guest = store.load(identifier).body_b_id
                except (ValueError, FileNotFoundError):
                    guest = None
                for participant in (identifier, guest):
                    for registry in (captures, bridge.guide_visibility, camera_failures,
                                     light_captures, sound_captures, sculpt_captures):
                        registry.pop(participant, None)
            session_locks.pop(identifier, None)

    def active_session(root):
        if root.current_stage == Stage.INVITE and root.participant_view == 'B':
            return store.load(root.body_b_id)
        return root

    with gr.Blocks(title='Where Does My Body Belong? | Studio v2', analytics_enabled=False) as app:
        session_id = gr.State(delete_callback=release_capture)
        with gr.Column(elem_id='studio-v2'):
            topbar = gr.HTML(masthead(), elem_id='studio-topbar')
            gr.HTML(archive_drawer(), js_on_load=ARCHIVE_BROWSER_JS,
                    apply_default_css=False, elem_id='studio-archive-host')
            header_timer = gr.Timer(1, active=True)
            camera_preview_state = gr.Textbox(visible=False)
            browser_camera_error = gr.Textbox(visible=False)
            camera_failure_signal = gr.Textbox(visible=False)
            archive_default = gr.Textbox(value=work_key(archive_records[0]) if archive_records else None,
                                         visible=False)
            archive_default.preprocess = archive_filename
            with gr.Group(visible=False, elem_classes=['studio-participants']) as participants_panel:
                with gr.Row(elem_classes=['studio-actions']):
                    body_a = gr.Button('Body A')
                    body_b = gr.Button('Body B')
            with gr.Row(elem_classes=['studio-exhibit']):
                with gr.Column(elem_classes=['studio-canvas'], min_width=0):
                    discovery_art = gr.HTML(
                        archive_gallery(wall=True), js_on_load=ARCHIVE_WALL_JS,
                        apply_default_css=False, elem_id='studio-discovery-art',
                    )
                    reference_archive = gr.HTML(
                        archive_gallery(), js_on_load=ARCHIVE_JS, visible=False,
                        apply_default_css=False, elem_id='studio-reference-archive',
                    )
                    figure_image = gr.Image(
                        label='Matched figure painting', interactive=False, visible=False,
                        show_label=False, elem_classes=['studio-artwork'],
                    )
                    with gr.Group(visible=False, elem_classes=['studio-selection']) as environment_canvas:
                        environment_image = gr.Image(
                                label='Selected environment painting', interactive=False, visible=False,
                            show_label=False, elem_classes=['studio-artwork'],
                        )
                    world_image = gr.Image(
                        label='Selected painting', interactive=False, visible=False,
                        show_label=False, elem_classes=['studio-artwork'],
                    )
                    layout_state = gr.HTML(elem_classes=['studio-layout-state'])
                    with gr.Group(visible=False, elem_classes=['studio-preview-pane']) as preview_pane:
                        world_preview = gr.Image(
                            label='Blender world preview', interactive=False, visible=False,
                            show_label=False, elem_id='studio-world-render', elem_classes=['studio-artwork'],
                        )
                        canvas_note = gr.HTML(elem_classes=['studio-canvas-note'])
                    participant_cards = gr.HTML(visible=False)
                with gr.Column(elem_classes=['studio-controls'], min_width=0):
                    with gr.Group(elem_classes=['studio-scene-heading']):
                        stage_title = gr.Markdown('## Find My Painted Body', elem_id='studio-stage-title')
                        stage_instruction = gr.Markdown(elem_classes=['studio-stage-instruction'])
                    with gr.Column(elem_classes=['studio-webcam-pane'], visible=False, min_width=0) as webcam_pane:
                        with gr.Group(visible=False, elem_classes=['studio-camera-media']) as webcam_media:
                            live_camera = gr.Image(
                                sources=['webcam'], type='numpy', streaming=True, label='Live webcam',
                                elem_id=LIVE_CAMERA_ID, elem_classes=['studio-media'],
                                webcam_options=gr.WebcamOptions(constraints={
                                    'video': {'width': {'ideal': 640}, 'height': {'ideal': 480}},
                                }),
                                visible=False, interactive=False, show_label=False,
                            )
                            gr.Markdown('Live webcam', elem_classes=['studio-media-caption'])
                        with gr.Row(visible=False, elem_classes=['studio-zone-cards']) as live_zone_controls:
                            live_zone_buttons = [
                                gr.Button(zone.title(), elem_classes=['studio-card', f'region-{zone.lower()}'])
                                for zone in ZONES
                            ]
                        with gr.Row(elem_classes=['studio-actions']):
                            start_live = gr.Button('Start Body Control', variant='primary', visible=False)
                            stop_live = gr.Button('Stop Body Control', visible=False)
                        walking_summary = gr.Markdown(elem_classes=['studio-status-card'], visible=False)
                    with gr.Group(visible=False, elem_classes=['studio-step', 'studio-entry']) as panels[Stage.FIND_BODY]:
                        gr.HTML(archive_wall_metadata())
                        with gr.Column(elem_classes=['studio-entry-rail']):
                            enter_archive = gr.Button('Enter This World', variant='primary',
                                                      elem_id='studio-enter-archive',
                                                      interactive=bool(archive_records))
                            use_camera = gr.Button('Use Camera', variant='secondary')
                            upload = gr.Button('Upload Image', variant='secondary')
                            sample = gr.Button('Use Saved Sample', variant='secondary')
                        body_image = gr.Image(
                            sources=['upload', 'webcam'], type='numpy', streaming=False,
                            label='Full-body photo or webcam capture', elem_id='studio-v2-body-image',
                            show_label=False, placeholder='Upload photo',
                        )
                        match = gr.Button('Find my painted body', variant='secondary',
                                          elem_id='studio-match-body')
                    with gr.Group(visible=False, elem_classes=['studio-step', 'studio-decision']) as panels[Stage.DECIDE_WORLD]:
                        figure_caption = gr.HTML(elem_classes=['studio-decision-caption'])
                        figure_similarity = gr.HTML(elem_id='studio-pose-similarity')
                        comparison_panel = gr.HTML(visible=False, elem_id='studio-pose-comparison')
                        with gr.Row(elem_classes=['studio-actions']):
                            yes = gr.Button('Yes — enter this world', variant='primary')
                            no = gr.Button('No — choose another world')
                    with gr.Group(visible=False, elem_classes=['studio-step']) as panels[Stage.CHOOSE_WORLD]:
                        with gr.Row(elem_classes=['studio-actions']):
                            query = gr.Textbox(label='Search paintings', placeholder='Try room, street, corridor, garden or interior')
                            search = gr.Button('Search')
                        result_count = gr.Markdown()
                        picker = gr.Dropdown(label='Human-absent paintings', choices=[], value=None)
                        environment_caption = gr.Markdown()
                        choose = gr.Button('Continue', variant='primary', interactive=False)
                    with gr.Group(visible=False, elem_classes=['studio-step']) as panels[Stage.ENTER_PAINTING]:
                        world_caption = gr.Markdown()
                        alternate_figure = gr.Image(label='Matched figure painting', elem_classes=['studio-reference'],
                                                    interactive=False, visible=False)
                        alternate_caption = gr.Markdown(visible=False)
                        world_status = gr.Markdown(elem_classes=['studio-readout'])
                        retry_world = gr.Button('Retry Blender creation', visible=False)
                        enter = gr.Button('Enter this world', variant='primary', interactive=False)
                    with gr.Row(visible=False, elem_classes=['studio-actions']) as reset_controls:
                        reset_zone = gr.Button('Reset Selected Zone', interactive=False)
                        reset_all = gr.Button('Reset All Zones')
                    with gr.Group(visible=False, elem_classes=['studio-step']) as panels[Stage.WALK]:
                        with gr.Accordion('Camera fallback · Two snapshots', open=False, visible=False,
                                          elem_id='studio-camera-fallback') as fallback:
                            gr.Markdown('Take a still image for each position to use the fallback.')
                            walking_camera = gr.Image(sources=['webcam'], type='numpy', streaming=False,
                                                  label='Walking webcam snapshot', height=340,
                                                  elem_id='studio-walking-snapshot')
                            with gr.Row(elem_classes=['studio-actions']):
                                capture_start = gr.Button('Capture starting position', interactive=False)
                                capture_end = gr.Button('Capture ending position', interactive=False)
                            with gr.Row():
                                with gr.Column():
                                    gr.Markdown('**Starting pose**')
                                    starting_pose = gr.HTML()
                                with gr.Column():
                                    gr.Markdown('**Ending pose**')
                                    ending_pose = gr.HTML()
                        walk = gr.Button('Continue', variant='primary', interactive=False)
                    with gr.Group(visible=False, elem_classes=['studio-step', 'studio-tool-panel']) as panels[Stage.LIGHT]:
                        with gr.Row(elem_classes=['studio-light-diagram']) as light_controls:
                            light_buttons = [
                                gr.Button(point, elem_classes=['studio-card', 'studio-light-point', f'light-{point.lower()}'])
                                for point in LIGHTS
                            ]
                        with gr.Row(elem_classes=['studio-actions']):
                            start_light = gr.Button('Start Light Control', variant='primary', interactive=False)
                            stop_light = gr.Button('Stop Light Control', interactive=False)
                        with gr.Row(elem_classes=['studio-actions']):
                            light = gr.Button('Continue to Colour the World', interactive=False)
                            skip_light = gr.Button('Skip light control')
                    with gr.Group(visible=False, elem_classes=['studio-step', 'studio-tool-panel']) as panels[Stage.SOUND]:
                        sound_visual = gr.HTML(elem_classes=['studio-sound-visual'])
                        sound_status = gr.Markdown(elem_classes=['studio-readout'])
                        sound_timer = gr.Timer(.25, active=False)
                        sound_features = gr.Textbox(visible=False)
                        with gr.Row(elem_classes=['studio-actions']):
                            start_sound = gr.Button('Start Sound Control', variant='primary')
                            stop_sound = gr.Button('Stop Sound Control', interactive=False)
                        with gr.Accordion('Manual colour control if the microphone is unavailable', open=False):
                            manual_colour = gr.Slider(0, 100, value=42, step=1, label='Colour intensity (%)', interactive=False)
                            apply_colour = gr.Button('Apply and save colour', interactive=False)
                        next_sound = gr.Button('Continue to Sculpt the World')
                    with gr.Group(visible=False, elem_classes=['studio-step', 'studio-build-map']) as build_map:
                        with gr.Row(elem_classes=['studio-build-diagram']):
                            build_buttons = [gr.Button(point.capitalize(), elem_classes=['studio-card', 'studio-build-point'])
                                             for point in BUILD_POINTS]
                        change_point = gr.Button('Change build point', visible=False)
                    with gr.Group(visible=False, elem_classes=['studio-step', 'studio-tool-panel']) as panels[Stage.SCULPT]:
                        with gr.Row(elem_classes=['studio-actions']):
                            start_sculpt = gr.Button('Start Hand Sculpting', variant='primary')
                            stop_sculpt = gr.Button('Stop Hand Sculpting', interactive=False)
                        continue_sculpt = gr.Button('Continue to Invite Another Body', interactive=False)
                    with gr.Group(visible=False, elem_classes=['studio-step']) as panels[Stage.INVITE]:
                        invite = gr.Button('Invite Another Body', variant='primary')
                        finish_alone = gr.Button('Continue with Body A')
                    with gr.Group(visible=False, elem_classes=['studio-step']) as panels[Stage.SHARED_SPACE]:
                        build_status = gr.HTML()
                        build = gr.Button('Save shared world', variant='primary', elem_classes=['studio-finish'])
                    guide_points = gr.Checkbox(label='Show guide points', value=False, interactive=False, visible=False)
                    with gr.Group(visible=False, elem_classes=['studio-tool-feedback']) as capture_feedback:
                        capture_status = gr.Markdown(elem_classes=['studio-status-card'])
                    status_timer = gr.Timer(1, active=False)
            with gr.Accordion('Technical details', open=False, visible=False,
                              elem_classes=['studio-technical']) as technical_panel:
                technical_status = gr.HTML()
                saved_world = gr.Textbox(label='Saved world.blend path', interactive=False, visible=False)
            progress_view = gr.HTML(progress(), elem_id='studio-progress')

        sound_outputs = [sound_status, sound_timer, start_sound, stop_sound, apply_colour, next_sound,
                         manual_colour, sound_visual]
        outputs = [
            stage_title, stage_instruction, progress_view, *panels.values(),
            figure_image, figure_caption, world_image, world_caption,
            alternate_figure, alternate_caption, build_status,
            starting_pose, ending_pose, walking_summary, capture_end, walk,
            capture_status, live_camera, start_live, stop_live, fallback, status_timer,
            world_status, world_preview, saved_world, retry_world, enter,
            start_light, stop_light, light, skip_light,
            *sound_outputs,
            continue_sculpt, start_sculpt, stop_sculpt,
            topbar, discovery_art, reference_archive, environment_canvas, canvas_note,
            figure_similarity, comparison_panel, reset_controls, light_controls,
            *light_buttons, reset_zone, reset_all, capture_start, invite, finish_alone, layout_state, webcam_pane, webcam_media, preview_pane,
            live_zone_controls, *live_zone_buttons, build_map, *build_buttons, guide_points, capture_feedback, change_point,
            participants_panel, participant_cards, body_a, body_b, technical_panel, technical_status,
        ]

        camera_poll_outputs = [capture_status, fallback, start_live, stop_live, walking_summary]
        camera_poll_indices = [outputs.index(component) for component in camera_poll_outputs]

        def meter(label, value):
            if value is None:
                return f'<span class="studio-meter-label">{label} · Waiting</span>'
            return (f'<label class="studio-meter-label">{label}'
                    f'<meter min="0" max="1" value="{max(0, min(1, value)):.3f}">'
                    f'{value:.0%}</meter></label>')

        def visitor_message(note):
            if note.startswith('**World saved.**'):
                return 'World saved.'
            if note.startswith(('**Could not', '**Blender save failed.', 'Could not', 'Hand tracking unavailable.')):
                sentence = note.replace('**', '').split('. ', 1)[0].rstrip('.')
                return f'{sentence}. See Technical details.'
            return note

        def walking_display(session):
            values = session.zone_deformations.get(session.active_zone, NEUTRAL)
            pose = session.walking_end or session.walking_start
            x, y = pose['body_centre'] if pose else (None, None)
            capture = captures.get(session.session_id)
            guidance = camera_failures.get(session.session_id, '') if session.current_stage == Stage.WALK else ''
            if capture:
                guidance = ('Calibrating neutral position…' if session.walking_start is None
                            else 'Move your body left, right, up, or down.')
                if session.current_stage == Stage.WALK and capture.frames_received:
                    live = capture.live_label()
                    if not live:
                        guidance = 'Waiting for the webcam stream to resume.'
                    guidance = f'{live} · {guidance}' if live else guidance
            capture_note = visitor_message(session.movement_save_note)
            tracking = guidance or (capture.pose_status if capture else 'Capture stopped.')
            zone = (session.active_zone or 'None').title()
            note = (f"**Selected zone** · {zone}  \n{tracking}"
                    f"{' · ' + capture_note if capture_note else ''}\n\n"
                    f'<div class="studio-inline-meters">{meter("Body left to right", x)}'
                    f'{meter("Body top to bottom", y)}{meter("Deformation amount", values["energy"])}</div>')
            return (
                pose_diagram(session.walking_start), pose_diagram(session.walking_end),
                gr.update(value=note, visible=session.current_stage == Stage.WALK or (session.current_stage == Stage.INVITE and bool(capture))),
            )

        def walking_status(session):
            capture = captures.get(session.session_id)
            camera = (capture.status(automatic=session.current_stage == Stage.WALK) if capture else
                      '**Webcam frames received** · Capture stopped.\n\n'
                      '**Tracking mode** · Not tracking.\n\n**Blender updates sent** · Capture stopped.')
            failure = camera_failures.get(session.session_id) if session.current_stage == Stage.WALK else ''
            return '\n\n'.join(part for part in (failure, bridge.status(session), camera, session.movement_save_note)
                               if part)

        def lighting_status(session):
            capture = light_captures.get(session.session_id)
            status = capture.tracking_status if capture else 'Light control is stopped.'
            if capture:
                last = capture.started_at if capture.last_frame is None else capture.last_frame
                if time.monotonic() - last > 3:
                    status = 'No recent webcam frames. Check camera access or select Record in the webcam panel.'
            openness = session.hand_light_value
            point = session.selected_light
            brightness = (1 if openness is None else light_intensity(openness)) / 2.5
            note = visitor_message(session.light_control_note)
            return (f'**Selected light** · {point or "None"}  \n'
                    f'**Tracking status** · {status}'
                    f'{" · " + note if note else ""}\n\n'
                    f'<div class="studio-inline-meters">{meter("Hand openness", openness)}'
                    f'{meter("Brightness", brightness if point else None)}</div>')

        def sound_display(session):
            capture = sound_captures.get(session.session_id)
            colour = session.sound_colour_intensity
            floor = capture.noise_floor if capture else None
            rms = capture.rms if capture else None
            current = .34 if colour is None else colour
            tracking = capture.status if capture else session.sound_note or 'Microphone is off.'
            status = f'**Audio tracking status** · {visitor_message(tracking)}'
            palette = (session.world_layout or {}).get('palette') or [(.64, .61, .58)]
            if session.participant_slot == 'B':
                palette = [cool_painting_colour(rgb) for rgb in palette]

            def swatches(amount):
                return ''.join(
                    '<i style="background:#{:02x}{:02x}{:02x}"></i>'.format(
                        *(round(255 * channel) for channel in sound_colour(rgb, amount)))
                    for rgb in palette
                )

            sound_level = min(1, max(0, ((rms or 0) - (floor or 0)) / REFERENCE_RMS))
            step = 0 if current < .18 else 1 if current < .82 else 2
            legend = (
                ('Silence', 'Desaturated grey', 0),
                ('Quiet', 'Painting colours', .34),
                ('Loud', 'Saturated colour and soft glow', 1),
            )
            guide = ''.join(
                f'<li data-current="{index == step}"><span>{name}<small>{detail}</small></span>'
                f'<span class="studio-palette" aria-hidden="true">{swatches(amount)}</span></li>'
                for index, (name, detail, amount) in enumerate(legend)
            )
            visual = (
                '<div class="studio-sound-readout"><div><span>Live sound</span>'
                f'<meter aria-label="Sound above ambient" min="0" max="1" value="{sound_level:.3f}"></meter></div>'
                f'<div><span>Current colour</span><span class="studio-palette">{swatches(current)}</span></div>'
                f'</div><ol class="studio-colour-guide">{guide}</ol>'
            )
            saving = session.sound_save_pending
            manual = capture is None and session.sound_microphone_unavailable
            return (status, gr.update(active=capture is not None),
                    gr.update(interactive=capture is None and not saving,
                              value='Retry Microphone' if manual else 'Start Sound Control'),
                    gr.update(interactive=capture is not None or saving,
                              value='Retry colour save' if saving and capture is None else 'Stop Sound Control'),
                    gr.update(interactive=manual),
                    gr.update(interactive=capture is None and not saving),
                    gr.update(interactive=manual), visual)

        def sculpt_status(session):
            capture = sculpt_captures.get(session.session_id)
            status = capture.status if capture else session.sculpting_note or 'Hand sculpting is off.'
            if capture and capture.last_frame is None and time.monotonic() - capture.started_at > 5:
                status = 'No webcam frames. Check camera access or select Record in the webcam panel.'
            status = visitor_message(status)
            point = session.selected_build_point or 'None'
            count = len(session.completed_sculptures)
            return (f'**Selected build point** · {point}  \n{status} · {count} saved'
                    f'{meter("Movement energy", capture.energy) if capture else ""}')

        def canvas_caption(session, ready):
            if session.current_stage >= Stage.ENTER_PAINTING:
                if ready:
                    return escape((session.chosen_world or {}).get('title') or 'World preview') + ' · Initial render'
                return caption(session.chosen_world)
            return ''

        def session_details(session, local_preview=False):
            if session.current_stage == Stage.FIND_BODY:
                return ''
            message = bridge.status(session).lower()
            identifier = session.session_id
            stage = session.current_stage
            capture = captures.get(identifier) or light_captures.get(identifier) or sculpt_captures.get(identifier)
            sound = sound_captures.get(identifier)
            saving = not capture and not sound and (
                (stage == Stage.WALK and session.movement_save_pending and not session.movement_save_note)
                or (stage == Stage.LIGHT and session.light_control_status == 'active')
                or (stage == Stage.SOUND and session.sound_save_pending and not session.sound_note)
                or (stage == Stage.SCULPT and session.sculpture_save_pending and not session.sculpting_note)
            )
            if 'disconnected' in message:
                blender = 'Offline'
            elif 'could not' in message or session.world_error:
                blender = 'Error'
            elif saving:
                blender = 'Saving'
            else:
                blender = 'Connected'
            camera = 'Preview' if local_preview else 'Idle'
            if capture:
                last = capture.last_frame
                if last is None:
                    camera = 'Starting' if time.monotonic() - capture.started_at < 5 else 'Unavailable'
                else:
                    camera = 'Tracking' if time.monotonic() - last < 3 else 'Unavailable'
            microphone = 'Idle'
            if sound:
                microphone = 'Listening' if sound.last_sample > 0 and sound.status.startswith(('Listening', 'Calibrating')) else 'Starting'
            elif session.sound_microphone_unavailable:
                microphone = 'Unavailable'
            details = technical_readout(session.session_id, blender, camera, microphone)
            diagnoses = [session.world_error, session.movement_save_note, session.light_control_note,
                         session.sound_note, session.sculpting_note,
                         getattr(capture, 'update_error', ''), getattr(sound, 'status', '')]
            for note in diagnoses:
                if note and (note == session.world_error or visitor_message(note).endswith('See Technical details.')):
                    details += f'<p>{escape(note.replace("**", ""))}</p>'
            return details

        def refresh_header(identifier, camera_preview):
            if identifier is None:
                return gr.skip()
            session = active_session(store.load(identifier))
            if session.current_stage == Stage.FIND_BODY:
                return gr.skip()
            return session_details(session, camera_preview == 'preview')

        def world_asset_url(path):
            return f'gradio_api/file={quote(str(path), safe="/")}'

        def participant_display(root, session, *, main_preview=False):
            if root.current_stage not in (Stage.INVITE, Stage.SHARED_SPACE):
                return ''
            guest = session if session.participant_slot == 'B' else (
                store.load(root.body_b_id) if root.body_b_id else None)
            cards = []
            for slot, person, accent in (('A', root, '#82543f'), ('B', guest, '#443a94')):
                complete = bool(person and (slot == 'A' or person.current_stage == Stage.INVITE))
                status = 'completed' if complete else 'setup in progress' if person else 'awaiting invitation'
                selected = root.participant_view == slot
                painting = person.chosen_world or person.selected_figure_painting if person else None
                def picture(path, alt, css):
                    return (f'<img class="{css}" src="{world_asset_url(path)}" '
                            f'alt="{escape(alt, quote=True)}">' if path else '')
                thumb = picture(image_path(painting), caption(painting), 'studio-participant-thumb')
                preview = picture(person.completed_preview or person.world_preview if person else None,
                                  f'Body {slot} world preview', 'studio-participant-preview')
                if main_preview and person is session:
                    preview = ''
                elif not preview:
                    preview = '<p>World preview pending</p>'
                detail = caption(painting) if painting else 'Painting to be chosen'
                step = (f'<p>Step {person.current_stage.value} of 8 · '
                        f'{STAGE_TITLES[person.current_stage.value - 1]}</p>' if person and not complete else '')
                destination = (f'Build point: {person.selected_build_point.capitalize()}'
                               if person and person.selected_build_point else '')
                cards.append(f'<article style="--participant-accent:{accent}" data-active="{str(selected).lower()}">'
                             f'<h3>Body {slot} world</h3><p>Participant {slot} — {status}</p>'
                             f'<p>{"Active participant" if selected and not complete else "Read-only preview"}</p>'
                             f'<p>{"Painting palette · amber accent" if slot == "A" else "Cool painting palette · violet accent"}</p>'
                             f'{thumb}<p>{detail}</p>{preview}'
                             f'{step}<p>{escape(destination)}</p></article>')
            return '<div class="studio-participant-cards">' + ''.join(cards) + '</div>'

        def shared_summary(session):
            save = {'saved': 'Shared world saved', 'deferred': 'Shared build deferred'}
            cards = []
            guest = store.load(session.body_b_id) if session.body_b_id else None
            for slot, person in (('A', session), ('B', guest)):
                painting = (person.selected_figure_painting or person.chosen_world) if person else None
                environment = caption(person.chosen_world) if person and person.world_layout else 'No environment'
                forms = person.completed_sculptures.values() if person else ()
                locations = ', '.join(form.get('build_point', 'Present').capitalize() for form in forms)
                cards.extend((
                    (f'Body {slot} painting', caption(painting) if painting else 'No painting selected'),
                    (f'Body {slot} environment', environment),
                    (f'Body {slot} sculpture', locations or 'No sculpture added'),
                    (f'Body {slot} colour', colour_mode(person.sound_colour_intensity)
                     if person and person.sound_colour_intensity is not None else 'Original palette' if person else '—'),
                ))
            cards.append(('Final saved shared world', save.get(session.blender_build_status, 'Ready to build')))
            download = (f'<p><a href="{world_asset_url(session.shared_world_file)}" download>Download shared world.blend</a></p>'
                        if session.shared_world_file else '')
            return '<dl class="studio-summary">' + ''.join(
                f'<div><dt>{title}</dt><dd>{escape(text)}</dd></div>' for title, text in cards
            ) + '</dl>' + download

        def render(session, root=None):
            root = root or session
            guest = session.participant_slot == 'B'
            participant_mode = root.current_stage in (Stage.INVITE, Stage.SHARED_SPACE)
            stage = session.current_stage
            title = {
                Stage.WALK: 'Body Control', Stage.LIGHT: 'Light Control', Stage.SOUND: 'Sound Control',
                Stage.SCULPT: 'Hand Sculpting', Stage.INVITE: 'Second Participant',
                Stage.SHARED_SPACE: 'Shared World',
            }.get(stage, STAGE_TITLES[stage.value - 1])
            instruction = {
                Stage.DECIDE_WORLD: 'Enter this painting or choose another world.',
                Stage.CHOOSE_WORLD: 'Browse paintings to find a world of your own.',
                Stage.ENTER_PAINTING: 'Enter when your painting world is ready.',
                Stage.WALK: 'Select a zone, then move your body to shape it.',
                Stage.LIGHT: 'Open or close your hand to change the selected light.',
                Stage.SOUND: 'Pause to calibrate, then speak to bring out the colours.',
                Stage.SCULPT: 'Choose a build point, then move your hand to sculpt there.',
                Stage.INVITE: 'Invite another person to create a world beside yours.',
                Stage.SHARED_SPACE: 'Save the environments and sculptures together.',
            }.get(stage, '')
            figure = session.selected_figure_painting
            participant = session.participant_1
            similarity = participant.get('pose_similarity') if participant else None
            comparison = pose_comparison(figure, participant) if stage == Stage.DECIDE_WORLD else ''
            score = f'{similarity:.1%}' if similarity is not None else '—'
            score_label = 'Pose similarity' if similarity is not None else 'Saved painted pose'
            status = shared_summary(session) if stage == Stage.SHARED_SPACE else ''
            world_note = caption(session.chosen_world)
            show_reference = session.world_choice == 'rejected'
            body_stage = stage == Stage.WALK
            active = session.session_id in captures and body_stage
            zone_ready = bool(session.active_zone)
            light_active = session.session_id in light_captures and stage == Stage.LIGHT
            sculpt_stage = stage == Stage.SCULPT
            sculpt_active = sculpt_stage and session.session_id in sculpt_captures
            sculpt_pending = session.sculpture_save_pending is not None
            camera_active = active or light_active or sculpt_active
            walk_stage = stage == Stage.WALK
            camera_visible = walk_stage or camera_active or stage in (Stage.LIGHT, Stage.SCULPT)
            show_fallback = walk_stage and not active and session.session_id in camera_failures
            light_pending = session.light_control_status == 'save_pending'
            ready = bool(session.world_file and session.world_preview and not session.world_error)
            show_regions = body_stage and not sculpt_active
            selected = session.active_zone
            creation_note = ''
            if stage == Stage.ENTER_PAINTING:
                if session.world_error:
                    creation_note = 'The world could not be created. Check Technical details or retry.'
                else:
                    creation_note = '**World created**' if ready else 'Creating the Blender world…'
            main_preview = ready and Stage.ENTER_PAINTING <= stage <= Stage.SCULPT
            return (
                f'## {"Body B · " if guest else ""}{title}', instruction,
                progress(root if participant_mode else session,
                         selected_accent(session)),
                *(gr.update(visible=stage == key) for key in panels),
                gr.update(value=image_path(figure), visible=stage == Stage.DECIDE_WORLD), artwork_caption(figure) if figure else '',
                gr.update(value=image_path(session.chosen_world), visible=stage >= Stage.ENTER_PAINTING and not ready),
                world_note if not ready else '',
                gr.update(value=image_path(figure) if show_reference else None, visible=show_reference),
                gr.update(value=caption(figure) if show_reference else '', visible=show_reference),
                status, *walking_display(session),
                gr.update(interactive=zone_ready and not active and not session.movement_save_pending
                          and session.walking_start is not None),
                gr.update(interactive=not active and not session.movement_save_pending and session.movement_captured),
                walking_status(session) if active or stage == Stage.WALK else
                sculpt_status(session) if sculpt_stage else lighting_status(session) if stage == Stage.LIGHT else '',
                gr.update(visible=camera_visible, interactive=camera_visible, value=None),
                gr.update(visible=walk_stage,
                          interactive=zone_ready and not active and not session.movement_save_pending),
                gr.update(visible=walk_stage, interactive=active or session.movement_save_pending,
                          value='Retry Blender save' if session.movement_save_pending and not active
                          else 'Stop Live Body Control'),
                gr.update(visible=show_fallback) if show_fallback else gr.update(visible=False, open=False),
                gr.update(active=sculpt_stage or stage in (Stage.WALK, Stage.LIGHT)),
                creation_note, gr.update(value=session.world_preview, visible=main_preview),
                gr.update(value=session.shared_world_file or session.world_file, visible=ready),
                gr.update(visible=bool(session.world_error) or (guest and stage == Stage.ENTER_PAINTING and not ready)),
                gr.update(interactive=ready),
                gr.update(interactive=bool(session.selected_light) and not light_active and not light_pending),
                gr.update(interactive=light_active or light_pending,
                          value='Retry light save' if light_pending else 'Stop Light Control'),
                gr.update(interactive=session.light_control_status == 'complete'),
                gr.update(interactive=not light_active),
                *sound_display(session),
                gr.update(interactive=not sculpt_active and not sculpt_pending and
                          (session.completed_sculptures or (session.sculpting_unavailable and not guest)),
                          value='Complete Body B' if guest else 'Continue to Invite Another Body'),
                gr.update(interactive=bool(session.selected_build_point) and not sculpt_active and not sculpt_pending),
                gr.update(interactive=sculpt_active or sculpt_pending,
                          value='Retry sculpture save' if sculpt_pending and not sculpt_active else 'Stop Hand Sculpting'),
                masthead(root.current_stage, archive=stage == Stage.FIND_BODY, matched=figure, similarity=similarity),
                gr.update(visible=stage == Stage.FIND_BODY),
                gr.update(visible=stage == Stage.CHOOSE_WORLD),
                gr.update(visible=stage == Stage.CHOOSE_WORLD),
                canvas_caption(session, ready),
                f'<div class="studio-score"><span>{score_label}</span><strong>{score}</strong></div>',
                gr.update(value=comparison, visible=bool(comparison)),
                gr.update(visible=body_stage),
                gr.update(visible=stage == Stage.LIGHT),
                *(gr.update(variant='primary' if session.selected_light == point else 'secondary')
                  for point in LIGHTS),
                gr.update(interactive=zone_ready and not sculpt_active),
                gr.update(interactive=not sculpt_active),
                gr.update(interactive=zone_ready and not active and not session.movement_save_pending),
                gr.update(visible=not root.body_b_id),
                gr.update(visible=not root.body_b_id),
                f'<span data-stage-layout="{stage.name.lower()}" data-body-live="{str(active).lower()}"></span>',
                gr.update(visible=camera_visible or show_regions),
                gr.update(visible=camera_visible),
                gr.update(visible=main_preview),
                gr.update(visible=show_regions),
                *(gr.update(variant='primary' if selected == zone else 'secondary') for zone in ZONES),
                gr.update(visible=sculpt_stage),
                *(gr.update(variant='primary' if point == session.selected_build_point else 'secondary',
                            interactive=not sculpt_active and not sculpt_pending)
                  for point in BUILD_POINTS),
                gr.update(value=stage in GUIDE_STAGES and bridge.guide_visibility.get(session.session_id, True),
                          visible=stage in GUIDE_STAGES, interactive=stage in GUIDE_STAGES),
                gr.update(visible=stage in (Stage.LIGHT, Stage.SCULPT) and not active),
                gr.update(visible=sculpt_stage and bool(session.selected_build_point),
                          interactive=not sculpt_active and not sculpt_pending),
                gr.update(visible=participant_mode),
                gr.update(value=participant_display(root, session, main_preview=main_preview), visible=participant_mode),
                gr.update(variant='primary' if root.participant_view == 'A' else 'secondary',
                          interactive=bool(root.body_b_id) and not camera_active and session.session_id not in sound_captures),
                gr.update(variant='primary' if root.participant_view == 'B' else 'secondary',
                          interactive=bool(root.body_b_id) and not camera_active and session.session_id not in sound_captures),
                gr.update(visible=stage != Stage.FIND_BODY), session_details(session),

            )

        def search_results(term):
            records = search_environments(term)
            choices = [
                (' — '.join(value for value in (r['title'], r['artist']) if value),
                 r['filename'])
                for r in records
            ]
            if not records:
                note = 'No paintings found. Try a different word or clear the search to browse all paintings.'
            else:
                note = ''
            return gr.update(choices=choices, value=None), note, gr.update(value=None, visible=False), '', gr.update(interactive=False)

        def preview_world(filename):
            painting = environment(filename)
            visible = painting is not None
            return gr.update(value=image_path(painting), visible=visible), caption(painting), gr.update(interactive=visible)

        def begin():
            session = store.create()
            return (session.session_id, *render(session), *search_results(''))

        def transition(action, clear_capture=False, keep_camera=False):
            def apply(identifier, *values):
                if identifier is None:
                    raise gr.Error('The session is still loading. Try again in a moment.')
                with session_locks[identifier]:
                    try:
                        root = store.load(identifier)
                        session = active_session(root)
                        previous_stage = session.current_stage
                        action(session, *values)
                        store.save(session)
                        if session.participant_slot == 'B' and session.current_stage == Stage.INVITE:
                            root.invite()
                            store.save(root)
                        point_stages = GUIDE_STAGES
                        if previous_stage != session.current_stage and (
                            previous_stage in point_stages or session.current_stage in point_stages
                        ):
                            refresh_stage_points(session)
                    except (ValueError, OSError, RuntimeError) as error:
                        raise gr.Error(str(error)) from error
                    rendered = render(active_session(root), root)
                    if keep_camera:
                        rendered = tuple(gr.skip() if output is live_camera else value
                                         for output, value in zip(outputs, rendered))
                    return (*rendered, None) if clear_capture else rendered
            return apply

        def find_match(session, photo):
            session.record_match(*match_upload(read_stage_one_image(photo)))

        def choose_archive_world(session, filename):
            painting = figure(filename)
            if painting is None:
                raise ValueError('Select a painting from the Figure Archive.')
            session.record_match(painting, {'source': 'figure archive selection'})
            session.decide(True)

        def create_world(session):
            session._require(Stage.ENTER_PAINTING)
            painting = session.chosen_world
            if session.world_file and session.world_preview and not session.world_error:
                return
            try:
                anchor = painted_figure_anchor(painting, (session.participant_1 or {}).get('reference_pose_id'))
                session.world_layout = painting_layout(image_path(painting), anchor)
                session.world_file, session.world_preview = bridge.create(session)
                session.world_error = None
            except (OSError, RuntimeError, ValueError) as error:
                session.world_error = str(error)
                session.world_file = session.world_preview = None

        def reanchor_body(session):
            session.walking_start = session.walking_end = None
            if session.session_id in captures:
                capture = captures[session.session_id]
                capture.last_centre = capture.last_motion_time = None
                capture.pose_status = 'Waiting for a frame.'

        def select_zone(session, zone):
            previous = session.active_zone
            baseline, pose = session.walking_start, session.walking_end
            session.select_zone(zone)
            if previous != zone:
                capture = captures.get(session.session_id)
                if session.current_stage == Stage.WALK and capture:
                    session.walking_start, session.walking_end = baseline, pose
                    session.walking_base = capture.zone_bases.get(zone, NEUTRAL).copy()
                else:
                    reanchor_body(session)
                try:
                    bridge.connect()
                    bridge.publish(session)
                except (OSError, RuntimeError, ValueError) as error:
                    session.movement_save_note = f'**Could not highlight the region in Blender.** {escape(str(error))}'

        def reset_zones(session, *, all_zones=False):
            if session.session_id in sculpt_captures:
                raise ValueError('Stop hand sculpting before resetting a zone.')
            had_deformation = bool(session.zone_deformations) if all_zones else session.active_zone in session.zone_deformations
            session.reset_zones(all_zones=all_zones)
            reanchor_body(session)
            if session.session_id in captures:
                capture = captures[session.session_id]
                capture.world_changed |= had_deformation
                if capture.zone_bases is not None:
                    if all_zones:
                        capture.zone_bases.clear()
                    else:
                        capture.zone_bases.pop(session.active_zone, None)
                try:
                    bridge.publish(session)
                except (OSError, RuntimeError, ValueError) as error:
                    capture.update_error = f'Could not reset the zone in Blender. {escape(str(error))}'
            else:
                stop_capture(session)

        def start_capture(session):
            session.require_zone()
            if session.session_id in captures or session.movement_save_pending:
                return
            if session.session_id in sculpt_captures or session.sculpture_save_pending:
                raise ValueError('Finish saving the hand sculpture before starting body control.')
            try:
                bridge.connect()
                bridge.publish(session, show=True)
            except (OSError, RuntimeError, ValueError) as error:
                if session.current_stage == Stage.WALK:
                    raise ValueError(f'Could not start live body control. {error}') from error
                session.movement_save_note = f'**Could not start live capture.** {escape(str(error))}'
                return
            camera_failures.pop(session.session_id, None)
            reanchor_body(session)
            session.movement_save_pending = True
            session.movement_save_note = ''
            captures[session.session_id] = LiveCapture(
                time.monotonic(), zone_bases=session.zone_deformations.copy())


        def stop_capture(session):
            session.require_body_stage()
            captures.pop(session.session_id, None)
            session.movement_save_pending = True
            try:
                session.world_file = bridge.save(session)
                session.movement_save_pending = False
                session.movement_save_note = f'**World saved.** `{session.world_file}`'
            except (OSError, RuntimeError, ValueError) as error:
                session.movement_save_note = f'**Blender save failed.** {escape(str(error))}'

        def take_snapshot(session, frame, *, starting):
            session._require(Stage.WALK)
            if session.session_id in captures:
                raise ValueError('Stop live control before using the snapshot fallback.')
            if session.session_id not in camera_failures:
                raise ValueError('The snapshot fallback is available after a live camera or stream failure.')
            if session.movement_save_pending:
                raise ValueError('Retry the Blender save before capturing another position.')
            session.require_zone()
            pose = snapshot_pose(frame)
            if starting:
                session.record_walking_start(pose)
            else:
                session.record_walking_end(pose)
                stop_capture(session)

        def refresh_stage_points(session):
            if not session.world_layout:
                return
            try:
                bridge.connect()
                bridge.publish(session)
            except (OSError, RuntimeError, ValueError) as error:
                log.info('Could not refresh Blender point markers: %s', error)

        def select_light_point(session, point):
            session.select_light(point)
            refresh_stage_points(session)

        def select_build_point(session, point):
            if session.session_id in captures or session.session_id in sculpt_captures or session.sculpture_save_pending:
                raise ValueError('Finish the current capture before changing the build point.')
            session.select_build_point(point)
            refresh_stage_points(session)

        def start_light_control(session):
            session._require(Stage.LIGHT)
            if session.selected_light is None:
                raise ValueError('Select a light in the Control Map before starting light control.')
            if session.session_id in light_captures or session.light_control_status == 'save_pending':
                return
            try:
                tracker = hand_tracker()
                bridge.connect()
                bridge.publish(session, show=True)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                session.light_control_note = f'**Could not start light control.** {escape(str(error))}'
                return
            session.light_control_status = 'active'
            session.light_control_note = ''
            light_captures[session.session_id] = LightCapture(time.monotonic(), tracker=tracker)

        def stop_light_control(session):
            session._require(Stage.LIGHT)
            light_captures.pop(session.session_id, None)
            if not session.light_openness:
                session.light_control_status = 'pending'
                session.light_control_note = SHOW_HAND
                return
            try:
                session.world_file = bridge.save(session)
                session.light_control_status = 'complete'
                session.light_control_note = '**Lighting saved.**'
            except (OSError, RuntimeError, ValueError) as error:
                session.light_control_status = 'save_pending'
                session.light_control_note = f'**Could not save the lighting.** {escape(str(error))}'

        def skip_light_control(session):
            session._require(Stage.LIGHT)
            if session.session_id in light_captures:
                raise ValueError('Stop light control before skipping this stage.')
            session.light_control_status = 'skipped'
            session.advance(Stage.LIGHT)

        def start_sound_control(session):
            session._require(Stage.SOUND)
            if session.session_id in sound_captures or session.sound_save_pending:
                return
            session.sound_note = ''
            session.sound_microphone_unavailable = False
            colour = session.sound_colour_intensity
            sound_captures[session.session_id] = SoundCapture(time.monotonic(), 0 if colour is None else colour)

        def save_sound_control(session):
            if session.sound_colour_intensity is None:
                return
            try:
                session.world_file = bridge.save(session, show=True)
                session.sound_save_pending = False
                session.sound_note = 'Colour saved.'
            except (OSError, RuntimeError, ValueError) as error:
                session.sound_save_pending = True
                session.sound_note = f'Could not save colour. {escape(str(error))}'

        def stop_sound_control(session):
            session._require(Stage.SOUND)
            sound_captures.pop(session.session_id, None)
            save_sound_control(session)

        def apply_manual_colour(session, percent):
            session._require(Stage.SOUND)
            if session.session_id in sound_captures or not session.sound_microphone_unavailable:
                raise ValueError('Manual colour control is available only when the microphone is unavailable.')
            if not 0 <= percent <= 100:
                raise ValueError('Colour intensity must be between 0% and 100%.')
            session.sound_colour_intensity = percent / 100
            save_sound_control(session)

        def continue_from_sound(session):
            if session.session_id in sound_captures:
                raise ValueError('Stop sound control to save the colour before continuing.')
            session.advance(Stage.SOUND)

        def sound_frame(identifier, payload):
            if identifier is None:
                return (gr.skip(),) * len(sound_outputs)
            with session_locks[identifier]:
                session = active_session(store.load(identifier))
                identifier = session.session_id
                capture = sound_captures.get(identifier)
                if capture is None:
                    return (gr.skip(),) * len(sound_outputs)
                if session.current_stage != Stage.SOUND:
                    return (gr.skip(),) * len(sound_outputs)
                try:
                    failure = capture.sample(payload, time.monotonic())
                except (ValueError, TypeError, KeyError):
                    capture.status = 'Waiting for valid microphone levels.'
                    display = sound_display(session)
                    return (display[0], *((gr.skip(),) * (len(sound_outputs) - 2)), display[-1])
                if failure:
                    sound_captures.pop(identifier)
                    session.sound_note = failure
                    session.sound_microphone_unavailable = True
                    store.save(session)
                    return sound_display(session)
                elif capture.status.startswith('Listening'):
                    colour = round(capture.colour, 3)
                    previous = session.sound_colour_intensity
                    if colour != previous:
                        session.sound_colour_intensity = colour
                        try:
                            bridge.connect()
                            bridge.publish(session, show=previous is None)
                        except (OSError, RuntimeError, ValueError) as error:
                            session.sound_colour_intensity = previous
                            capture.status = f'Could not send colour to Blender. {escape(str(error))}'
                        else:
                            session.sound_save_pending = True
                            store.save(session)
                display = sound_display(session)
                return (display[0], *((gr.skip(),) * (len(sound_outputs) - 2)), display[-1])

        def process_light_frame(session, capture, image):
            try:
                landmarks = capture.tracker.landmarks(image)
                openness = None if landmarks is None else hand_openness(landmarks)
            except ValueError:
                openness = None
            except (OSError, RuntimeError):
                log.exception('Studio v2 hand landmark tracking failed')
                capture.tracking_status = 'Hand tracking failed. Stop and restart light control to retry.'
                return lighting_status(session)
            if openness is None:
                capture.tracking_status = SHOW_HAND
                return lighting_status(session)

            previous = session.hand_light_value
            value = round(smooth_openness(previous, openness), 3)
            capture.tracking_status = 'Tracking one hand.'
            if value != previous or capture.update_pending:
                session.light_openness[session.selected_light] = value
                store.save(session)
                try:
                    bridge.publish(session)
                    capture.update_pending = False
                except (OSError, RuntimeError, ValueError) as error:
                    capture.update_pending = True
                    capture.tracking_status += f' Could not send lighting to Blender. {escape(str(error))}'
            return lighting_status(session)

        def start_sculpting(session):
            stage = session.current_stage
            if stage != Stage.SCULPT:
                raise ValueError('Hand sculpting is unavailable at the current stage.')
            if session.session_id in captures or session.movement_save_pending:
                raise ValueError('Finish body control before starting hand sculpting.')
            if session.session_id in sculpt_captures or session.sculpture_save_pending:
                return
            if not session.selected_build_point:
                raise ValueError('Choose a point on the build map before starting.')
            try:
                tracker = hand_tracker(2)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                session.sculpting_unavailable = True
                session.sculpting_note = f'Hand tracking unavailable. {escape(str(error))}'
                return
            session.sculpting_note = ''
            session.sculpting_unavailable = False
            bridge.connect()
            identifier = session.begin_sculpture()
            bridge.publish(session)
            sculpt_captures[session.session_id] = SculptCapture(
                time.monotonic(), tracker=tracker, sculpture_id=identifier,
                build_point=session.selected_build_point,
            )

        def stop_sculpting(session):
            session._require(Stage.SCULPT)
            capture = sculpt_captures.pop(session.session_id, None)
            identifier = session.sculpture_save_pending
            if not identifier:
                return
            form = session.hand_sculptures[identifier]
            try:
                if form.get('sections'):
                    form['complete'] = True
                    session.world_file = bridge.save(session)
                    session.sculpting_note = '**Sculpture saved.** Choose a point to create another.'
                else:
                    # An empty capture has no form to preserve.
                    session.hand_sculptures.pop(identifier)
                    try:
                        bridge.connect()
                        bridge.publish(session)
                    except (OSError, RuntimeError, ValueError):
                        session.hand_sculptures[identifier] = form
                        raise
                    session.sculpting_unavailable = capture is None or capture.last_hand_at is None
                    session.sculpting_note = 'No sculpture was formed. Try moving your hand through the frame.'
                session.sculpture_save_pending = None
            except (OSError, RuntimeError, ValueError) as error:
                session.sculpting_note = f'Could not save sculpture. {escape(str(error))}'

        def process_sculpt_frame(session, capture, image, now):
            try:
                hands = capture.tracker.observations(image)
            except (OSError, RuntimeError, ValueError):
                capture.status = 'Hand tracking unavailable. Stop and restart hand sculpting to retry.'
                return sculpt_status(session)
            if capture.observe(hands, now, session.world_layout):
                session.hand_sculptures[capture.sculpture_id].update(
                    sections=capture.sections, volume=capture.volume,
                )
                store.save(session)
                capture.publish_pending = True
            if capture.publish_pending:
                try:
                    bridge.connect()
                    bridge.publish(session)
                    capture.publish_pending = False
                except (OSError, RuntimeError, ValueError) as error:
                    capture.status += f' Could not send growth to Blender. {escape(str(error))}'
            return sculpt_status(session)

        def continue_from_sculpt(session):
            if session.session_id in sculpt_captures:
                raise ValueError('Stop hand sculpting before continuing.')
            if session.participant_slot == 'B' and not session.completed_sculptures:
                raise ValueError('Grow and save Body B’s sculpture before continuing.')
            session.advance(Stage.SCULPT)
            if session.participant_slot == 'B':
                session.completed_preview = bridge.snapshot(session)
            session.sculpting_note = ''

        def participant_action(action, *, clear_photo=False):
            def apply(identifier):
                with session_locks[identifier]:
                    root = store.load(identifier)
                    current = active_session(root)
                    if any(current.session_id in group for group in
                           (captures, light_captures, sound_captures, sculpt_captures)):
                        raise gr.Error('Stop live capture before switching participants.')
                    try:
                        action(root)
                    except (ValueError, OSError, RuntimeError) as error:
                        raise gr.Error(str(error)) from error
                    store.save(root)
                    rendered = render(active_session(root), root)
                    return (*rendered, None) if clear_photo else rendered
            return apply

        def invite_body(root):
            root._require(Stage.INVITE)
            if root.body_b_id:
                raise ValueError('Body B already has a workspace.')
            if root.world_layout and root.world_file:
                root.completed_preview = bridge.snapshot(root)
            root.body_b_id = store.create(parent_session_id=root.session_id).session_id
            root.participant_view = 'B'

        def finish_without_guest(root):
            if root.body_b_id:
                raise ValueError('Complete Body B’s workflow before building the shared world.')
            root.invite()

        def switch_body(root, slot):
            if root.current_stage not in (Stage.INVITE, Stage.SHARED_SPACE) or not root.body_b_id:
                raise ValueError('Invite Body B before switching participants.')
            guest = store.load(root.body_b_id)
            if root.current_stage == Stage.INVITE and guest.world_layout and guest.current_stage in GUIDE_STAGES:
                try:
                    bridge.connect()
                    bridge.publish(guest, hide_guides=slot == 'A')
                except (OSError, RuntimeError, ValueError) as error:
                    log.info('Could not refresh Body B guide visibility: %s', error)
            root.participant_view = slot

        def build_shared_space(session):
            session._require(Stage.SHARED_SPACE)
            try:
                if session.body_b_id:
                    guest = store.load(session.body_b_id)
                    if guest.current_stage != Stage.INVITE or not guest.completed_sculptures:
                        raise ValueError('Complete Body B’s world and sculpture before saving.')
                    session.shared_world_file = bridge.save_shared(session, guest)
                elif session.hand_sculptures:
                    session.world_file = bridge.save(session)
                else:
                    session.defer_build()
                    return
            except (OSError, RuntimeError, ValueError) as error:
                raise ValueError(f'Could not save the shared world. {error}') from error
            session.blender_build_status = 'saved'

        def stream_frame(identifier, frame):
            if identifier is None or frame is None:
                return (gr.skip(),) * 4
            with session_locks[identifier]:
                session = active_session(store.load(identifier))
                return process_frame(session, frame)

        def publish_body_frame(session, capture):
            try:
                bridge.publish(session)
                capture.updates_sent += 1
                capture.update_error = ''
            except (OSError, RuntimeError, ValueError) as error:
                capture.update_error = f'Could not send live movement to Blender. {escape(str(error))}'

        def process_frame(session, frame):
            identifier = session.session_id
            lighting = session.current_stage == Stage.LIGHT
            sculpting = identifier in sculpt_captures
            if sculpting:
                capture = sculpt_captures.get(identifier)
            else:
                capture = light_captures.get(identifier) if lighting else captures.get(identifier)
            now = time.monotonic()
            walking = session.current_stage == Stage.WALK
            if capture is None or (not walking and not capture.admit(now)):
                return (gr.skip(),) * 4
            if walking:
                # Gradio already paces delivery. Process each delivered frame, even
                # when network jitter causes two callbacks to arrive close together.
                capture.last_frame = now
                capture.frames_received += 1
            try:
                image = normalize_frame(frame)
            except (OSError, TypeError, ValueError, Image.DecompressionBombError):
                if sculpting:
                    capture.status = 'Could not decode the webcam frame.'
                    return (*((gr.skip(),) * 3), sculpt_status(session))
                if lighting:
                    capture.tracking_status = 'Could not decode the received frame.'
                    return (*((gr.skip(),) * 3), lighting_status(session))
                capture.pose_status = 'Could not decode the received frame.'
                return (*walking_display(session), walking_status(session))
            if lighting:
                return (*((gr.skip(),) * 3), process_light_frame(session, capture, image))
            if sculpting:
                return (*((gr.skip(),) * 3), process_sculpt_frame(session, capture, image, now))
            capture.last_decoded_frame = now
            try:
                pose = live_pose(image, capture.last_centre)
            except ValueError:
                capture.pose_status = TRACKING_LOST
                if walking:
                    publish_body_frame(session, capture)
                return (*walking_display(session), walking_status(session))
            except (OSError, RuntimeError):
                log.exception('Studio v2 live pose inference failed')
                capture.pose_status = 'Live pose tracking failed. Stop live body control and retry.'
                return (*walking_display(session), walking_status(session))
            capture.pose_status = pose['tracking_mode']
            energy = capture.track_motion(pose['body_centre'], now)
            if energy is None:
                capture.pose_status += ' · Sudden jump ignored.'
                if walking:
                    publish_body_frame(session, capture)
                return (*walking_display(session), walking_status(session))
            if walking and session.walking_start:
                displacement = math.dist(pose['body_centre'], session.walking_start['body_centre'])
                energy = max(energy, min(1, BODY_GAIN * max(0, displacement - .015)))
            zone = session.require_zone()
            previous_controls = session.zone_deformations.get(zone)
            calibrating = session.walking_start is None
            session.record_live_pose(pose, energy)
            store.save(session)
            changed = session.zone_deformations.get(zone) != previous_controls
            capture.world_changed |= changed
            if walking or calibrating or changed or capture.update_error:
                publish_body_frame(session, capture)
            return (*walking_display(session), walking_status(session))

        def poll_status(identifier, browser_error=''):
            unchanged = (gr.skip(),) * (len(camera_poll_outputs) - 1)
            if identifier is None:
                return (gr.skip(), *unchanged, '')
            with session_locks[identifier]:
                root = store.load(identifier)
                session = active_session(root)
                identifier = session.session_id
                if session.current_stage == Stage.WALK:
                    capture = captures.get(identifier)
                    if capture:
                        now = time.monotonic()
                        last = capture.last_decoded_frame
                        failure = ''
                        if last is None and (browser_error == 'unavailable' or now - capture.started_at > 10):
                            failure = BODY_CAMERA_UNAVAILABLE
                        if failure:
                            captures.pop(identifier)
                            camera_failures[identifier] = failure
                            # Preserve changes already received by Blender for saving.
                            session.movement_save_pending = capture.world_changed
                            store.save(session)
                            rendered = render(session, root)
                            return (*(rendered[index] for index in camera_poll_indices), 'stop')
                        if capture.last_frame is not None and not capture.live_label(now):
                            return (walking_status(session), *unchanged[:-1], walking_display(session)[2], '')
                    return (walking_status(session), *unchanged, '')
                if session.current_stage == Stage.SCULPT:
                    status = sculpt_status(session)
                elif session.current_stage == Stage.LIGHT:
                    status = lighting_status(session)
                else:
                    status = gr.skip()
                return (status, *unchanged, '')

        app.load(begin, outputs=[session_id, *outputs, picker, result_count,
                                 environment_image, environment_caption, choose])
        search_outputs = [picker, result_count, environment_image, environment_caption, choose]
        search.click(search_results, query, search_outputs)
        query.submit(search_results, query, search_outputs)
        picker.change(preview_world, picker, [environment_image, environment_caption, choose])

        actions = (
            (sample, lambda session: session.record_match(*sample_match()), []),
            (no, lambda session: session.decide(False), []),
            (retry_world, create_world, []),
            (enter, lambda session: session.enter_world(), []),
            (walk, lambda session: session.advance(Stage.WALK), []),
            (light, lambda session: session.advance(Stage.LIGHT), []),
            (skip_light, skip_light_control, []),
            (apply_colour, apply_manual_colour, [manual_colour]),
            (next_sound, continue_from_sound, []),
            (build, build_shared_space, []),
        )
        archive_entry = enter_archive.click(
            transition(choose_archive_world), [session_id, archive_default], outputs, js=ARCHIVE_ENTRY_JS,
            concurrency_id='studio_v2_transitions', concurrency_limit=1,
        )
        archive_entry.success(transition(create_world), session_id, outputs,
                              concurrency_id='studio_v2_transitions', concurrency_limit=1)
        use_camera.click(fn=None, js=archive_source_js('camera'), queue=False)
        upload.click(fn=None, js=archive_source_js('upload'), queue=False)
        # Gradio still validates and caches the file before passing its metadata.
        match.click(transition(find_match), [session_id, body_image], outputs, preprocess=False,
                    concurrency_id='studio_v2_transitions', concurrency_limit=1)
        for button, action, inputs in actions:
            button.click(transition(action), [session_id, *inputs], outputs,
                         concurrency_id='studio_v2_transitions', concurrency_limit=1)
        for button, action in (
            *((button, lambda session, zone=zone: select_zone(session, zone))
              for button, zone in zip(live_zone_buttons, ZONES)),
            *((button, lambda session, point=point: select_light_point(session, point))
              for button, point in zip(light_buttons, LIGHTS)),
            *((button, lambda session, point=point: select_build_point(session, point))
              for button, point in zip(build_buttons, BUILD_POINTS)),
            (reset_zone, reset_zones), (reset_all, lambda session: reset_zones(session, all_zones=True)),
        ):
            button.click(transition(action, keep_camera=True), session_id, outputs,
                         concurrency_id='studio_v2_transitions', concurrency_limit=1)
        def toggle_guides(identifier, visible):
            with session_locks[identifier]:
                session = active_session(store.load(identifier))
                if session.current_stage not in GUIDE_STAGES:
                    return gr.update(value=False, interactive=False)
                try:
                    bridge.connect()
                    bridge.guide_visibility[session.session_id] = bool(visible)
                    bridge.publish(session)
                except (OSError, RuntimeError, ValueError) as error:
                    raise gr.Error(f'Could not update guide points. {error}') from error
                return gr.update(value=bool(visible))

        guide_points.input(toggle_guides, [session_id, guide_points], guide_points,
                           concurrency_id='studio_v2_transitions', concurrency_limit=1)
        start_body = start_live.click(
            transition(start_capture, keep_camera=True), session_id, outputs, js=REQUEST_BODY_CAMERA,
            concurrency_id='studio_v2_transitions', concurrency_limit=1,
        )
        start_body.success(fn=None, js=START_WEBCAM_STREAM, queue=False)
        for button, action in (
            (start_light, start_light_control), (start_sculpt, start_sculpting),
        ):
            hand_tool = button in (start_light, start_sculpt)
            start_event = button.click(transition(action, keep_camera=hand_tool), session_id, outputs,
                                       js=REQUEST_HAND_CAMERA if hand_tool else None,
                                       concurrency_id='studio_v2_transitions', concurrency_limit=1)
            start_event.success(fn=None, js=START_WEBCAM_STREAM, queue=False)
        continue_event = continue_sculpt.click(transition(continue_from_sculpt), session_id, outputs,
                                               concurrency_id='studio_v2_transitions', concurrency_limit=1)
        continue_event.success(fn=None, js=STOP_WEBCAM_STREAM, queue=False)
        invite.click(participant_action(invite_body, clear_photo=True), session_id, [*outputs, body_image],
                     concurrency_id='studio_v2_transitions', concurrency_limit=1)
        for button, action in ((finish_alone, finish_without_guest),
                               (body_a, lambda root: switch_body(root, 'A')),
                               (body_b, lambda root: switch_body(root, 'B'))):
            button.click(participant_action(action), session_id, outputs,
                         concurrency_id='studio_v2_transitions', concurrency_limit=1)
        change_point.click(
            fn=None, js="""() => {
                const app = document.querySelector('gradio-app');
                const selector = '.studio-build-diagram button:not([disabled])';
                (document.querySelector(selector) || app?.shadowRoot?.querySelector(selector))?.focus();
            }""",
            queue=False,
        )
        for button, action, inputs in (
            (yes, lambda session: session.decide(True), []),
            (choose, lambda session, filename: session.select_environment(environment(filename)), [picker]),
        ):
            decision = button.click(transition(action), [session_id, *inputs], outputs,
                                    concurrency_id='studio_v2_transitions', concurrency_limit=1)
            decision.success(transition(create_world), session_id, outputs,
                             concurrency_id='studio_v2_transitions', concurrency_limit=1)
        for button, record in (
            (capture_start, lambda session, frame: take_snapshot(session, frame, starting=True)),
            (capture_end, lambda session, frame: take_snapshot(session, frame, starting=False)),
        ):
            button.click(transition(record, clear_capture=True), [session_id, walking_camera],
                         [*outputs, walking_camera], concurrency_id='studio_v2_transitions',
                         concurrency_limit=1)
        # Gradio holds a streaming queue slot for the lifetime of its stream.
        # Keep control events independently schedulable.
        live_event = live_camera.stream(
            stream_frame, [session_id, live_camera],
            [starting_pose, ending_pose, walking_summary, capture_status],
            stream_every=.25, trigger_mode='multiple', show_progress='hidden',
            preprocess=False, concurrency_limit=None,
        )
        stop_live.click(transition(stop_capture, keep_camera=True), session_id, outputs, cancels=[live_event],
                        js=STOP_WEBCAM_STREAM, concurrency_id='studio_v2_transitions', concurrency_limit=1)
        stop_light.click(transition(stop_light_control, keep_camera=True), session_id, outputs, cancels=[live_event],
                         js=STOP_WEBCAM_STREAM, concurrency_id='studio_v2_transitions', concurrency_limit=1)
        stop_sculpt.click(transition(stop_sculpting, keep_camera=True), session_id, outputs, cancels=[live_event],
                         js=STOP_WEBCAM_STREAM, concurrency_id='studio_v2_transitions', concurrency_limit=1)
        start_sound.click(transition(start_sound_control), session_id, outputs, js=START_MICROPHONE,
                          concurrency_id='studio_v2_transitions', concurrency_limit=1)
        stop_sound.click(transition(stop_sound_control), session_id, outputs, js=STOP_MICROPHONE,
                         concurrency_id='studio_v2_transitions', concurrency_limit=1)
        sound_timer.tick(sound_frame, [session_id, sound_features],
                         sound_outputs,
                         js=READ_MICROPHONE, queue=False, trigger_mode='always_last', show_progress='hidden')
        camera_poll = status_timer.tick(
            poll_status, [session_id, browser_camera_error], [*camera_poll_outputs, camera_failure_signal],
            js=READ_BODY_CAMERA, queue=False, show_progress='hidden',
        )
        camera_poll.success(fn=None, inputs=camera_failure_signal, js=STOP_BODY_CAMERA_ON_FAILURE, queue=False)
        header_timer.tick(refresh_header, [session_id, camera_preview_state], technical_status,
                          js=READ_CAMERA_PREVIEW, queue=False, show_progress='hidden')

    app.app.router.routes.extend(ARCHIVE_ROUTES)
    return app


def main():
    parser = argparse.ArgumentParser(description='Run the Studio v2 guided experience.')
    parser.add_argument('--port', type=int, default=7863)
    args = parser.parse_args()
    painting_dirs = [str(ROOT / 'outputs' / f'verified_{dataset}') for dataset in (FIGURES, ENVIRONMENTS)]
    make_app().queue().launch(
        server_name='127.0.0.1', server_port=args.port, inbrowser=False,
        allowed_paths=[*painting_dirs, str(SESSION_DIR.parent / 'worlds')],
        css=CSS, theme=build_theme(), footer_links=[], app_kwargs={'routes': ARCHIVE_ROUTES},
    )


if __name__ == '__main__':
    main()
