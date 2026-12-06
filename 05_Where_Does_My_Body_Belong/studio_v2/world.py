"""Painting analysis and the local mailbox for the Blender MCP add-on."""

import json
import os
import socket
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from .hand import light_intensity
from .session import Stage
BRIDGE_SCRIPT = Path(__file__).with_name('blender_world.py')


def painting_layout(path, figure_anchor=None):
    """Translate palette and regional edge activity into spatial parameters."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        aspect = image.width / image.height
        sample = image.resize((60, 60), Image.Resampling.LANCZOS)
    quantized = sample.quantize(colors=5)
    colors = quantized.getpalette()
    order = sorted(quantized.getcolors(), reverse=True)
    palette = [[channel / 255 for channel in colors[3 * index:3 * index + 3]] for _, index in order]
    palette = (palette * 5)[:5]

    pixels = np.asarray(sample, dtype=float) / 255
    dy, dx = np.gradient(pixels, axis=(0, 1))
    # The tangent to a strong colour edge is perpendicular to its gradient.
    xx = np.sum(dx * dx, axis=2)
    yy = np.sum(dy * dy, axis=2)
    xy = -np.sum(dx * dy, axis=2)
    energy = np.sqrt((xx + yy) / 3)
    direction = .5 * np.arctan2(2 * xy.sum(), (xx - yy).sum()) + np.pi / 2
    coherence = np.hypot((xx - yy).sum(), 2 * xy.sum()) / max((xx + yy).sum(), 1e-9)
    density = float(np.clip(energy.mean() * 12, 0, 1))
    negative_space = float(np.mean(energy < .035))
    # Look at neighbourhoods around the open centre rather than tessellating the painting.
    accents = []
    for angle in (-.22, .28, 1.23, 1.63, 2.78, 3.25):
        x = round(29.5 + 19 * np.cos(angle))
        y = round(29.5 - 19 * np.sin(angle))
        region = np.s_[y - 5:y + 6, x - 5:x + 6]
        tone = pixels[region].mean(axis=(0, 1))
        color = int(np.argmin(np.linalg.norm(np.asarray(palette) - tone, axis=1)))
        accents.append({
            'detail': float(np.clip(energy[region].mean() * 12, 0, 1)),
            'direction': float(.5 * np.arctan2(2 * xy[region].sum(), (xx[region] - yy[region]).sum()) + np.pi / 2),
            'color': color,
        })
    rows, cols = np.indices(energy.shape)
    weights = energy ** 2
    if weights.sum() > 0:
        focus = [float((axis * weights).sum() / (59 * weights.sum())) for axis in (cols, rows)]
    else:
        focus = [.5, .5]
    if figure_anchor is None:
        figure_anchor = focus
    return {'width': float(np.clip(6 * aspect, 4, 9)), 'depth': 6.0,
            'density': density, 'palette': palette, 'negative_space': negative_space,
            'direction': float(direction), 'direction_strength': float(coherence),
            'contrast_anchor': focus, 'accents': accents,
            'figure_anchor': [float(np.clip(axis, 0, 1)) for axis in figure_anchor]}


def write_json(path, payload):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(payload, file, allow_nan=False, separators=(',', ':'))
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def send_mcp(code):
    """Use the null-delimited execute protocol of the configured Blender add-on."""
    address = ('127.0.0.1', int(os.environ.get('BLENDER_MCP_PORT', '9876')))
    request = json.dumps({'type': 'execute', 'code': code, 'strict_json': True}).encode() + b'\0'
    with socket.create_connection(address, timeout=2) as connection:
        connection.sendall(request)
        with connection.makefile('rb') as response:
            data = bytearray()
            while b'\0' not in data:
                chunk = response.read1(8192)
                if not chunk:
                    raise ConnectionError('Incomplete response from Blender MCP.')
                data.extend(chunk)
    reply = json.loads(data.partition(b'\0')[0])
    if reply.get('status') != 'ok':
        raise ConnectionError(reply.get('message', 'Blender MCP rejected the request.'))


GUIDE_STAGES = {Stage.WALK: 'zones', Stage.LIGHT: 'lights', Stage.SCULPT: 'build'}


class WorldBridge:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self._shows = {}
        self.guide_visibility = {}

    def connected(self):
        try:
            return time.time() - (self.directory / 'heartbeat-v16').stat().st_mtime < 4
        except FileNotFoundError:
            return False

    def connect(self):
        if self.connected():
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        spatial = BRIDGE_SCRIPT.with_name('spatial.py').read_text(encoding='utf-8')
        script = spatial + '\n' + BRIDGE_SCRIPT.read_text(encoding='utf-8')
        code = f"scope = {{'__name__': 'studio_v2_blender'}}\nexec({script!r}, scope)\nscope['install']({str(self.directory)!r})"
        try:
            send_mcp(code)
        except (OSError, ValueError) as error:
            raise ConnectionError(f'Blender MCP connection failed. {error}') from error

    def publish(self, session, *, show=False, save=False, preview=False, snapshot=False, shared=False, hide_guides=False):
        folder = self.directory / session.session_id
        folder.mkdir(parents=True, exist_ok=True)
        if show:
            self._shows[session.session_id] = uuid4().hex
        request_id = uuid4().hex
        write_json(folder / 'request.json', {
            'id': request_id,
            'parent': session.parent_session_id,
            'snapshot': snapshot, 'shared': shared,
            'layout': session.world_layout, 'zones': session.zone_deformations,
            'selected_region': session.active_zone if session.current_stage == Stage.WALK else None,
            'point_view': GUIDE_STAGES.get(session.current_stage),
            'show_guides': (not hide_guides and session.current_stage in GUIDE_STAGES
                            and self.guide_visibility.get(session.session_id, True)),
            'selected_point': (session.selected_light if session.current_stage == Stage.LIGHT else
                               session.selected_build_point if session.current_stage == Stage.SCULPT
                               else session.active_zone if session.current_stage == Stage.WALK else None),
            'lights': {name: light_intensity(value) for name, value in session.light_openness.items()},
            'lighting_view': session.current_stage in (Stage.LIGHT, Stage.SOUND),
            'sound_colour': session.sound_colour_intensity,
            'hand_sculptures': session.hand_sculptures,
            'sculpting_view': session.current_stage == Stage.SCULPT,
            'show': self._shows.get(session.session_id), 'save': save, 'preview': preview,
        })
        return request_id

    def create(self, session):
        self.connect()
        request = self.publish(session, show=True, save=True, preview=True)
        return self.wait_for_save(session, request, preview=True, timeout=60)

    def save(self, session, *, show=False):
        self.connect()
        request = self.publish(session, show=show, save=True)
        return self.wait_for_save(session, request, timeout=20)[0]

    def snapshot(self, session):
        self.connect()
        request = self.publish(session, preview=True, snapshot=True)
        return self.wait_for_save(session, request, preview=True, snapshot=True, timeout=60)[1]

    def save_shared(self, owner, guest):
        if guest.parent_session_id != owner.session_id:
            raise ValueError('Body B does not belong to this shared world.')
        self.connect()
        request = self.publish(guest, show=True, shared=True)
        return self.wait_for_save(guest, request, shared=True, timeout=60)[0]

    def wait_for_save(self, session, request, *, preview=False, snapshot=False, shared=False, timeout):
        folder = self.directory / session.session_id
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                result = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
            except FileNotFoundError:
                result = {}
            if result.get('id') == request:
                if result.get('error'):
                    raise RuntimeError(result['error'])
                output_folder = self.directory / session.parent_session_id / 'shared' if shared else folder
                world = output_folder / 'world.blend'
                image = folder / ('completed.png' if snapshot else 'preview.png')
                if not result.get('saved') or not world.is_file():
                    raise RuntimeError('Blender returned without saving world.blend.')
                if preview and (not result.get('preview') or not image.is_file()):
                    raise RuntimeError('Blender returned without rendering the world preview.')
                return str(world), str(image) if preview else None
            time.sleep(.1)
        raise TimeoutError('Blender did not confirm the request in time. Check Blender and retry.')

    def region_targets(self, session):
        try:
            status = json.loads((self.directory / session.session_id / 'status.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}
        return status.get('zone_targets', {})

    def status(self, session):
        if not self.connected():
            return 'Blender disconnected. Start its MCP add-on, then restart live capture to reconnect.'
        folder = self.directory / session.session_id
        try:
            status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return 'Blender connected. Preparing the painting world…'
        if status.get('error'):
            return f"Blender could not update the world. {status['error']}"
        return 'Blender connected. Session world saved.' if status.get('saved') else 'Blender connected. Session world ready.'
