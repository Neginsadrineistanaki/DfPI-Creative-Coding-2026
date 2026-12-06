"""Presentation for the Studio v2 installation."""

from functools import lru_cache
from html import escape
from pathlib import Path

import gradio as gr
from PIL import Image

from .archive import display_title, work_key
from .paintings import ROOT, figure_archive
from .session import STAGE_TITLES, Stage

CSS = Path(__file__).with_name('installation.css').read_text(encoding='utf-8')
DISCOVERY_ART = ROOT / 'outputs/verified_figure_paintings/met_10062.jpg'
READ_CAMERA_PREVIEW = """
(session, _) => {
    const app = document.querySelector('gradio-app');
    const previewing = ['studio-v2-body-image', 'studio-walking-snapshot'].some(id => {
        const panel = document.getElementById(id) || app?.shadowRoot?.getElementById(id);
        const video = panel?.querySelector('video');
        return panel?.getClientRects().length && video?.readyState >= 2
            && video.srcObject?.getVideoTracks?.().some(track => track.readyState === 'live');
    });
    return [session, previewing ? 'preview' : 'idle'];
}
"""


ARCHIVE_JS = """
const archive = element.querySelector('.studio-archive');
if (archive && !archive.dataset.ready) {
    archive.dataset.ready = 'true';
    const tiles = [...archive.querySelectorAll('.studio-archive-tile')];
    const pages = [...archive.querySelectorAll('.studio-archive-page')];
    const frames = [...archive.querySelectorAll('.studio-archive-slide')];
    const previous = archive.querySelector('[data-archive-prev]');
    const next = archive.querySelector('[data-archive-next]');
    let pinned = tiles[0];
    let frame = 0;
    let page = 0;
    let requested;
    async function preview(tile) {
        requested = tile;
        if (frames[frame].dataset.work === tile.dataset.work) return;
        const image = new Image();
        image.src = tile.querySelector('img').src;
        image.alt = tile.dataset.title;
        try {
            await image.decode();
        } catch {
            return;
        }
        if (requested !== tile) return;
        const incoming = frames[1 - frame];
        incoming.querySelector('.studio-archive-art').replaceChildren(image);
        incoming.querySelector('figcaption').replaceChildren(
            ...[...tile.querySelector('.studio-tile-caption').children].map(node => node.cloneNode(true))
        );
        incoming.dataset.work = tile.dataset.work;
        incoming.style.setProperty('--painting-accent', tile.dataset.accent);
        frames[frame].setAttribute('aria-hidden', 'true');
        incoming.setAttribute('aria-hidden', 'false');
        frame = 1 - frame;
    }
    for (const tile of tiles) {
        tile.addEventListener('pointerenter', event => {
            if (event.pointerType !== 'touch') preview(tile);
        });
        tile.addEventListener('pointerleave', () => preview(pinned));
        tile.addEventListener('focus', () => preview(tile));
        tile.addEventListener('blur', () => preview(pinned));
        tile.addEventListener('click', () => {
            pinned.setAttribute('aria-pressed', 'false');
            pinned = tile;
            pinned.setAttribute('aria-pressed', 'true');
            archive.dataset.pinned = pinned.dataset.work;
            archive.style.setProperty('--studio-accent', pinned.dataset.accent);
            preview(pinned);
        });
    }
    function browse(offset) {
        pages[page].hidden = true;
        page += offset;
        pages[page].hidden = false;
        previous.disabled = page === 0;
        next.disabled = page === pages.length - 1;
        preview(pinned);
    }
    previous?.addEventListener('click', () => browse(-1));
    next?.addEventListener('click', () => browse(1));
}
"""


ARCHIVE_WALL_JS = """
const archive = element.querySelector('.studio-archive-wall');
if (archive && !archive.dataset.ready) {
    archive.dataset.ready = 'true';
    const pages = [...archive.querySelectorAll('.studio-archive-page')];
    const previous = archive.querySelector('[data-archive-prev]');
    const next = archive.querySelector('[data-archive-next]');
    const entry = () => archive.closest('.studio-exhibit')?.querySelector('.studio-entry');
    let pinned = archive.querySelector('[aria-pressed="true"]');
    let hovered = null;
    let focused = null;
    let page = 0;

    function preview() {
        const tile = hovered || focused || pinned;
        const caption = entry()?.querySelector('.studio-wall-caption');
        if (!caption || caption.dataset.work === tile.dataset.work) return;
        caption.replaceChildren(tile.querySelector('template').content.cloneNode(true));
        caption.dataset.work = tile.dataset.work;
        caption.style.setProperty('--preview-accent', tile.dataset.accent);
    }

    for (const tile of archive.querySelectorAll('.studio-archive-tile')) {
        tile.addEventListener('pointerenter', event => {
            if (event.pointerType === 'touch') return;
            hovered = tile;
            preview();
        });
        tile.addEventListener('pointerleave', () => {
            if (hovered === tile) hovered = null;
            preview();
        });
        tile.addEventListener('focus', () => {
            focused = tile;
            hovered = null;
            preview();
        });
        tile.addEventListener('blur', () => {
            if (focused === tile) focused = null;
            preview();
        });
        tile.addEventListener('click', () => {
            pinned.setAttribute('aria-pressed', 'false');
            pinned = tile;
            pinned.setAttribute('aria-pressed', 'true');
            archive.dataset.pinned = pinned.dataset.work;
            archive.style.setProperty('--studio-accent', pinned.dataset.accent);
            entry()?.style.setProperty('--painting-accent', pinned.dataset.accent);
            hovered = focused = null;
            preview();
        });
    }

    function browse(offset) {
        const target = page + offset;
        if (target < 0 || target >= pages.length) return;
        pages[page].hidden = true;
        page = target;
        pages[page].hidden = false;
        previous.disabled = page === 0;
        next.disabled = page === pages.length - 1;
        hovered = focused = null;
        preview();
    }

    previous.addEventListener('click', () => browse(-1));
    next.addEventListener('click', () => browse(1));
}
"""


ARCHIVE_ENTRY_JS = """
(session, fallback) => {
    const host = document.getElementById('studio-discovery-art')
        || document.querySelector('gradio-app')?.shadowRoot?.getElementById('studio-discovery-art');
    return [session, host?.querySelector('.studio-archive')?.dataset.pinned || fallback];
}
"""


def archive_source_js(mode):
    return """
() => {
    const input = document.getElementById('studio-v2-body-image')
        || document.querySelector('gradio-app')?.shadowRoot?.getElementById('studio-v2-body-image');
    if (!input) return [];
    const camera = MODE === 'camera';
    const source = input.querySelector(camera
        ? 'button[aria-label="Capture from camera"]' : 'button[aria-label="Upload file"]');
    if (!source?.classList.contains('selected')) source?.click();
    input.dataset.mode = MODE;
    if (!camera) input.querySelector('input[type="file"]')?.click();
    return [];
}
""".replace('MODE', repr(mode))


def artwork_caption(painting):
    title = escape(display_title(painting))
    details = ' · '.join(escape(value) for value in (painting.get('artist'), painting.get('date')) if value)
    collection = painting.get('collection')
    return (
        f'<cite>{title}</cite>'
        + (f'<span>{details}</span>' if details else '')
        + (f'<small>{escape(collection)}</small>' if collection else '')
    )


@lru_cache(maxsize=2)
def archive_gallery(*, wall=False):
    _, paintings = figure_archive()
    header = (
        '<header class="studio-archive-intro"><div><h2>Find My Painted Body</h2>'
        '<p>A figure archive read through your body.</p></div>'
        '</header>'
    )
    if not paintings:
        return f'<section class="studio-archive">{header}<p>No paintings available.</p></section>'
    tiles = []
    first = paintings[0]
    for index, painting in enumerate(paintings):
        path = ROOT / painting['path']
        src = f'studio-archive/art/{work_key(painting)}'
        title = escape(display_title(painting), quote=True)
        name = work_key(painting)
        accent = image_accent(path)
        wall_attributes = (
            f' aria-label="{title}" style="--drift-delay:-{index % 12}s;--tile-accent:{accent}"'
            if wall else ''
        )
        caption = artwork_caption(painting)
        tile_metadata = f'<template>{caption}</template>' if wall else f'<span class="studio-tile-caption">{caption}</span>'
        tiles.append(
            f'<button type="button" class="studio-archive-tile" data-work="{name}"'
            f' data-accent="{accent}" data-title="{title}"{wall_attributes} aria-pressed="{str(index == 0).lower()}">'
            f'<img src="{src}" alt="" loading="lazy">'
            f'{tile_metadata}</button>'
        )
    page_size = 20 if wall else 8
    groups = [tiles[index:index + page_size] for index in range(0, len(tiles), page_size)]
    if wall and len(groups) > 1 and len(groups[-1]) < 16:
        remaining = groups[-2] + groups[-1]
        middle = len(remaining) // 2
        groups[-2:] = [remaining[:middle], remaining[middle:]]
    pages = [
        f'<div class="studio-archive-page"{"" if index == 0 else " hidden"}>{"".join(group)}</div>'
        for index, group in enumerate(groups)
    ]
    name = work_key(first)
    preview_url = f'studio-archive/art/{name}'
    if wall:
        return (
            f'<section class="studio-archive studio-archive-wall" aria-label="Figure archive" data-pinned="{name}"'
            f' style="--studio-accent:{image_accent(ROOT / first["path"])}">'
            f'{"".join(pages)}'
            '<nav class="studio-wall-pages" aria-label="Catalogue pages">'
            '<button type="button" data-archive-prev disabled aria-label="Previous catalogue page">←</button>'
            f'<button type="button" data-archive-next{" disabled" if len(pages) == 1 else ""}'
            ' aria-label="Next catalogue page">→</button></nav></section>'
        )
    return (
        f'<section class="studio-archive" aria-label="Figure archive" data-pinned="{name}">{header}'
        '<div class="studio-archive-field"><div class="studio-archive-preview">'
        f'<figure class="studio-archive-slide" aria-hidden="false" data-work="{name}"'
        f' style="--painting-accent:{image_accent(ROOT / first["path"])}">'
        f'<div class="studio-archive-art"><img src="{preview_url}" alt="{escape(display_title(first), quote=True)}"></div>'
        f'<figcaption>{artwork_caption(first)}</figcaption></figure>'
        '<figure class="studio-archive-slide" aria-hidden="true">'
        '<div class="studio-archive-art"></div><figcaption></figcaption></figure>'
        f'</div>{"".join(pages)}</div>'
        '<nav class="studio-archive-pages" aria-label="Catalogue pages">'
        '<button type="button" data-archive-prev disabled aria-label="Previous catalogue page">←</button>'
        f'<button type="button" data-archive-next{" disabled" if len(pages) == 1 else ""}'
        ' aria-label="Next catalogue page">→</button></nav></section>'
    )


def archive_wall_metadata():
    _, paintings = figure_archive()
    if not paintings:
        return ''
    first = paintings[0]
    key = work_key(first)
    return (
        '<section class="studio-wall-details" aria-label="Painting details"'
        f' style="--wall-default-accent:{image_accent(ROOT / first["path"])}">'
        '<p class="studio-wall-kicker">Figure Archive</p>'
        '<h2>Find my painted body</h2><p>A figure archive read through your body.</p>'
        f'<div class="studio-wall-caption" data-work="{key}" aria-live="polite">{artwork_caption(first)}</div>'
        '<p class="studio-wall-similarity">Pose similarity appears after matching.</p></section>'
    )

def masthead(stage=Stage.FIND_BODY, *, archive=True, matched=None, similarity=None):
    marker = ' data-archive' if archive else ''
    if matched and matched.get('filename') and similarity is not None:
        marker += f' data-matched-work="{work_key(matched)}" data-similarity="{similarity:.1%}"'
    return (f'<header class="studio-masthead"{marker}><h1>Where Does My Body Belong?</h1>'
            '<button type="button" data-open-archive aria-haspopup="dialog" aria-controls="studio-living-archive">'
            'OPEN THE LIVING ARCHIVE</button>'
            f'<span aria-label="Stage {stage.value} of {len(STAGE_TITLES)}">'
            f'{stage.value:02d} / {len(STAGE_TITLES):02d}</span></header>')


def build_theme():
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.gray,
        secondary_hue=gr.themes.colors.gray,
        neutral_hue=gr.themes.colors.gray,
        font=['system-ui', 'sans-serif'],
    )
    accent = '#82543f'
    colors = {
        'body_background_fill': '#ffffff',
        'body_text_color': '#222222',
        'body_text_color_subdued': '#626262',
        'background_fill_primary': '#ffffff',
        'background_fill_secondary': '#ffffff',
        'panel_background_fill': '#ffffff',
        'panel_border_color': '#dedbd6',
        'block_background_fill': '#ffffff',
        'block_border_color': '#dedbd6',
        'block_label_background_fill': '#ffffff',
        'block_label_text_color': '#222222',
        'block_title_text_color': '#222222',
        'block_info_text_color': '#626262',
        'input_background_fill': '#ffffff',
        'input_background_fill_focus': '#ffffff',
        'input_background_fill_hover': '#f7f6f4',
        'input_border_color_focus': accent,
        'input_placeholder_color': '#626262',
        'button_primary_background_fill': '#ffffff',
        'button_primary_background_fill_hover': '#f7f6f4',
        'button_primary_border_color': accent,
        'button_primary_text_color': '#222222',
        'button_primary_text_color_hover': '#222222',
        'button_secondary_background_fill': '#ffffff',
        'button_secondary_background_fill_hover': '#f7f6f4',
        'button_secondary_border_color': '#dedbd6',
        'button_secondary_border_color_hover': accent,
        'button_secondary_text_color': '#222222',
        'button_secondary_text_color_hover': '#222222',
        'color_accent_soft': '#f7f6f4',
        'loader_color': accent,
        'error_background_fill': '#fff9f6',
        'error_border_color': '#bc8773',
        'error_text_color': '#6d3426',
    }
    return theme.set(color_accent=accent, **colors,
                     **{f'{name}_dark': value for name, value in colors.items()})


def progress(session=None, accent='#82543f'):
    current = session.current_stage.value if session else Stage.FIND_BODY.value
    total = len(STAGE_TITLES)
    return (f'<style>#studio-v2 {{ --studio-accent: {accent}; }}</style>'
            f'<div class="studio-progress-track"><progress aria-label="Stage {current} of {total}" '
            f'value="{current}" max="{total}"></progress></div>')


@lru_cache(maxsize=256)
def image_accent(path):
    try:
        with Image.open(path) as source:
            sample = source.convert('RGB')
            sample.thumbnail((64, 64))
            sample = sample.quantize(colors=7)
            palette = sample.getpalette()
            colours = [(count, tuple(palette[index * 3:index * 3 + 3]))
                       for count, index in sample.getcolors()]
    except (OSError, ValueError):
        return '#82543f'
    _, colour = max(colours, key=lambda entry: (max(entry[1]) - min(entry[1])) * entry[0] ** .35)
    return accent_from_rgb(colour)


def accent_from_rgb(colour):
    # Restrain bright pigments so accents remain legible on white.
    muted = [.78 * channel + .22 * 56 for channel in colour]
    luminance = sum(channel * weight for channel, weight in zip(muted, (.21, .72, .07)))
    factor = min(1, 106 / max(1, luminance))
    return '#' + ''.join(f'{round(channel * factor):02x}' for channel in muted)


def selected_accent(session):
    if session.world_layout and session.world_layout.get('palette'):
        palette = session.world_layout['palette']
        colour = max(palette, key=lambda rgb: max(rgb) - min(rgb))
        return accent_from_rgb(tuple(round(255 * min(1, max(0, channel))) for channel in colour))
    painting = session.chosen_world or session.selected_figure_painting
    return image_accent(ROOT / painting['path'] if painting and painting.get('path') else DISCOVERY_ART)


def technical_readout(identifier=None, blender='Waiting', camera='Idle', microphone='Idle'):
    def status(label, value):
        tone = {'Connected': 'on', 'Tracking': 'on', 'Listening': 'on', 'Preview': 'on', 'Error': 'error',
                'Unavailable': 'error', 'Offline': 'error', 'Starting': 'busy', 'Saving': 'busy',
                'Complete': 'on'}.get(value, 'idle')
        return (f'<div class="studio-chip" data-tone="{tone}"><dt>{label}</dt>'
                f'<dd>{escape(value)}</dd></div>')

    session = (f'<abbr title="{escape(identifier, quote=True)}">{escape(identifier[:8])}</abbr>'
               if identifier else '—')
    return ('<dl class="studio-connection">'
            f'<div><dt>Session</dt><dd>{session}</dd></div>'
            f'{status("Blender", blender)}{status("Camera", camera)}{status("Microphone", microphone)}'
            '</dl>')
