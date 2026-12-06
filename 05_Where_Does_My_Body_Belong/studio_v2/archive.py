"""Read-only presentation of the existing figure catalogue."""

import json
import re
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from html import escape
from pathlib import Path

from starlette.responses import FileResponse, Response
from starlette.routing import Route

from .paintings import FIGURES, ROOT, _pose_rows, figure_archive


def work_key(painting):
    return sha256(painting['filename'].encode()).hexdigest()[:20]


def display_title(painting):
    title = painting.get('title')
    filename = Path(painting.get('filename', ''))
    return title if title and title not in (filename.name, filename.stem) else 'Title unavailable'


def period(date):
    """Group dates that can be assigned to a single century."""
    centuries = {int(value) for value in re.findall(r'\b(\d+)(?:st|nd|rd|th)\b', date)}
    centuries.update((int(year) - 1) // 100 + 1 for year in re.findall(r'\b\d{4}(?=s?\b)', date))
    # An abbreviated end year can cross into the following century.
    for start, end in re.findall(r'\b(\d{4})\s*[–-]\s*(\d{2})\b', date):
        base = int(start)
        finish = base // 100 * 100 + int(end)
        centuries.add((finish + (100 if finish < base else 0) - 1) // 100 + 1)
    if len(centuries) != 1:
        return ''
    value = centuries.pop()
    suffix = 'th' if 11 <= value % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(value % 10, 'th')
    return f'{value}{suffix} century'


@lru_cache(maxsize=1)
def archive_works():
    references = defaultdict(dict)
    for row in _pose_rows():
        if row['dataset'] == FIGURES:
            references[row['filename']][row['person_index']] = json.loads(row['keypoint_confidences_json'])

    works = {}
    for painting in figure_archive()[1]:
        poses = references.get(painting['filename'], {})
        pose_types = set()
        for confidence in poses.values():
            visible = {index for index, value in enumerate(confidence) if value >= .25}
            if {5, 6, 11, 12, 13, 14, 15, 16} <= visible:
                pose_types.add('Full Body')
            elif {5, 6, 7, 8, 9, 10} <= visible:
                pose_types.add('Upper Body')
        works[work_key(painting)] = {
            'painting': painting,
            'title': display_title(painting),
            'artist': painting.get('artist') or '',
            'date': painting.get('date') or '',
            'period': period(painting.get('date') or ''),
            'collection': painting.get('collection') or '',
            'figures': len(poses),
            'pose': sorted(pose_types),
        }
    return works


async def archive_image(request):
    work = archive_works().get(request.path_params['key'])
    if work is None:
        return Response(status_code=404)
    return FileResponse(ROOT / work['painting']['path'], headers={'Cache-Control': 'public, max-age=86400'})


def archive_filename(value):
    """Translate the browser selection at the input boundary."""
    work = archive_works().get(value)
    return work['painting']['filename'] if work else value


ARCHIVE_ROUTES = [Route('/studio-archive/art/{key}', archive_image)]

ARCHIVE_BROWSER_JS = Path(__file__).with_name('archive.js').read_text(encoding='utf-8')


def archive_drawer():
    works = archive_works()

    def options(values):
        return ''.join(f'<option>{escape(value)}</option>' for value in sorted(values, key=str.casefold))

    folders = [
        ('all', 'All Works', bool(works)),
        ('figures', 'Figure Archive', any(work['figures'] for work in works.values())),
        ('solo', 'Solo Figures', any(work['figures'] == 1 for work in works.values())),
        ('groups', 'Groups', any(work['figures'] > 1 for work in works.values())),
        ('upper', 'Upper Body', any('Upper Body' in work['pose'] for work in works.values())),
        ('full', 'Full Body', any('Full Body' in work['pose'] for work in works.values())),
        *((field, label, any(work[field] for work in works.values()))
          for field, label in [('artist', 'By Artist'), ('period', 'By Period'), ('collection', 'By Collection')]),
    ]
    buttons = ''.join(
        f'<button type="button" data-folder="{key}" aria-pressed="{str(key == "all").lower()}">{label}</button>'
        for key, label, available in folders if available
    )
    filters = []
    for field, label in [('artist', 'Artist'), ('date', 'Date'), ('collection', 'Collection'), ('pose', 'Pose type'),
                         ('period', 'Period')]:
        values = ({pose for work in works.values() for pose in work['pose']} if field == 'pose'
                  else {work[field] for work in works.values() if work[field]})
        if values:
            hidden = ' hidden' if field == 'period' else ''
            filters.append(f'<label{hidden}>{label}<select data-filter="{field}">'
                           f'<option value="">Any</option>{options(values)}</select></label>')
    # Exclude the server-side painting records from the browser index.
    index = {key: {field: value for field, value in work.items() if field != 'painting'}
             for key, work in works.items()}
    return (
        '<dialog id="studio-living-archive" aria-labelledby="studio-archive-title">'
        '<header class="studio-archive-heading"><h2 id="studio-archive-title">The Living Archive</h2>'
        '<button type="button" data-close autofocus>Close</button></header>'
        '<div class="studio-archive-layout"><aside>'
        f'<nav aria-label="Archive folders">{buttons}</nav>'
        '<div class="studio-archive-filters"><label>Search the archive'
        '<input type="search" data-search></label>' + ''.join(filters) + '</div></aside>'
        '<section aria-label="Paintings"><div class="studio-archive-collage"></div>'
        '<p data-empty hidden>No paintings match your search.</p>'
        '<nav class="studio-living-pages" aria-label="Catalogue pages">'
        '<button type="button" data-prev>Previous</button><button type="button" data-next>Next</button>'
        '</nav></section><aside class="studio-living-details" aria-label="Painting details">'
        '<div data-details aria-live="polite"></div>'
        '<button type="button" data-enter hidden>Enter This World</button></aside></div>'
        f'<template data-works>{escape(json.dumps(index))}</template></dialog>'
    )
