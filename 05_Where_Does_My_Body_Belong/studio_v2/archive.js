const dialog = element.querySelector('#studio-living-archive');
const studio = element.closest('#studio-v2');
if (dialog && studio && !dialog.dataset.ready) {
    dialog.dataset.ready = 'true';
    const works = Object.entries(JSON.parse(dialog.querySelector('[data-works]').content.textContent));
    const collage = dialog.querySelector('.studio-archive-collage');
    const details = dialog.querySelector('[data-details]');
    const entry = dialog.querySelector('[data-enter]');
    const previous = dialog.querySelector('[data-prev]');
    const next = dialog.querySelector('[data-next]');
    const filters = [...dialog.querySelectorAll('[data-filter]')];
    const search = dialog.querySelector('[data-search]');
    const pageSize = 12;
    let folder = 'all';
    let page = 0;
    let pinned, hovered, focused;

    function preview() {
        const key = hovered || focused || pinned;
        const work = works.find(([id]) => id === key)?.[1];
        const masthead = studio.querySelector('.studio-masthead');
        entry.hidden = !masthead?.hasAttribute('data-archive') || !pinned;
        details.replaceChildren();
        if (!work) return;
        const title = document.createElement('h3');
        title.textContent = work.title;
        const list = document.createElement('dl');
        const score = masthead?.dataset.matchedWork === key ? masthead.dataset.similarity : '';
        for (const [label, value] of [
            ['Artist', work.artist],
            ['Date', work.date],
            ['Collection / source', work.collection],
            ['Pose reference', work.figures ? 'Available' : 'Unavailable'],
            ['Pose similarity', score || 'Available after matching'],
        ]) {
            const term = document.createElement('dt');
            const definition = document.createElement('dd');
            term.textContent = label;
            definition.textContent = value || 'Unavailable';
            list.append(term, definition);
        }
        details.append(title, list);
    }

    function pin(key) {
        pinned = key;
        hovered = focused = undefined;
        for (const tile of collage.children) {
            tile.setAttribute('aria-pressed', String(tile.dataset.work === key));
        }
        const wallTile = [...studio.querySelectorAll('#studio-discovery-art .studio-archive-tile')]
            .find(tile => tile.dataset.work === key);
        wallTile?.click();
        preview();
    }

    function inFolder(work) {
        switch (folder) {
            case 'all': return true;
            case 'figures': return work.figures > 0;
            case 'solo': return work.figures === 1;
            case 'groups': return work.figures > 1;
            case 'upper': return work.pose.includes('Upper Body');
            case 'full': return work.pose.includes('Full Body');
            default: return Boolean(work[folder]);
        }
    }

    function render() {
        hovered = focused = undefined;
        const terms = search.value.trim().toLocaleLowerCase().split(/\s+/);
        const results = works.filter(([, work]) => {
            const text = [work.title, work.artist, work.date, work.collection].join(' ').toLocaleLowerCase();
            return inFolder(work) && terms.every(term => text.includes(term)) && filters.every(filter => {
                const value = work[filter.dataset.filter];
                return !filter.value || (Array.isArray(value) ? value.includes(filter.value) : value === filter.value);
            });
        });
        collage.replaceChildren();
        for (const [key, work] of results.slice(page * pageSize, (page + 1) * pageSize)) {
            const tile = document.createElement('button');
            tile.type = 'button';
            tile.className = 'studio-living-tile';
            tile.dataset.work = key;
            tile.setAttribute('aria-label', work.title);
            tile.setAttribute('aria-pressed', String(key === pinned));
            const image = document.createElement('img');
            image.src = 'studio-archive/art/' + key;
            image.alt = '';
            image.loading = 'lazy';
            tile.append(image);
            tile.addEventListener('pointerenter', event => {
                if (event.pointerType !== 'touch') {
                    hovered = key;
                    preview();
                }
            });
            tile.addEventListener('pointerleave', () => {
                if (hovered === key) hovered = undefined;
                preview();
            });
            tile.addEventListener('focus', () => {
                focused = key;
                hovered = undefined;
                preview();
            });
            tile.addEventListener('blur', () => {
                if (focused === key) focused = undefined;
                preview();
            });
            tile.addEventListener('click', () => pin(key));
            collage.append(tile);
        }
        previous.disabled = page === 0;
        next.disabled = (page + 1) * pageSize >= results.length;
        dialog.querySelector('[data-empty]').hidden = results.length > 0;
        preview();
    }

    function resetPage() {
        page = 0;
        render();
    }

    for (const button of dialog.querySelectorAll('[data-folder]')) {
        button.addEventListener('click', () => {
            folder = button.dataset.folder;
            for (const item of dialog.querySelectorAll('[data-folder]')) {
                item.setAttribute('aria-pressed', String(item === button));
            }
            for (const filter of filters) {
                filter.value = '';
                if (filter.dataset.filter === 'period') filter.parentElement.hidden = folder !== 'period';
            }
            resetPage();
            if (['artist', 'period', 'collection'].includes(folder)) {
                dialog.querySelector('[data-filter="' + folder + '"]')?.focus();
            }
        });
    }
    for (const filter of filters) filter.addEventListener('change', resetPage);
    search.addEventListener('input', resetPage);
    previous.addEventListener('click', () => { page--; render(); });
    next.addEventListener('click', () => { page++; render(); });
    dialog.querySelector('[data-close]').addEventListener('click', () => dialog.close());
    dialog.addEventListener('close', () => studio.querySelector('[data-open-archive]')?.focus());
    dialog.addEventListener('cancel', event => {
        event.preventDefault();
        dialog.close();
    });
    studio.addEventListener('click', event => {
        if (!event.target.closest('[data-open-archive]') || dialog.open) return;
        pinned = studio.querySelector('#studio-discovery-art .studio-archive')?.dataset.pinned
            || pinned || works[0]?.[0];
        dialog.showModal();
        render();
    });
    entry.addEventListener('click', () => {
        const action = studio.querySelector('#studio-enter-archive button, button#studio-enter-archive');
        if (!action || action.disabled) return;
        dialog.close();
        action.click();
    });
}
