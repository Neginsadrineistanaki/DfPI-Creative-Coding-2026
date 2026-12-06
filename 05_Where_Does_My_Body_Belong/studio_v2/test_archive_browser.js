// The application script runs against this fixture without starting Gradio.
function exerciseArchive(index, source) {
    function control(dataset = {}) {
        return {
            dataset, children: [], attributes: {}, value: '',
            addEventListener(name, fn) { this[name] = fn; },
            setAttribute(name, value) { this.attributes[name] = value; },
            append(...children) { this.children.push(...children); },
            replaceChildren(...children) { this.children = children; },
        };
    }
    function check(condition, message) {
        if (!condition) throw new Error(message);
    }

    const controls = Object.fromEntries([
        '.studio-archive-collage', '[data-details]', '[data-enter]', '[data-prev]', '[data-next]',
        '[data-search]', '[data-empty]', '[data-close]',
    ].map(selector => [selector, control()]));
    const collage = controls['.studio-archive-collage'];
    const details = controls['[data-details]'];
    const title = () => details.children[0]?.textContent;
    controls['[data-works]'] = {content: {textContent: JSON.stringify(index)}};
    const artist = control({filter: 'artist'});
    const all = control({folder: 'all'});
    const solo = control({folder: 'solo'});
    const groups = control({folder: 'groups'});
    const dialog = Object.assign(control(), {
        querySelector: selector => controls[selector],
        querySelectorAll: selector => selector === '[data-filter]' ? [artist] : [all, solo, groups],
        showModal() { this.open = true; },
        close() { this.open = false; this.closeListener(); },
        addEventListener(name, fn) { this[name + 'Listener'] = fn; },
    });

    const keys = Object.keys(index);
    const wall = control({pinned: keys[0]});
    const wallTiles = keys.map(key => ({dataset: {work: key}, click() { wall.dataset.pinned = key; }}));
    let submissions = 0;
    let restores = 0;
    const action = {click() { submissions++; }};
    const opener = {focus() { restores++; }};
    const masthead = {dataset: {}, hasAttribute: () => true};
    const studio = Object.assign(control(), {
        querySelector: selector => ({
            '.studio-masthead': masthead,
            '[data-open-archive]': opener,
            '#studio-discovery-art .studio-archive': wall,
            '#studio-enter-archive button, button#studio-enter-archive': action,
        })[selector],
        querySelectorAll: () => wallTiles,
    });
    const element = {querySelector: () => dialog, closest: () => studio};
    const document = {createElement: () => control()};
    new Function('element', 'document', source)(element, document);

    const open = () => studio.click({target: {closest: () => opener}});
    const page = () => collage.children.map(tile => tile.dataset.work);
    open();
    check(dialog.open && title() === index[keys[0]].title, 'Opens in place with initial details');
    const seen = [];
    const next = controls['[data-next]'];
    for (;;) {
        seen.push(...page());
        if (next.disabled) break;
        next.click();
    }
    check(seen.join() === keys.join(), 'Every work is reachable through pagination');

    solo.click();
    check(solo.attributes['aria-pressed'] === 'true' && all.attributes['aria-pressed'] === 'false',
          'Folder highlights its selected state');
    check(page().length && page().every(key => index[key].figures === 1), 'Solo folder filters by references');
    groups.click();
    check(page().length && page().every(key => index[key].figures > 1), 'Groups folder filters by references');
    all.click();
    artist.value = index[keys[0]].artist;
    artist.change();
    check(page().length && page().every(key => index[key].artist === artist.value), 'Artist filter');
    artist.value = '';
    artist.change();
    controls['[data-search]'].value = 'impossible-search-term';
    controls['[data-search]'].input();
    check(!page().length && !controls['[data-empty]'].hidden, 'Empty search state');
    controls['[data-search]'].value = '';
    controls['[data-search]'].input();

    const [first, second] = collage.children;
    masthead.dataset = {matchedWork: second.dataset.work, similarity: '87.4%'};
    second.pointerenter({pointerType: 'mouse'});
    check(title() === index[second.dataset.work].title, 'Hover updates details immediately');
    check(details.children[1].children.some(node => node.textContent === '87.4%'), 'Matched similarity is shown');
    second.pointerleave();
    check(title() === index[first.dataset.work].title, 'Leaving a tile restores pinned details');
    second.focus();
    check(title() === index[second.dataset.work].title, 'Keyboard focus previews details');
    second.click();
    second.blur();
    check(wall.dataset.pinned === second.dataset.work && second.attributes['aria-pressed'] === 'true',
          'Click pins the work and updates the existing selector');
    check(title() === index[second.dataset.work].title, 'Pinned details persist after blur');

    controls['[data-close]'].click();
    check(!dialog.open && restores === 1, 'Close dismisses the archive and restores focus');
    open();
    let cancelled = false;
    dialog.cancelListener({preventDefault() { cancelled = true; }});
    check(cancelled && !dialog.open && restores === 2, 'Escape dismisses the archive and restores focus');
    open();
    controls['[data-enter]'].click();
    check(!dialog.open && submissions === 1, 'Enter This World invokes the existing action once');
}
