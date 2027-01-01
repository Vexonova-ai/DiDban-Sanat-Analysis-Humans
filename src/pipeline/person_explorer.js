/* The explorer reads projected metadata and loads full images only on demand. */
globalThis.startPersonExplorer = function startPersonExplorer(api, watchActive = () => {}) {
  const {t, term, field, isolate} = globalThis.dashboardLocale;
  const digits = '۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩';
  const normalizeId = value => value.trim().replace(/[۰-۹٠-٩]/g, digit => String(digits.indexOf(digit) % 10));
  const number = value => Number(value).toLocaleString('fa-IR', {maximumFractionDigits: 2});
  const percent = new Intl.NumberFormat('fa-IR', {style: 'percent', maximumFractionDigits: 1});
  const date = new Intl.DateTimeFormat('fa-IR', {dateStyle: 'medium', timeStyle: 'short'});
  const $ = id => document.getElementById(id);
  const root = '/api/explorer/sessions';
  const pageSize = 25;
  const panel = $('personExplorer');
  const navigation = $('explorerSessions');
  const gallery = $('explorerPeople');
  const detail = $('explorerDetail');
  const search = $('explorerQuery');
  const categories = $('explorerCategory');
  const dialog = $('explorerImageDialog');
  const image = $('explorerFullImage');
  const stage = $('explorerImageStage');
  const viewerShell = $('explorerViewerShell');
  const imageTitles = {source: 'Source crop', parsing: 'Human parsing mask', overlay: 'Segmentation overlay',
    part: 'Extracted regions', mask: 'Category masks', metadata: 'Analysis record'};

  let sessions = new Map(), sessionOffset = 0, personOffset = 0;
  let selected = null, selectedPerson = null, current = null, revision = null;
  let sessionToken = 0, galleryToken = 0, personToken = 0, searchTimer;
  let cardNodes = new Map(), tab = 0;
  let viewer = null, zoom = 1, viewerTrigger, viewerRequest = 0;

  function node(tag, label, cls) {
    const element = document.createElement(tag);
    if (label !== undefined) element.textContent = t(label);
    if (cls) element.className = cls;
    return element;
  }
  function action(label, run, cls) {
    const button = node('button', label, cls);
    button.type = 'button';
    button.onclick = run;
    return button;
  }
  function notice(id, label = '') {
    const element = $(id);
    element.textContent = t(label);
    element.hidden = !label;
  }
  function empty(label) {
    return node('p', label, 'explorer-empty');
  }
  function fileUrl(base, file, thumbnail = false) {
    const params = new URLSearchParams({path: file.path});
    if (thumbnail) params.set('thumbnail', '1');
    return base + '/file?' + params;
  }
  function download(label, href, name) {
    const link = node('a', label, 'button');
    link.href = href;
    link.download = name;
    return link;
  }

  function revealSelectedSession() {
    if (!(navigation.scrollWidth > navigation.clientWidth)) return;
    const activeCard = [...navigation.children].find(card => card.dataset.session === selected);
    if (!activeCard) return;
    const viewport = navigation.getBoundingClientRect();
    const card = activeCard.getBoundingClientRect();
    if (card.left < viewport.left) navigation.scrollBy({left: card.left - viewport.left - 4});
    else if (card.right > viewport.right) navigation.scrollBy({left: card.right - viewport.right + 4});
  }

  function paintSessions() {
    const focused = document.activeElement?.dataset.session;
    const cards = [...sessions.values()].map(entry => {
      const button = action(undefined, () => selectSession(entry.id), 'explorer-session');
      button.dataset.session = entry.id;
      button.setAttribute('aria-pressed', entry.id === selected);
      const heading = node('span', undefined, 'explorer-session-heading');
      const state = entry.status || entry.state;
      const sourceTitle = {camera: 'Local camera', stream: 'Network stream', file: 'Video file'}[entry.source_kind];
      const status = node('span', state, 'badge ' + state);
      heading.append(node('strong', sourceTitle || 'Unknown source'), status);
      const identifier = node('bdi', entry.id.slice(0, 8), 'session-code');
      identifier.dir = 'ltr';
      const line = node('span', undefined, 'explorer-session-meta');
      line.append(identifier);
      if (entry.saved_at) {
        const time = new Date(entry.saved_at * 1000);
        const timestamp = node('time', date.format(time));
        timestamp.dateTime = time.toISOString();
        timestamp.title = t('Saved at');
        line.append(timestamp);
      }
      const metrics = node('span', undefined, 'explorer-session-meta');
      if (typeof entry.analyzed === 'number') metrics.append(node('span', t('{0} analyzed', number(entry.analyzed))));
      if (typeof entry.elapsed === 'number') metrics.append(node('span', t('{0} s of processing', number(entry.elapsed))));
      button.append(heading, line, metrics);
      return button;
    });
    navigation.replaceChildren(...cards);
    cards.find(card => card.dataset.session === focused)?.focus({preventScroll: true});
    revealSelectedSession();
  }

  async function loadSessions(append = false, refresh = false) {
    const token = ++sessionToken;
    const offset = append ? sessionOffset : 0;
    notice('explorerSessionsStatus', 'Loading sessions…');
    try {
      const page = await api(root + '?' + new URLSearchParams({offset, refresh: Number(refresh), cards: 1}));
      if (token !== sessionToken) return;
      const previous = sessions.get(selected);
      if (!append) sessions = new Map();
      for (const entry of page.sessions) sessions.set(entry.id, entry);
      if (!sessions.has(selected) && previous && (selected === current || page.total > page.sessions.length)) {
        sessions.set(selected, previous);
      }
      sessionOffset = offset + page.sessions.length;
      $('explorerSessionsMore').hidden = sessionOffset >= page.total;
      notice('explorerSessionsStatus', sessions.size ? '' : 'No saved or active sessions.');
      if (!sessions.has(selected)) selectSession(sessions.has(current) ? current : sessions.keys().next().value);
      else if (refresh) loadPeople();
      paintSessions();
    } catch {
      if (token === sessionToken) notice('explorerSessionsStatus', 'Could not load sessions.');
    }
  }

  function selectSession(key) {
    if ((key || null) === selected) return;
    clearTimeout(searchTimer);
    selected = key || null;
    selectedPerson = null;
    personOffset = 0; tab = 0;
    ++galleryToken; ++personToken;
    search.value = '';
    categories.replaceChildren(newCategory());
    categories.value = '';
    gallery.replaceChildren();
    cardNodes = new Map();
    detail.replaceChildren(empty('Select a person to view artifacts.'));
    if (dialog.open) dialog.close();
    $('explorerWorkspace').hidden = !selected;
    $('explorerPaging').hidden = true;
    $('explorerPageLabel').textContent = '';
    for (const button of navigation.children) button.setAttribute('aria-pressed', button.dataset.session === selected);
    revealSelectedSession();
    if (!selected) return;
    loadPeople();
    if (sessions.get(selected)?.state === 'running') watchActive(selected);
  }

  function newCategory(label = '') {
    const option = node('option', label ? term(label) : 'All categories');
    option.value = label;
    return option;
  }

  function galleryCard(card) {
    const base = `${root}/${selected}/persons/${card.person_id}`;
    const button = node('div', undefined, 'explorer-person');
    const session = selected;
    button.onclick = () => loadPerson(card.person_id, {focus: true});
    button.dataset.person = String(card.person_id);
    const photo = card.thumbnail ? action(undefined, event => {
      event.stopPropagation();
      openArtifact(session, card.person_id, card.thumbnail.path, photo);
    }, 'explorer-person-image') : node('span', undefined, 'explorer-person-image');
    if (card.thumbnail) photo.setAttribute('aria-label', t('Open {0}', t('Person {0}', isolate(card.person_id))));
    if (card.thumbnail) {
      const thumb = node('img');
      thumb.alt = '';
      thumb.loading = 'lazy';
      thumb.decoding = 'async';
      thumb.onerror = () => photo.replaceChildren(node('small', 'Image unavailable'));
      thumb.src = fileUrl(base, card.thumbnail, true);
      photo.append(thumb);
    } else photo.append(node('small', 'Image unavailable'));
    const caption = action(undefined, event => {
      event.stopPropagation();
      loadPerson(card.person_id, {focus: true});
    }, 'explorer-person-caption');
    caption.append(node('strong', t('Person {0}', isolate(card.person_id))),
      node('small', {analyzed: 'Clothing analysis recorded', confirmed: 'Confirmed', observed: 'Observed'}[card.analysis]));
    if (card.source?.frame_id !== undefined) caption.append(node('small', t('Source frame {0}', number(card.source.frame_id))));
    button.append(photo, caption);
    return button;
  }

  function markPerson() {
    for (const button of gallery.children) {
      const pressed = Number(button.dataset.person) === selectedPerson;
      button.setAttribute('aria-pressed', pressed);
      button.lastChild?.setAttribute('aria-pressed', pressed);
    }
  }

  async function loadPeople(background = false) {
    if (!selected) return;
    const token = ++galleryToken;
    const category = categories.value;
    const query = new URLSearchParams({offset: personOffset, q: normalizeId(search.value), category, cards: 1});
    if (!background) notice('explorerPeopleStatus', 'Loading people…');
    try {
      const page = await api(`${root}/${selected}/persons?${query}`);
      if (token !== galleryToken) return;
      if (personOffset && !page.persons.length && page.total) {
        personOffset = Math.floor((page.total - 1) / pageSize) * pageSize;
        return loadPeople(background);
      }
      const options = ['', ...page.categories];
      if (options.join('\0') !== [...categories.options].map(option => option.value).join('\0')) {
        categories.replaceChildren(...options.map(newCategory));
        categories.value = options.includes(category) ? category : '';
      }
      const focused = document.activeElement?.dataset.person;
      const nextNodes = new Map();
      for (const card of page.cards) {
        const signature = JSON.stringify(card);
        const previous = cardNodes.get(card.person_id);
        nextNodes.set(card.person_id, previous?.signature === signature ? previous : {signature, button: galleryCard(card)});
      }
      const buttons = [...nextNodes.values()].map(entry => entry.button);
      if (buttons.length !== gallery.children.length || buttons.some((button, index) => button !== gallery.children[index])) {
        gallery.replaceChildren(...buttons);
        buttons.find(button => button.dataset.person === focused)?.focus({preventScroll: true});
      }
      cardNodes = nextNodes;
      $('explorerPaging').hidden = page.total <= pageSize;
      $('explorerPrev').disabled = personOffset === 0;
      $('explorerNext').disabled = personOffset + page.persons.length >= page.total;
      $('explorerPageLabel').textContent = page.total ?
        t('{0}–{1} of {2}', number(personOffset + 1), number(personOffset + page.persons.length), number(page.total)) : '';
      notice('explorerPeopleStatus', page.total ? '' : (search.value || category)
        ? 'No people match the filters.' : 'No people are available for this session yet.');
      if (page.persons.includes(selectedPerson)) markPerson();
      else if (page.persons.length) loadPerson(page.persons[0]);
      else {
        ++personToken;
        selectedPerson = null;
        if (dialog.open) dialog.close();
        detail.replaceChildren(empty('Select a person to view artifacts.'));
      }
    } catch {
      if (token === galleryToken) notice('explorerPeopleStatus', 'Could not load people.');
    }
  }

  function caption(file) {
    const name = file.label ? term(file.label) : t(imageTitles[file.kind] || 'Saved file');
    return file.frame_id == null ? name : t('{0} · frame {1}', name, number(file.frame_id));
  }

  function refreshViewer() {
    const {base, files, index} = viewer;
    const file = files[index];
    const title = caption(file);
    $('explorerImageTitle').textContent = title;
    notice('explorerImageStatus', 'Loading image…');
    $('explorerImagePosition').textContent = t('{0} of {1}', number(index + 1), number(files.length));
    $('explorerImagePrev').disabled = index === 0;
    $('explorerImageNext').disabled = index === files.length - 1;
    const link = $('explorerImageDownload');
    link.href = fileUrl(base, file);
    link.download = file.path.split('/').at(-1);
    image.alt = title;
    image.className = ['parsing', 'mask'].includes(file.kind) ? 'viewer-mask ' + file.kind : '';
    const meta = {person_id: viewer.personId, category: file.label ? term(file.label) : null, frame_id: file.frame_id};
    $('explorerImageFacts').replaceChildren(facts(meta));
    const views = $('explorerImageMode');
    views.replaceChildren(...files.flatMap((entry, index) => {
      if (entry.path !== file.path && (file.frame_id == null || entry.frame_id !== file.frame_id)) return [];
      const option = node('option', caption(entry));
      option.value = String(index);
      return [option];
    }));
    views.value = String(index);
    views.onchange = () => { viewer.index = Number(views.value); refreshViewer(); };
    image.onload = () => {
      notice('explorerImageStatus');
      $('explorerImageFacts').replaceChildren(facts({...meta,
        dimensions: image.naturalWidth + ' \u00d7 ' + image.naturalHeight}));
      setZoom(1);
    };
    image.onerror = () => notice('explorerImageStatus', 'This image is unavailable.');
    image.src = link.href;
    setZoom(1);
    stage.scrollTo(0, 0);
  }

  async function openArtifact(session, personId, path, trigger) {
    const token = ++viewerRequest;
    const base = `${root}/${session}/persons/${personId}`;
    try {
      const person = await api(base);
      const files = person.files.filter(file => file.available && file.kind !== 'metadata');
      const file = files.find(entry => entry.path === path);
      if (token !== viewerRequest || !trigger.isConnected) return;
      if (!file) throw Error('Unavailable artifact');
      showImage(base, files, file, trigger);
    } catch {
      if (token === viewerRequest && trigger.isConnected) {
        viewerTrigger = trigger;
        image.removeAttribute('src');
        $('explorerImageTitle').textContent = t('Image unavailable');
        $('explorerImageFacts').replaceChildren();
        $('explorerImageMode').replaceChildren();
        $('explorerImageDownload').removeAttribute('href');
        $('explorerImagePosition').textContent = '';
        $('explorerImagePrev').disabled = $('explorerImageNext').disabled = true;
        notice('explorerImageStatus', 'This image is unavailable.');
        if (!dialog.open) dialog.showModal();
      }
    }
  }

  function showImage(base, files, file, button) {
    ++viewerRequest;
    viewer = {base, files, index: files.indexOf(file), personId: Number(base.split('/').at(-1))};
    viewerTrigger = button;
    if (!dialog.open) dialog.showModal();
    refreshViewer();
  }
  function moveImage(delta) {
    if (viewer && viewer.index + delta >= 0 && viewer.index + delta < viewer.files.length) {
      viewer.index += delta;
      refreshViewer();
    }
  }
  function fitScale() {
    const scale = Math.min(stage.clientWidth / image.naturalWidth, stage.clientHeight / image.naturalHeight);
    return Number.isFinite(scale) && scale > 0 ? scale : 1;
  }
  function setZoom(value) {
    const old = zoom;
    const fit = fitScale();
    zoom = Math.min(Math.max(8, 1 / fit), Math.max(Math.min(0.25, 1 / fit), value));
    const canvas = $('explorerImageCanvas');
    const scale = fit * zoom;
    canvas.style.setProperty('--image-width', image.naturalWidth * scale + 'px');
    canvas.style.setProperty('--image-height', image.naturalHeight * scale + 'px');
    $('explorerZoomValue').textContent = Math.round(scale * 100) + '%';
    if (old !== zoom) {
      const ratio = zoom / old;
      stage.scrollTo((stage.scrollLeft + stage.clientWidth / 2) * ratio - stage.clientWidth / 2,
        (stage.scrollTop + stage.clientHeight / 2) * ratio - stage.clientHeight / 2);
    }
  }
  function syncFullscreen() {
    const expanded = document.fullscreenElement === viewerShell || dialog.classList.contains('viewer-expanded');
    const button = $('explorerFullscreen');
    button.setAttribute('aria-pressed', expanded);
    button.textContent = t(expanded ? 'Exit fullscreen' : 'Fullscreen');
  }
  async function fullscreen() {
    if (dialog.classList.contains('viewer-expanded')) dialog.classList.remove('viewer-expanded');
    else if (document.fullscreenElement === viewerShell) await document.exitFullscreen();
    else {
      try {
        if (!viewerShell.requestFullscreen) throw Error('Fullscreen API unavailable');
        await viewerShell.requestFullscreen();
      } catch {
        dialog.classList.add('viewer-expanded');
      }
    }
    syncFullscreen();
  }

  function imageGallery(base, files, artifacts = files) {
    if (!files.length) return empty('No images retained.');
    const group = node('div', undefined, 'explorer-image-group');
    const grid = node('div', undefined, 'explorer-image-grid');
    const images = artifacts.filter(file => file.available && file.kind !== 'metadata');
    const more = action('More images', append);
    let offset = 0;
    function append() {
      for (const file of files.slice(offset, offset + 12)) {
        const figure = node('figure', undefined, 'explorer-image-tile');
        if (file.available) {
          const button = action(undefined, () => showImage(base, images, file, button), 'explorer-image-button');
          button.setAttribute('aria-label', t('Open {0}', caption(file)));
          const thumb = node('img', undefined, ['parsing', 'mask'].includes(file.kind) ? 'viewer-mask ' + file.kind : undefined);
          thumb.alt = '';
          thumb.loading = 'lazy';
          thumb.decoding = 'async';
          thumb.onerror = () => button.replaceChildren(node('small', 'Image unavailable'));
          thumb.src = fileUrl(base, file, true);
          button.append(thumb);
          figure.append(button);
        } else figure.append(node('div', 'Image unavailable', 'explorer-image-missing'));
        figure.append(node('figcaption', caption(file)));
        grid.append(figure);
      }
      offset += 12;
      more.hidden = offset >= files.length;
    }
    group.append(grid, more);
    append();
    return group;
  }

  function facts(values) {
    const grid = node('dl', undefined, 'explorer-facts');
    for (const [label, value] of Object.entries(values)) {
      if (value == null) continue;
      const display = typeof value === 'boolean' ? t(value ? 'Yes' : 'No') :
        Array.isArray(value) ? isolate(value.join(', ')) : typeof value === 'number' ? number(value) : isolate(value);
      const item = node('div');
      item.append(node('dt', field(label)), node('dd', display));
      grid.append(item);
    }
    return grid;
  }

  function overview(person, base) {
    const order = ['source', 'parsing', 'overlay'];
    const files = order.flatMap(kind => person.files.filter(file => file.kind === kind));
    const group = imageGallery(base, files, [...files, ...person.files.filter(file => !files.includes(file))]);
    if (files.length <= 3) group.classList.add('explorer-overview');
    return group;
  }

  function garmentGroups(person) {
    const groups = new Map();
    const nonGarments = new Set();
    for (const item of person.class_details) {
      if (!item.label) continue;
      if (item.garment === false) nonGarments.add(item.label);
      else if (item.garment || 'color' in item) groups.set(item.label, {...item});
    }
    for (const [attribute, value] of Object.entries(person.attributes)) {
      const match = /^(.*)_(present|coverage|color|confidence)$/.exec(attribute);
      if (!match) continue;
      const [,label,key] = match;
      if (nonGarments.has(label)) continue;
      const item = groups.get(label) || {label};
      item[key] ??= value;
      groups.set(label, item);
    }
    return [...groups.values()];
  }

  function clothing(person) {
    const content = node('div', undefined, 'explorer-content');
    const swatches = {red: '#d84448', orange: '#e77b2b', yellow: '#e8c340', green: '#377b51', blue: '#3269bd',
      purple: '#8159a8', pink: '#d982a7', brown: '#88583f', gray: '#808895', grey: '#808895',
      black: '#141923', white: '#fff', beige: '#ddcbaa', cyan: '#39b8c6'};
    const groups = garmentGroups(person);
    const grid = node('div', undefined, 'explorer-garments');
    for (const entry of groups.sort((a, b) => Number(a.present === false) - Number(b.present === false))) {
      const {label, color, coverage, present, confidence, pixels} = entry;
      const card = node('article', undefined, 'explorer-garment');
      const heading = node('div', undefined, 'explorer-garment-heading');
      heading.append(node('h4', term(label)));
      if (color != null && color !== 'unknown') {
        const chip = node('span', undefined, 'chip');
        if (Object.hasOwn(swatches, color)) {
          const swatch = node('i', undefined, 'swatch');
          swatch.style.backgroundColor = swatches[color];
          chip.append(swatch);
        }
        chip.append(node('span', term(color)));
        heading.append(chip);
      }
      card.append(heading);
      if (present === false) card.append(node('small', 'Below presence threshold'));
      const values = {};
      if (typeof coverage === 'number') values.coverage = percent.format(coverage);
      if (typeof confidence === 'number') values.confidence = percent.format(confidence);
      if (pixels != null) values.pixels = pixels;
      card.append(facts(values)); grid.append(card);
    }
    const remaining = Object.fromEntries(Object.entries(person.attributes)
      .filter(([key]) => !/_(present|coverage|color|confidence)$/.test(key)));
    if (Object.keys(remaining).length) content.append(facts(remaining));
    if (groups.length) content.append(grid);
    if (person.categories.length) {
      content.append(node('h4', 'Recorded categories'));
      const chips = node('div', undefined, 'chips');
      chips.append(...person.categories.map(category => node('span', term(category), 'chip')));
      content.append(chips);
    }
    if (!content.children.length) content.append(empty('No semantic attributes available.'));
    return content;
  }

  function analysis(person) {
    const content = node('div', undefined, 'explorer-content');
    content.append(facts({session_id: person.session_id, ...person.source, ...person.observations}));
    if (Object.keys(person.parsing_labels).length) {
      content.append(node('h4', 'Parsing mask values'));
      const chips = node('div', undefined, 'chips');
      chips.append(...Object.entries(person.parsing_labels)
        .map(([value, label]) => node('span', t('{0}: {1}', isolate(value), term(label)), 'chip')));
      content.append(chips);
    }
    const classes = person.class_details.filter(item => item.label && !item.garment);
    if (classes.length) {
      content.append(node('h4', 'Segmentation classes'));
      const grid = node('div', undefined, 'explorer-garments');
      for (const {label, coverage, pixels, present} of classes) {
        const card = node('article', undefined, 'explorer-garment');
        card.append(node('h4', term(label)), facts({coverage: coverage == null ? null : percent.format(coverage), pixels, present}));
        grid.append(card);
      }
      content.append(grid);
    }
    return content;
  }

  function storedFiles(person, base) {
    if (!person.files.length) return empty('No artifacts were saved for this person.');
    const content = node('div', undefined, 'explorer-content');
    const list = node('ul', undefined, 'explorer-file-list');
    const images = person.files.filter(file => file.available && file.kind !== 'metadata');
    const more = action('More files', append);
    let offset = 0;
    function append() {
      for (const file of person.files.slice(offset, offset + 25)) {
        const row = node('li');
        const description = node('div', undefined, 'explorer-file-info');
        const path = node('bdi', file.path, 'explorer-file-path');
        path.dir = 'ltr';
        description.append(node('strong', caption(file)), path);
        row.append(description);
        const actions = node('div', undefined, 'explorer-actions');
        if (file.available) {
          if (file.kind !== 'metadata') {
            const preview = action('View image', () => showImage(base, images, file, preview));
            actions.append(preview);
          }
          const link = download('Download file', fileUrl(base, file), file.path.split('/').at(-1));
          link.setAttribute('aria-label', t('Download {0}', isolate(file.path.split('/').at(-1))));
          actions.append(link);
        } else actions.append(node('small', 'Unavailable'));
        row.append(actions); list.append(row);
      }
      offset += 25;
      more.hidden = offset >= person.files.length;
    }
    content.append(list, more);
    append();
    return content;
  }

  function renderPerson(person, base, focus) {
    const titlebar = node('div', undefined, 'explorer-detail-header');
    const title = node('h2', t('Person {0}', isolate(person.person_id)));
    title.tabIndex = -1;
    const titleBlock = node('div');
    titleBlock.append(title);
    if (person.source.frame_id != null) titleBlock.append(node('small', t('Source frame {0}', number(person.source.frame_id))));
    titlebar.append(titleBlock);
    if (person.files.some(file => file.available)) titlebar.append(download('Download person ZIP', base + '/zip', `person-${person.person_id}.zip`));
    const tablist = node('div', undefined, 'explorer-tabs');
    tablist.setAttribute('role', 'tablist');
    tablist.setAttribute('aria-label', t('Person details'));
    const body = node('div', undefined, 'explorer-tab-content');
    body.id = 'explorerTabContent';
    body.setAttribute('role', 'tabpanel');
    body.tabIndex = 0;
    const views = [
      ['Overview', () => overview(person, base)],
      ['Body and clothing regions', () => imageGallery(base, person.files.filter(file => file.kind === 'part'), person.files)],
      ['Separated masks', () => imageGallery(base, person.files.filter(file => file.kind === 'mask'), person.files)],
      ['Clothing attributes', () => clothing(person)],
      ['Analysis information', () => analysis(person)],
      ['Stored files', () => storedFiles(person, base)],
    ];
    const tabs = views.map(([label], index) => {
      const button = action(label, () => activate(index));
      button.id = 'explorerTab' + index;
      button.setAttribute('role', 'tab');
      button.setAttribute('aria-controls', body.id);
      return button;
    });
    function activate(index, keyboard = false) {
      tab = index;
      for (const [position, button] of tabs.entries()) {
        button.tabIndex = position === index ? 0 : -1;
        button.setAttribute('aria-selected', position === index);
      }
      body.setAttribute('aria-labelledby', tabs[index].id);
      body.replaceChildren(views[index][1]());
      if (keyboard) tabs[index].focus();
    }
    tablist.onkeydown = event => {
      const next = {Home: 0, End: tabs.length - 1,
        ArrowLeft: (tab + 1) % tabs.length, ArrowRight: (tab + tabs.length - 1) % tabs.length}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      activate(next, true);
    };
    tablist.append(...tabs);
    detail.replaceChildren(titlebar, tablist, body);
    activate(tab);
    if (focus && globalThis.matchMedia?.('(max-width: 880px)').matches) title.focus();
  }

  async function loadPerson(id, {background = false, focus = false} = {}) {
    const token = ++personToken;
    if (!background && selectedPerson !== id) tab = 0;
    selectedPerson = id;
    if (dialog.open && !background) dialog.close();
    markPerson();
    if (!background) {
      const loading = empty('Loading person…');
      loading.setAttribute('role', 'status');
      detail.replaceChildren(loading);
    }
    const base = `${root}/${selected}/persons/${id}`;
    try {
      const person = await api(base);
      if (token === personToken) renderPerson(person, base, focus);
    } catch {
      if (token !== personToken || background) return;
      detail.replaceChildren(empty('Could not load person.'), action('Retry loading person', () => loadPerson(id, {focus})));
    }
  }

  function resetFilters() {
    personOffset = 0;
    gallery.scrollTop = 0;
    loadPeople();
  }

  panel.ontoggle = () => {
    if (panel.open) loadSessions();
    else if (dialog.open) dialog.close();
  };
  $('explorerRefresh').onclick = () => loadSessions(false, true);
  $('explorerSessionsMore').onclick = () => loadSessions(true);
  search.oninput = () => {
    clearTimeout(searchTimer); ++galleryToken;
    searchTimer = setTimeout(resetFilters, 180);
  };
  categories.onchange = () => { clearTimeout(searchTimer); resetFilters(); };
  $('explorerPrev').onclick = () => { personOffset = Math.max(0, personOffset - pageSize); gallery.scrollTop = 0; loadPeople(); };
  $('explorerNext').onclick = () => { personOffset += pageSize; gallery.scrollTop = 0; loadPeople(); };
  $('explorerCloseImage').onclick = () => dialog.close();
  $('explorerImagePrev').onclick = () => moveImage(-1);
  $('explorerImageNext').onclick = () => moveImage(1);
  $('explorerZoomIn').onclick = () => setZoom(zoom * 1.5);
  $('explorerZoomOut').onclick = () => setZoom(zoom / 1.5);
  $('explorerZoomReset').onclick = () => setZoom(1);
  $('explorerActualSize').onclick = () => setZoom(1 / fitScale());
  $('explorerFullscreen').onclick = fullscreen;
  let drag;
  stage.onpointerdown = event => {
    if (event.pointerType === 'touch' || event.button !== 0 ||
      (stage.scrollWidth <= stage.clientWidth && stage.scrollHeight <= stage.clientHeight)) return;
    event.preventDefault();
    stage.setPointerCapture(event.pointerId);
    drag = {x: event.clientX, y: event.clientY, left: stage.scrollLeft, top: stage.scrollTop};
  };
  stage.onpointermove = event => {
    if (drag) stage.scrollTo(drag.left + drag.x - event.clientX, drag.top + drag.y - event.clientY);
  };
  stage.onlostpointercapture = () => { drag = null; };
  if (globalThis.ResizeObserver) new ResizeObserver(() => {
    if (viewer && image.naturalWidth) setZoom(zoom);
  }).observe(stage);
  if (globalThis.ResizeObserver) new ResizeObserver(revealSelectedSession).observe(navigation);
  document.addEventListener('fullscreenchange', syncFullscreen);
  dialog.onkeydown = event => {
    if (event.target === $('explorerImageMode') || zoom > 1 ||
      !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    moveImage(event.key === 'ArrowLeft' ? 1 : -1);
  };
  dialog.onclose = () => {
    ++viewerRequest;
    if (document.fullscreenElement === viewerShell) document.exitFullscreen().catch(() => {});
    dialog.classList.remove('viewer-expanded');
    syncFullscreen();
    image.removeAttribute('src');
    viewer = null;
    if (viewerTrigger?.isConnected) viewerTrigger.focus();
    viewerTrigger = null;
  };

  return {
    openArtifact,
    openSaved(key) {
      sessions.set(key, {id: key, state: 'saved'});
      panel.open = true;
      selectSession(key);
      paintSessions();
    },
    update(state) {
      if (!state?.id) { current = null; revision = null; return; }
      current = state.id;
      const nextRevision = `${current}:${state.gallery_total}:${state.analyzed}:${state.state}`;
      if (!panel.open || nextRevision === revision) return;
      revision = nextRevision;
      sessions.set(current, {...sessions.get(current), id: current, state: state.state, status: state.state,
        source_kind: state.source_kind || 'file', analyzed: state.analyzed, elapsed: state.elapsed});
      paintSessions();
      if (!selected) selectSession(current);
      else if (selected === current) {
        loadPeople(true);
        if (state.state !== 'running' && selectedPerson !== null) loadPerson(selectedPerson, {background: true});
      }
    },
  };
};
