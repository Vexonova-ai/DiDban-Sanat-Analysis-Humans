/* Person Explorer shares the dashboard's job polling and fetch wrapper. */
globalThis.startPersonExplorer = function startPersonExplorer(api, watchActive = () => {}) {
  const {t, term, field, isolate} = globalThis.dashboardLocale;
  const countNumber = value => Number(value).toLocaleString('fa-IR');
  const localizedDigits = '۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩';
  const normalizeId = value => value.trim().replace(/[۰-۹٠-٩]/g, digit =>
    String(localizedDigits.indexOf(digit) % 10));
  const $ = id => document.getElementById(id);
  const node = (tag, text, cls) => {
    const item = document.createElement(tag);
    if (text !== undefined) item.textContent = t(text);
    if (cls) item.className = cls;
    return item;
  };
  const action = (text, run) => {
    const button = node('button', text);
    button.type = 'button'; button.onclick = run;
    return button;
  };
  const root = '/api/explorer/sessions';
  const pageSize = 25;
  const sessionControl = $('explorerSession');
  const categoryControl = $('explorerCategory');
  const search = $('explorerQuery');
  const panel = $('personExplorer');
  const personList = $('explorerPeople');
  const detail = $('explorerDetail');
  const dialog = $('explorerImageDialog');
  let sessions = new Map(), sessionTotal = 0, sessionOffset = 0, personOffset = 0;
  let current = null, selected = null, selectedPerson = null, revision = null, timer;
  let sessionsRequest = 0, listRequest = 0, detailRequest = 0;

  function notice(id, text) { $(id).textContent = t(text); }
  function sessionOptions() {
    sessionControl.replaceChildren(node('option', 'Choose a session'));
    sessionControl.firstChild.value = '';
    for (const entry of sessions.values()) {
      const time = entry.saved_at ? ' · ' + new Date(entry.saved_at * 1000).toLocaleString('fa-IR') : '';
      const prefix = entry.id === current ? t('Current · ') : '';
      const option = node('option', prefix + isolate(entry.id.slice(0, 8)) + time);
      option.value = entry.id;
      sessionControl.append(option);
    }
    sessionControl.value = selected ?? '';
    $('explorerSessionsMore').hidden = sessionOffset >= sessionTotal;
  }

  async function loadSessions(append = false, refresh = false) {
    const token = ++sessionsRequest;
    const offset = append ? sessionOffset : 0;
    notice('explorerSessionsStatus', 'Loading sessions…');
    try {
      const page = await api(root + '?' + new URLSearchParams({offset, refresh: Number(refresh)}));
      if (token !== sessionsRequest) return;
      const previous = sessions.get(selected);
      if (!append) sessions = new Map();
      for (const entry of page.sessions) sessions.set(entry.id, entry);
      if (!sessions.has(selected) && previous && (page.total > page.sessions.length || selected === current)) {
        sessions.set(selected, previous);
      }
      sessionOffset = offset + page.sessions.length;
      sessionTotal = page.total;
      notice('explorerSessionsStatus', sessions.size ? '' : 'No saved or active sessions.');
      if (!sessions.has(selected)) selectSession(sessions.has(current) ? current : sessions.keys().next().value);
      sessionOptions();
    } catch {
      if (token === sessionsRequest) notice('explorerSessionsStatus', t('Could not load sessions.'));
    }
  }

  function selectSession(key) {
    clearTimeout(timer);
    selected = key || null; selectedPerson = null; personOffset = 0;
    ++listRequest; ++detailRequest;
    search.value = ''; categoryControl.replaceChildren(node('option', 'All categories'));
    categoryControl.firstChild.value = '';
    personList.replaceChildren(); setPage(0, 0);
    detail.replaceChildren(node('p', 'Select a person to view artifacts.', 'empty'));
    if (dialog.open) dialog.close();
    if (selected) {
      loadPeople();
      if (sessions.get(selected)?.state === 'running') watchActive(selected);
    } else notice('explorerPeopleStatus', 'Choose a session to list people.');
  }

  function setPage(total, count) {
    $('explorerPaging').hidden = total <= pageSize;
    $('explorerPrev').disabled = personOffset === 0;
    $('explorerNext').disabled = personOffset + count >= total;
    notice('explorerPageLabel', total ? t('{0}–{1} of {2}', countNumber(personOffset + 1), countNumber(personOffset + count), countNumber(total)) : '');
  }

  async function loadPeople(background = false) {
    if (!selected) return;
    const token = ++listRequest;
    const query = new URLSearchParams({offset: personOffset, q: normalizeId(search.value), category: categoryControl.value});
    if (!background) notice('explorerPeopleStatus', 'Loading people…');
    try {
      const page = await api(`${root}/${selected}/persons?${query}`);
      if (token !== listRequest) return;
      const existing = categoryControl.value;
      categoryControl.replaceChildren(node('option', 'All categories'));
      categoryControl.firstChild.value = '';
      for (const label of page.categories) {
        const option = node('option', term(label)); option.value = label; categoryControl.append(option);
      }
      categoryControl.value = page.categories.includes(existing) ? existing : '';
      personList.replaceChildren(...page.persons.map(id => {
        const button = action(t('Person {0}', isolate(id)), () => loadPerson(id));
        button.dataset.person = id;
        button.setAttribute('aria-pressed', id === selectedPerson);
        return button;
      }));
      setPage(page.total, page.persons.length);
      notice('explorerPeopleStatus', page.total ? '' : (search.value || query.get('category')) ?
        'No people match the filters.' : 'No people are available for this session yet.');
    } catch {
      if (token === listRequest) notice('explorerPeopleStatus', t('Could not load people.'));
    }
  }

  function fileUrl(base, file, thumbnail) {
    return base + '/file?' + new URLSearchParams({path: file.path, ...(thumbnail ? {thumbnail: 1} : {})});
  }

  function showImage(base, file, caption) {
    const image = $('explorerFullImage');
    notice('explorerImageTitle', caption);
    notice('explorerImageStatus', 'Loading image…');
    image.alt = caption;
    image.className = file.kind === 'parsing' ? 'indexed-mask' : '';
    image.onload = () => notice('explorerImageStatus', '');
    image.onerror = () => notice('explorerImageStatus', 'This image is unavailable.');
    image.src = fileUrl(base, file, false);
    dialog.showModal();
  }

  function thumbnail(base, file, caption) {
    const figure = node('figure', undefined, 'explorer-thumb');
    figure.append(node('figcaption', caption));
    if (!file?.available) { figure.append(node('small', 'Image unavailable')); return figure; }
    const button = action(undefined, () => showImage(base, file, caption));
    const image = node('img', undefined, file.kind === 'parsing' ? 'indexed-mask' : undefined);
    image.alt = caption; image.loading = 'lazy'; image.decoding = 'async';
    button.setAttribute('aria-label', t('Open {0}', caption));
    image.onerror = () => button.replaceWith(node('small', 'Image unavailable'));
    image.src = fileUrl(base, file, true);
    button.append(image); figure.append(button);
    return figure;
  }

  function folderTree(base, files) {
    const tree = node('ul', undefined, 'explorer-tree');
    const folders = new Map([['', tree]]);
    for (const file of files) {
      const parts = file.path.split('/'), filename = parts.pop();
      let parent = '', list = tree;
      for (const part of parts) {
        parent += '/' + part;
        if (!folders.has(parent)) {
          const item = node('li'), folder = node('details'), children = node('ul');
          folder.append(node('summary', isolate(part), 'file-path'), children);
          item.append(folder); list.append(item);
          folders.set(parent, children);
        }
        list = folders.get(parent);
      }
      const item = node('li');
      if (!file.available) item.textContent = t('{0} (missing)', isolate(filename));
      else if (file.kind === 'metadata') {
        const link = node('a', isolate(filename), 'file-path');
        link.href = fileUrl(base, file, false); link.download = filename;
        item.append(link);
      } else item.append(action(isolate(filename), () => showImage(base, file, file.label ? term(file.label) : isolate(filename))));
      list.append(item);
    }
    return tree;
  }

  function fields(values) {
    const list = node('dl', undefined, 'explorer-fields');
    for (const [label, value] of Object.entries(values)) {
      if (value !== null && value !== undefined) {
        const display = typeof value === 'boolean' ? t(value ? 'Yes' : 'No') :
          label === 'color' || label.endsWith('_color') ? term(value) :
          Array.isArray(value) ? isolate(value.join(', ')) : isolate(value);
        list.append(node('dt', field(label)), node('dd', display));
      }
    }
    return list;
  }

  function renderPerson(person, base) {
    const heading = node('div', undefined, 'row');
    heading.append(node('h3', t('Person {0}', isolate(person.person_id))));
    if (person.files.some(file => file.available)) {
      const download = node('a', 'Download person ZIP', 'button');
      download.href = base + '/zip'; download.download = `person-${person.person_id}.zip`;
      heading.append(download);
    }
    detail.replaceChildren(heading);
    const metadata = node('details');
    metadata.append(node('summary', 'Person metadata'), fields({session_id: person.session_id, ...person.source, ...person.observations}));
    detail.append(metadata);
    const source = node('div', undefined, 'explorer-thumbnails');
    for (const [kind, caption] of [['source', 'Source crop'], ['parsing', 'Human parsing mask'], ['overlay', 'Segmentation overlay']]) {
      const matches = person.files.filter(file => file.kind === kind);
      if (matches.length) {
        source.append(...matches.map(file => thumbnail(base, file, matches.length > 1 ? t('{0} · frame {1}', t(caption), countNumber(file.frame_id)) : t(caption))));
      } else if (kind !== 'overlay') source.append(thumbnail(base, null, caption));
    }
    detail.append(source);
    for (const [kind, title] of [['part', 'Extracted regions'], ['mask', 'Category masks']]) {
      const matches = person.files.filter(file => file.kind === kind);
      const group = node('details'), images = node('div', undefined, 'explorer-thumbnails');
      group.append(node('summary', title));
      if (matches.length) {
        images.append(...matches.map(file => thumbnail(base, file, file.label ? term(file.label) : isolate(file.path))));
        group.append(images);
      } else group.append(node('p', 'No images retained.', 'empty'));
      detail.append(group);
    }
    const attributes = node('details');
    attributes.append(node('summary', 'Clothing attributes and classes'));
    if (person.categories.length) attributes.append(node('p', person.categories.map(term).join('، ')));
    const descriptions = person.class_details.filter(item => item.label).map(item => {
      const {label, ...values} = item;
      return [node('h4', term(label)), fields(values)];
    });
    attributes.append(...descriptions.flat());
    if (Object.keys(person.attributes).length) attributes.append(fields(person.attributes));
    if (Object.keys(person.parsing_labels).length) attributes.append(node('p', 'Parsing mask values'), fields(person.parsing_labels));
    if (!person.categories.length && !Object.keys(person.attributes).length) {
      attributes.append(node('p', 'No semantic attributes available.', 'empty'));
    }
    detail.append(attributes);
    const tree = node('details');
    tree.append(node('summary', 'Artifact folders'), person.files.length ? folderTree(base, person.files) :
      node('p', 'No artifacts were saved for this person.', 'empty'));
    detail.append(tree);
  }

  async function loadPerson(id, background = false) {
    const token = ++detailRequest;
    selectedPerson = id;
    if (dialog.open && !background) dialog.close();
    for (const button of personList.children) button.setAttribute('aria-pressed', Number(button.dataset.person) === id);
    if (!background) detail.replaceChildren(node('p', 'Loading person…', 'empty'));
    const base = `${root}/${selected}/persons/${id}`;
    try {
      const person = await api(base);
      if (token === detailRequest) renderPerson(person, base);
    } catch {
      if (token === detailRequest) detail.replaceChildren(node('p', t('Could not load person.'), 'empty'));
    }
  }

  panel.ontoggle = () => { if (panel.open) loadSessions(); };
  sessionControl.onchange = () => selectSession(sessionControl.value);
  $('explorerRefresh').onclick = () => { loadSessions(false, true); loadPeople(); };
  $('explorerSessionsMore').onclick = () => loadSessions(true);
  search.oninput = () => {
    clearTimeout(timer); ++listRequest;
    timer = setTimeout(() => { personOffset = 0; loadPeople(); }, 180);
  };
  categoryControl.onchange = () => { clearTimeout(timer); personOffset = 0; loadPeople(); };
  $('explorerPrev').onclick = () => { personOffset = Math.max(0, personOffset - pageSize); loadPeople(); };
  $('explorerNext').onclick = () => { personOffset += pageSize; loadPeople(); };
  $('explorerCloseImage').onclick = () => dialog.close();
  dialog.onclose = () => $('explorerFullImage').removeAttribute('src');

  return {
    update(state) {
      if (!state?.id) { current = null; revision = null; return; }
      const previous = current;
      current = state.id;
      const nextRevision = `${current}:${state.gallery_total}:${state.state}`;
      const changed = revision !== nextRevision;
      revision = nextRevision;
      if (!panel.open || !changed) return;
      if (previous !== current || !sessions.has(current)) {
        sessions.set(current, {id: current, state: state.state}); sessionOptions();
        if (!selected) { selectSession(current); sessionOptions(); return; }
      }
      if (selected === current) {
        loadPeople(true);
        if (state.state !== 'running' && selectedPerson !== null) loadPerson(selectedPerson, true);
      }
    }
  };
};
