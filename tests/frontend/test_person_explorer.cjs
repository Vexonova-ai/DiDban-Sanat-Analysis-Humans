/* Test the dashboard script's behavior with a small DOM double and no dependencies. */
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {setTimeout: delay} = require('node:timers/promises');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
require('../../src/pipeline/dashboard_fa.js');
require('../../src/pipeline/person_explorer.js');
const {t, term, isolate, detail} = dashboardLocale;

class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.dataset = {};
    this.attributes = {};
    this.value = '';
    this.textContent = '';
    this.style = {setProperty() {}};
    const classes = new Set();
    this.classList = {add: value => classes.add(value), remove: value => classes.delete(value),
      contains: value => classes.has(value)};
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  get firstChild() { return this.children[0]; }
  get options() { return this.children; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this[name]; }
  focus() {}
  scrollTo() {}
  showModal() { this.open = true; }
  close() { this.open = false; this.onclose?.(); }
}

const saved = 'a'.repeat(32), active = 'b'.repeat(32);
const sourcePath = 'records/7/4/person.jpg';
const tick = () => new Promise(resolve => setImmediate(resolve));

const dashboardMarkup = readFileSync(join(__dirname, '../../src/pipeline/dashboard.html'), 'utf8');
const dashboardScript = dashboardMarkup.match(/<script>([\s\S]*?)<\/script>/)[1];

async function launchDashboard({preferences = {}, sessions = [], jobs = {}, archived = [], fail = false} = {}) {
  const elements = new Map();
  const lookedUp = [], opened = [], storage = new Map(Object.entries(preferences));
  function createElement(tag) {
    const element = new Element(tag);
    element.style = {};
    element.paused = true;
    element.load = () => {};
    element.addEventListener = () => {};
    return element;
  }
  for (const [markup, tag, id] of dashboardMarkup.matchAll(/<([\w-]+)\b[^>]*\sid="([^"]+)"[^>]*>/g)) {
    const element = createElement(tag);
    element.hidden = /\shidden(?:\s|>)/.test(markup);
    elements.set(id, element);
  }
  elements.get('sourceKind').value = 'file';
  const response = (data, status = 200) => ({status, ok: status === 200, json: async () => data});
  const fetch = async path => {
    const {pathname} = new URL(path, 'http://localhost');
    if (pathname === '/api/health') return response({checks: [], confirmation_frames: 15});
    if (pathname === '/api/explorer/sessions') {
      return fail ? response({}, 503) : response({sessions, total: sessions.length});
    }
    const id = pathname.split('/').find(part => /^[0-9a-f]{32}$/.test(part));
    if (pathname.endsWith('/persons')) return archived.includes(id) ? response({}) : response({}, 404);
    lookedUp.push(id);
    return jobs[id] ? response(jobs[id]) : response({}, 404);
  };
  await runInNewContext(dashboardScript, {
    dashboardLocale: {...dashboardLocale, localizeMarkup() {}},
    startPersonExplorer: () => ({update() {}, openSaved: id => opened.push(id)}),
    document: {getElementById: id => elements.get(id), createElement, addEventListener() {}},
    localStorage: {
      getItem: key => storage.get(key),
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
    fetch, setTimeout() {}, clearTimeout() {},
  });
  return {get: id => elements.get(id), storage, opened, lookedUp};
}

test('first launch is quiet and a returning browser sees an empty history message', async () => {
  const first = await launchDashboard();
  assert.equal(first.get('alert').hidden, true);
  assert.equal(first.get('sessionNotice').hidden, true);
  assert.equal(first.get('dropContent').hidden, false);
  assert.deepEqual(first.lookedUp, []);
  const returning = await launchDashboard({preferences: {'didban-visited': '1'}});
  assert.equal(returning.get('sessionNotice').textContent, t('No saved or active sessions.'));
});

test('a missing selection clears the saved pointer while a load failure preserves it', async () => {
  const preferences = {'didban-job': saved};
  const missing = await launchDashboard({preferences});
  assert.equal(missing.get('sessionNotice').textContent, t('The selected session no longer exists.'));
  assert.equal(missing.storage.has('didban-job'), false);
  const failure = await launchDashboard({preferences, fail: true});
  assert.equal(failure.get('stateBadge').textContent, t('Session loading failed'));
  assert.equal(failure.get('sessionRetry').hidden, false);
  assert.equal(failure.storage.get('didban-job'), saved);
});

test('active jobs resume, completed jobs show results, and archived sessions open in history', async () => {
  const preferences = {'didban-job': saved};
  const current = await launchDashboard({
    preferences,
    sessions: [{id: active, state: 'running'}],
    jobs: {[active]: {id: active, state: 'running', source_kind: 'camera', frames: 10, gallery_offset: 0}},
  });
  assert.deepEqual(current.lookedUp, [active]);
  assert.equal(current.get('stopButton').hidden, false);
  assert.equal(current.get('stopButton').textContent, t('Stop live analysis'));
  assert.equal(current.get('progressBar').hidden, true);
  assert.equal(current.storage.get('didban-job'), active);
  const completed = await launchDashboard({
    preferences,
    jobs: {[saved]: {id: saved, state: 'completed', frames: 10, total: 10, gallery_offset: 0}},
  });
  assert.equal(completed.get('stateBadge').textContent, t('completed'));
  assert.equal(completed.get('sessionResults').hidden, false);
  assert.equal(completed.get('stopButton').hidden, true);
  assert.equal(completed.get('progressBar').attributes['aria-valuenow'], '100');
  const archive = await launchDashboard({preferences, archived: [saved]});
  assert.deepEqual(archive.opened, [saved]);
  assert.equal(archive.get('stateBadge').textContent, t('Saved session'));
});

function build() {
  const elements = new Map(), calls = [], watching = [];
  const $ = id => {
    if (!elements.has(id)) elements.set(id, new Element('control'));
    return elements.get(id);
  };
  globalThis.document = {getElementById: $, createElement: tag => new Element(tag), addEventListener() {}};
  const explorer = startPersonExplorer(async path => {
    calls.push(path);
    const url = new URL(path, 'http://localhost');
    if (url.pathname.endsWith('/sessions')) return {
      sessions: [{id: saved, state: 'saved'}, {id: active, state: 'running'}], total: 2,
    };
    if (url.pathname.endsWith('/persons')) {
      return {persons: [7], categories: ['Upper-clothes'], total: 1, cards: [{
        person_id: 7, analysis: 'analyzed', thumbnail: {path: sourcePath}, source: {frame_id: 4},
      }]};
    }
    return {
      person_id: 7, session_id: saved, source: {frame_id: 4}, observations: {},
      categories: ['Upper-clothes'], attributes: {}, class_details: [], parsing_labels: {},
      files: [{path: sourcePath, kind: 'source', available: true},
        {path: 'records/7/4/parsing.png', kind: 'parsing', available: true},
        {path: 'records/7/4/masks/hair.png', kind: 'mask', label: 'Hair', available: false}],
    };
  }, key => watching.push(key));
  return {$, explorer, calls, watching};
}

function descendants(element) {
  return [element, ...element.children.flatMap(descendants)];
}

test('the gallery opens tabbed details and loads full images only in the viewer', async () => {
  const {$, calls} = build();
  assert.equal(calls.length, 0);
  $('personExplorer').open = true;
  $('personExplorer').ontoggle();
  await tick();
  assert.equal($('explorerSessions').children[0].attributes['aria-pressed'], 'true');
  const card = $('explorerPeople').children[0];
  assert.equal(card.attributes['aria-pressed'], 'true');
  assert.match(descendants(card).find(item => item.tag === 'img').src, /thumbnail=1/);
  const detail = descendants($('explorerDetail'));
  const image = detail.find(item => item.tag === 'img');
  assert.equal(image.loading, 'lazy');
  assert.match(image.src, /thumbnail=1/);
  assert.equal($('explorerFullImage').src, undefined);
  assert.ok(detail.some(item => item.download === 'person-7.zip' && item.href.endsWith('/persons/7/zip')));
  assert.equal(detail.filter(item => item.attributes.role === 'tab').length, 6);
  detail.find(item => item.attributes['aria-label'] === t('Open {0}', t('Source crop'))).onclick();
  assert.equal($('explorerImageDialog').open, true);
  assert.equal(new URL($('explorerFullImage').src, 'http://localhost').searchParams.get('path'), sourcePath);
  assert.doesNotMatch($('explorerFullImage').src, /thumbnail/);
  const arrow = (target, preventDefault) => ({target, key: 'ArrowLeft', preventDefault});
  const dialog = $('explorerImageDialog');
  dialog.onkeydown(arrow($('explorerImageMode'), () => assert.fail('Selector keys must remain native')));
  assert.match($('explorerFullImage').src, /person.jpg/);
  let prevented = false;
  dialog.onkeydown(arrow(dialog, () => { prevented = true; }));
  assert.equal(prevented, true);
  assert.match($('explorerFullImage').src, /parsing.png/);
  $('explorerImagePrev').onclick();
  $('explorerZoomIn').onclick();
  assert.equal($('explorerZoomValue').textContent, '150%');
  $('explorerImageNext').onclick();
  assert.match($('explorerFullImage').src, /parsing.png/);
  $('explorerCloseImage').onclick();
  assert.equal($('explorerFullImage').src, undefined);
  detail.find(item => item.textContent === t('Stored files')).onclick();
  assert.ok(descendants($('explorerDetail')).some(item => item.textContent.endsWith('masks/hair.png')));
});

test('only active-session revisions refresh people and filters can be combined', async () => {
  const {$, explorer, calls, watching} = build();
  $('personExplorer').open = true;
  $('personExplorer').ontoggle();
  await tick();
  $('explorerSessions').children.find(item => item.dataset.session === active).onclick();
  await tick();
  assert.deepEqual(watching, [active]);
  assert.equal($('explorerCategory').children[1].textContent, 'لباس بالاتنه');
  $('explorerCategory').value = 'Upper-clothes';
  $('explorerQuery').value = '۷';
  $('explorerQuery').oninput();
  await delay(200);
  assert.match(calls.at(-1), /q=7&category=Upper-clothes/);
  explorer.update({id: active, state: 'running', gallery_total: 1});
  await tick();
  const count = calls.length;
  explorer.update({id: active, state: 'running', gallery_total: 1});
  assert.equal(calls.length, count);
  explorer.update({id: active, state: 'running', gallery_total: 2});
  assert.equal(calls.length, count + 1);
  assert.match(calls.at(-1), /q=7&category=Upper-clothes/);
  $('explorerSessions').children.find(item => item.dataset.session === saved).onclick();
  await tick();
  const savedCount = calls.length;
  explorer.update({id: active, state: 'running', gallery_total: 3});
  assert.equal(calls.length, savedCount);
});

test('display translations preserve technical data and handle server errors', () => {
  assert.equal(term('Upper-clothes'), 'لباس بالاتنه');
  assert.equal(term('unknown-stage'), isolate('unknown-stage'));
  assert.equal(detail('Cannot open the selected live source.'), 'منبع زندهٔ انتخاب‌شده باز نشد.');
  assert.equal(detail('Exception includes a private file path'), t('Unexpected error'));
});
