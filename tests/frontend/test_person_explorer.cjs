/* Test the dashboard script's behavior with a small DOM double and no dependencies. */
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {setTimeout: delay} = require('node:timers/promises');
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
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  get firstChild() { return this.children[0]; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this[name]; }
  showModal() { this.open = true; }
  close() { this.open = false; this.onclose?.(); }
}

const saved = 'a'.repeat(32), active = 'b'.repeat(32);
const sourcePath = 'records/7/4/person.jpg';
const tick = () => new Promise(resolve => setImmediate(resolve));

function build() {
  const elements = new Map(), calls = [], watching = [];
  const $ = id => {
    if (!elements.has(id)) elements.set(id, new Element('control'));
    return elements.get(id);
  };
  globalThis.document = {getElementById: $, createElement: tag => new Element(tag)};
  const explorer = startPersonExplorer(async path => {
    calls.push(path);
    const url = new URL(path, 'http://localhost');
    if (url.pathname.endsWith('/sessions')) return {
      sessions: [{id: saved, state: 'saved'}, {id: active, state: 'running'}], total: 2,
    };
    if (url.pathname.endsWith('/persons')) {
      return {persons: [7], categories: ['Upper-clothes'], total: 1};
    }
    return {
      person_id: 7, session_id: saved, source: {frame_id: 4}, observations: {},
      categories: ['Upper-clothes'], attributes: {}, class_details: [], parsing_labels: {},
      files: [{path: sourcePath, kind: 'source', available: true},
        {path: 'records/7/4/masks/hair.png', kind: 'mask', label: 'Hair', available: false}],
    };
  }, key => watching.push(key));
  return {$, explorer, calls, watching};
}

function descendants(element) {
  return [element, ...element.children.flatMap(descendants)];
}

test('opening a session shows lazy thumbnails, ZIP, missing paths, and an on-demand original', async () => {
  const {$, calls} = build();
  assert.equal(calls.length, 0);
  $('personExplorer').open = true;
  $('personExplorer').ontoggle();
  await tick();
  assert.equal($('explorerSession').value, saved);
  $('explorerPeople').children[0].onclick();
  await tick();
  const detail = descendants($('explorerDetail'));
  const image = detail.find(item => item.tag === 'img');
  assert.equal(image.loading, 'lazy');
  assert.match(image.src, /thumbnail=1/);
  assert.equal($('explorerFullImage').src, undefined);
  assert.ok(detail.some(item => item.download === 'person-7.zip' && item.href.endsWith('/persons/7/zip')));
  assert.ok(detail.some(item => item.textContent === t('{0} (missing)', isolate('hair.png'))));
  assert.ok(detail.some(item => item.textContent === 'ماسک‌های دسته‌ها'));
  detail.find(item => item.attributes['aria-label'] === t('Open {0}', t('Source crop'))).onclick();
  assert.equal($('explorerImageDialog').open, true);
  assert.equal(new URL($('explorerFullImage').src, 'http://localhost').searchParams.get('path'), sourcePath);
  assert.doesNotMatch($('explorerFullImage').src, /thumbnail/);
  $('explorerCloseImage').onclick();
  assert.equal($('explorerFullImage').src, undefined);
});

test('only active-session revisions refresh people and filters can be combined', async () => {
  const {$, explorer, calls, watching} = build();
  $('personExplorer').open = true;
  $('personExplorer').ontoggle();
  await tick();
  $('explorerSession').value = active;
  $('explorerSession').onchange();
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
  $('explorerSession').value = saved;
  $('explorerSession').onchange();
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
