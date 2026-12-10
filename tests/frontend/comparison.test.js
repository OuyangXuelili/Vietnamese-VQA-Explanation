'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

class Element {
  constructor(tag = 'div', text = '') {
    this.tagName = tag; this.text = text; this.children = [];
    this.attributes = {}; this.listeners = {}; this.value = ''; this.hidden = false;
  }
  append(...nodes) { this.children.push(...nodes); }
  appendChild(node) { this.append(node); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(name, value) { this.attributes[name] = value; }
  getAttribute(name) { return this.attributes[name]; }
  addEventListener(name, listener) { this.listeners[name] = listener; }
  set textContent(value) { this.text = String(value); this.children = []; }
  get textContent() { return this.text + this.children.map(node => node.textContent).join(''); }
  set innerHTML(_) { throw new Error('Raw output must be inserted as text'); }
  contains(_) { return false; }
  focus() {}
}

function makeRoot() {
  const nodes = new Map();
  const root = {querySelector(selector) {
    if (!nodes.has(selector)) nodes.set(selector, new Element());
    return nodes.get(selector);
  }};
  return {root, get: id => root.querySelector('#' + id)};
}

function runtime() {
  const document = {createElement: tag => new Element(tag), activeElement: null,
                    body: {classList: {contains: () => false}}};
  const context = vm.createContext({document, URLSearchParams, URL, Blob,
    location: {pathname: '/', hash: '', href: 'http://localhost/', origin: 'http://localhost'},
    fetch: () => { throw new Error('Embedded results must work without a network'); }});
  const file = path.resolve(__dirname, '../../app/static/comparison.js');
  vm.runInContext(fs.readFileSync(file, 'utf8'), context);
  return context;
}

function data() {
  const model = {id: 'm1', label: 'M1', method: 'SFT', identity: {
    model_id: 'backbone', model_revision: 'locked'}, protocol: {
    compute_dtype: 'torch.float16', max_new_tokens: 128, min_pixels: 1, max_pixels: 1},
    metrics: {exact_match: .5, token_f1: .6, rouge_l: .4, bertscore: .8}};
  const item = (id, question) => ({question_id: id, image_id: id, question,
    image: 'data:image/jpeg;base64,AA==', reference_answer: 'xanh', reference_explanations: ['ảnh'],
    outputs: {m1: {answer: '<script>untrusted</script>', explanation: 'chi tiết ảnh',
      raw_output: '<raw>& untouched', format_valid: true, latency_seconds: 1.2,
      scores: {exact_match: 0}}}});
  return {schema: 'vqa_comparison_site_v1', sample: {count: 2}, groups: [
    {id: 'main', title: 'Nghiên cứu chính', note: 'Đã khóa', n: 1407, n_images: 1383,
     models: [model], cases: [item('q1', 'Người đang làm gì?'), item('q2', 'Ảnh màu gì?')]},
    {id: 'm4', title: 'Nâng cấp', note: 'Thăm dò', n: 1407, n_images: 1383,
     models: [model], cases: [item('q3', 'Có con mèo không?')]},
  ]};
}

test('embedded viewer loads offline and preserves untrusted outputs as text', async () => {
  const context = runtime(), view = makeRoot();
  await context.mountComparison(view.root, data());
  assert.equal(view.get('comparison-content').hidden, false);
  assert.equal(view.get('case-question').textContent, 'Người đang làm gì?');
  assert.match(view.get('output-cards').textContent, /<script>untrusted<\/script>/);
  assert.match(view.get('output-cards').textContent, /<raw>& untouched/);
  assert.equal(view.get('case-image').src, 'data:image/jpeg;base64,AA==');
  assert.equal(view.get('study').children.length, 2);
});

test('search, next and group switching stay within the selected data', async () => {
  const context = runtime(), view = makeRoot();
  await context.mountComparison(view.root, data());
  view.get('next').listeners.click();
  assert.equal(view.get('case-question').textContent, 'Ảnh màu gì?');
  view.get('case-search').value = 'MAU';
  view.get('case-search').listeners.input();
  assert.equal(view.get('case-list').children.length, 1);
  view.get('case-search').value = 'ĐANG';
  view.get('case-search').listeners.input();
  assert.equal(view.get('case-question').textContent, 'Người đang làm gì?');
  view.get('case-search').value = 'không có kết quả';
  view.get('case-search').listeners.input();
  assert.equal(view.get('case-detail').hidden, true);
  assert.equal(view.get('next').disabled, true);
  view.get('case-search').value = '';
  view.get('study').listeners.change({target: {value: 'm4'}});
  assert.equal(view.get('case-question').textContent, 'Có con mèo không?');
  assert.equal(view.get('case-list').children.length, 1);
});

test('separate embedded viewers do not overwrite each other', async () => {
  const context = runtime(), a = makeRoot(), b = makeRoot();
  await context.mountComparison(a.root, data());
  await context.mountComparison(b.root, data());
  a.get('next').listeners.click();
  assert.equal(a.get('case-question').textContent, 'Ảnh màu gì?');
  assert.equal(b.get('case-question').textContent, 'Người đang làm gì?');
});

test('invalid dataset leaves a visible error', async () => {
  const context = runtime(), view = makeRoot();
  await context.mountComparison(view.root, {schema: 'wrong', groups: []});
  assert.match(view.get('load-status').textContent, /Chưa đọc được bộ kết quả/);
});

test('standalone mode loads JSON and retains question links', async () => {
  const context = runtime(), view = makeRoot(), links = [];
  context.document.querySelector = selector => selector === '#comparison-data'
    ? null : view.root.querySelector(selector);
  context.fetch = async () => ({ok: true, json: async () => data()});
  context.history = {replaceState: (...args) => links.push(args[2])};
  context.location.hash = '#study=main&q=q2';
  context.location.pathname = '/comparison/';
  await context.mountComparison(context.document);
  assert.equal(view.get('case-question').textContent, 'Ảnh màu gì?');
  assert.equal(view.get('live-link').href, 'http://localhost/');
  assert.equal(links.at(-1), '#study=main&q=q2');
});


test('script errors are marked in answer fields while raw results and metrics stay intact', async () => {
  for (const foreign of ['ghế\u30d9\u30f3', 'Bàn\u51f3', 'ảnh\ufffd', '\u{20000}', '\u03c0']) {
    const context = runtime(), view = makeRoot(), dataset = data();
    const result = dataset.groups[0].cases[0].outputs.m1;
    result.answer = foreign; result.explanation = foreign; result.raw_output = `Đáp án: ${foreign}`;
    const before = JSON.stringify(dataset);
    await context.mountComparison(view.root, dataset);
    const card = view.get('output-cards').children[0];
    const answer = card.children.find(node => node.className === 'answer-cell');
    const explanation = card.children.find(node => node.className === 'explanation-cell');
    const mainText = explanation.children.find(node => node.className === 'output-explanation');
    assert.match(answer.textContent, /lỗi ký tự/);
    assert.ok(!answer.textContent.includes(foreign));
    assert.ok(!mainText.textContent.includes(foreign));
    assert.ok(card.textContent.includes(result.raw_output));
    assert.equal(JSON.stringify(dataset), before);
  }
});
