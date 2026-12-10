'use strict';

function mountComparison(root = document, embeddedData = null) {

const compareEl = id => root.querySelector(`#${id}`);
let comparisonData, currentGroup, selectedId;
const searchText = value => String(value).normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[đĐ]/g, 'd').toLowerCase();
const scoreText = value => (value * 100).toLocaleString('vi-VN', {minimumFractionDigits: 2, maximumFractionDigits: 2});
const scriptIssue = value => String(value || '').includes('\ufffd') || [...String(value || '')].some(
  char => /\p{Letter}/u.test(char) && !/\p{Script=Latin}/u.test(char));
const displayText = (value, empty) => scriptIssue(value)
  ? 'Đầu ra có lỗi ký tự.' : value || empty;

function makeNode(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function visibleCases() {
  const query = searchText(compareEl('case-search').value.trim());
  return currentGroup.cases.filter(item => searchText(`${item.question_id} ${item.question}`).includes(query));
}

function showCase(item) {
  selectedId = item.question_id;
  compareEl('case-id').textContent = `Câu ${item.question_id} · Ảnh ${item.image_id}`;
  compareEl('case-question').textContent = item.question;
  compareEl('case-image').src = item.image;
  compareEl('case-image').alt = `Ảnh cho câu hỏi: ${item.question}`;
  compareEl('reference-answer').textContent = `Đáp án: ${item.reference_answer}`;
  compareEl('reference-explanation').textContent = item.reference_explanations.join('\n');
  compareEl('output-cards').replaceChildren();
  for (const model of currentGroup.models) {
    const result = item.outputs[model.id];
    const card = makeNode('article', undefined, 'output-card');
    const identity = makeNode('div', undefined, 'model-identity');
    identity.append(makeNode('h3', model.label), makeNode('p', model.method, 'model-method'));
    const answer = makeNode('div', undefined, 'answer-cell');
    answer.append(makeNode('p', 'Đáp án', 'output-caption'));
    answer.append(makeNode('p', displayText(result.answer, '(Đáp án rỗng)'), 'output-answer'));
    answer.append(makeNode('span', result.scores.exact_match ? 'EM: khớp tham chiếu' : 'EM: chưa khớp tham chiếu', 'em-label'));
    if (!result.format_valid) answer.append(makeNode('p', 'Đầu ra sai định dạng', 'output-caption'));
    const explanation = makeNode('div', undefined, 'explanation-cell');
    explanation.append(makeNode('p', 'Lời giải thích', 'output-caption'));
    explanation.append(makeNode('p', displayText(result.explanation, '(Không có giải thích)'), 'output-explanation'));
    if ([result.answer, result.explanation, result.raw_output].some(scriptIssue)) {
      explanation.append(makeNode('p', 'Đầu ra có lỗi ký tự. Chỉ số được tính trên bản gốc.', 'output-caption'));
    }
    const meta = makeNode('div', undefined, 'output-meta');
    meta.append(makeNode('p', `Lần chạy gốc: ${result.latency_seconds.toFixed(2)} giây`, 'output-caption'));
    const raw = makeNode('details');
    raw.append(makeNode('summary', 'Đầu ra gốc'), makeNode('pre', result.raw_output));
    meta.append(raw);
    explanation.append(meta);
    card.append(identity, answer, explanation);
    compareEl('output-cards').append(card);
  }
  try { if (root === document) history.replaceState(null, '', `#study=${currentGroup.id}&q=${encodeURIComponent(selectedId)}`); }
  catch { /* Local files can restrict history updates. */ }
}

function renderCases() {
  const keepListFocus = compareEl('case-list').contains(document.activeElement);
  const cases = visibleCases();
  let index = cases.findIndex(item => item.question_id === selectedId);
  if (index < 0) index = 0;
  compareEl('case-list').replaceChildren();
  compareEl('case-count').textContent = `${cases.length} / ${currentGroup.cases.length} câu trong mẫu`;
  compareEl('case-detail').hidden = !cases.length;
  compareEl('empty-search').hidden = Boolean(cases.length);
  compareEl('previous').disabled = !cases.length || index === 0;
  compareEl('next').disabled = !cases.length || index === cases.length - 1;
  compareEl('case-position').textContent = cases.length ? `${index + 1} / ${cases.length}` : '0 / 0';
  if (!cases.length) return;
  showCase(cases[index]);
  for (const item of cases) {
    const button = makeNode('button', undefined, 'case-item');
    button.type = 'button';
    button.title = item.question;
    button.setAttribute('aria-current', String(item.question_id === selectedId));
    button.append(makeNode('span', item.question), makeNode('small', `ID ${item.question_id}`));
    button.addEventListener('click', () => { selectedId = item.question_id; renderCases(); });
    compareEl('case-list').append(button);
  }
  if (keepListFocus) compareEl('case-list').querySelector('[aria-current="true"]').focus({preventScroll: true});
}

function setGroup(id) {
  currentGroup = comparisonData.groups.find(group => group.id === id) || comparisonData.groups[0];
  compareEl('study').value = currentGroup.id;
  compareEl('study-scope').textContent = `${currentGroup.n.toLocaleString('vi-VN')} câu · ${currentGroup.n_images.toLocaleString('vi-VN')} ảnh validation · seed 42`;
  compareEl('study-note').textContent = currentGroup.note;
  compareEl('metrics-caption').textContent = 'Chỉ số trên toàn bộ validation';
  compareEl('metrics-body').replaceChildren();
  compareEl('source-info').replaceChildren();
  for (const model of currentGroup.models) {
    const row = makeNode('tr');
    row.append(makeNode('td', model.label));
    for (const metric of ['exact_match', 'token_f1', 'rouge_l', 'bertscore']) row.append(makeNode('td', scoreText(model.metrics[metric])));
    compareEl('metrics-body').append(row);
    const source = makeNode('div', undefined, 'source-record');
    source.append(makeNode('strong', model.label), makeNode('p', model.identity.model_id), makeNode('p', `Revision: ${model.identity.model_revision}`));
    source.append(makeNode('p', `${model.protocol.compute_dtype} · ${model.protocol.max_new_tokens} token tối đa · ${model.protocol.min_pixels}–${model.protocol.max_pixels} pixel`));
    compareEl('source-info').append(source);
  }
  renderCases();
}

function moveCase(offset) {
  const cases = visibleCases();
  if (!cases.length) return;
  const index = Math.max(0, cases.findIndex(item => item.question_id === selectedId));
  selectedId = cases[Math.max(0, Math.min(cases.length - 1, index + offset))].question_id;
  renderCases();
}

async function loadComparison() {
  try {
    const embedded = compareEl('comparison-data');
    if (embeddedData) comparisonData = embeddedData;
    else if (embedded) comparisonData = JSON.parse(embedded.textContent);
    else {
      const response = await fetch('data.json', {cache: 'no-store'});
      if (!response.ok) throw new Error('data');
      comparisonData = await response.json();
    }
    if (comparisonData.schema !== 'vqa_comparison_site_v1' || !comparisonData.groups.length) throw new Error('schema');
    root.querySelector('.brand').href = location.pathname;
    root.querySelector('.page-nav a[aria-current]').href = location.pathname;
    const params = new URLSearchParams(root === document ? location.hash.slice(1) : '');
    selectedId = params.get('q');
    for (const group of comparisonData.groups) {
      const option = makeNode('option', group.title); option.value = group.id; compareEl('study').append(option);
    }
    compareEl('sample-note').textContent = `${comparisonData.sample.count} ảnh validation trong mẫu cố định. Bảng chỉ số phía trên dùng toàn bộ validation.`;
    const live = root === document && (comparisonData.live_url || (location.pathname.startsWith('/comparison/') ? '/' : null));
    if (live) {
      const target = new URL(live, location.href);
      if (target.protocol === 'https:' || (target.origin === location.origin && ['localhost', '127.0.0.1'].includes(target.hostname))) {
        compareEl('live-link').href = target.href; compareEl('live-link').hidden = false;
        compareEl('live-link').title = 'Hỏi ảnh mới cần phiên GPU đang hoạt động';
      }
    }
    if (comparisonData.provenance) {
      compareEl('provenance-download').href = URL.createObjectURL(new Blob([JSON.stringify(comparisonData.provenance, null, 2)], {type:'application/json'}));
    } else compareEl('provenance-download').href = 'provenance.json';
    compareEl('study').addEventListener('change', event => setGroup(event.target.value));
    compareEl('case-search').addEventListener('input', renderCases);
    compareEl('previous').addEventListener('click', () => moveCase(-1));
    compareEl('next').addEventListener('click', () => moveCase(1));
    setGroup(params.get('study'));
    compareEl('load-status').hidden = true;
    compareEl('comparison-content').hidden = false;
  } catch {
    compareEl('load-status').textContent = 'Chưa đọc được bộ kết quả. Hãy tải lại trang hoặc kiểm gói triển khai.';
  }
}

return loadComparison();

}

if (document.body.classList.contains("comparison-page")) mountComparison();
