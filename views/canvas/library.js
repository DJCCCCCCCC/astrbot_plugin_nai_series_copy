import { loadApngCover } from './apng.js';

const bridge = window.AstrBotPluginView;
const tablist = document.querySelector('[role="tablist"]');
const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
const compactLayout = matchMedia('(max-width: 760px)');
const loaded = new Set();
const loading = new Map();
const previewDialog = document.querySelector('#library-preview');
const previewImage = document.createElement('img');
const previewDownload = document.querySelector('#preview-download');
const previewStatus = previewDialog.querySelector('.panel-status');
const presetPanel = document.querySelector('#panel-presets');
const presetForm = document.querySelector('#preset-editor');
const presetNew = document.querySelector('#preset-new');
const presetCancel = document.querySelector('#preset-cancel');
const presetSave = presetForm.querySelector('button[type="submit"]');
const presetFields = presetForm.querySelector('fieldset');
const presetStatus = presetForm.querySelector('.panel-status');
const presetFeedback = document.querySelector('#preset-feedback');
const presetModel = presetForm.elements.namedItem('model');
const inheritNegative = presetForm.elements.namedItem('inherit_negative');
const presetNegative = presetForm.elements.namedItem('negative_prompt');
const presetParameters = document.querySelector('#preset-parameters');
let editedPreset;
let editorLauncher;
let activePreview;

// Use the canvas controls and validation ranges in both forms.
for (const source of document.querySelectorAll('#form .sampling')) {
  const row = source.cloneNode(true);
  for (const label of row.querySelectorAll('label[for]')) label.htmlFor = `preset-${label.htmlFor}`;
  for (const input of row.querySelectorAll('input')) {
    input.name = input.id;
    input.id = `preset-${input.id}`;
    if (input.required) input.placeholder = '沿用模型';
    input.required = false;
  }
  presetParameters.append(row);
}
for (const group of document.querySelectorAll('.smea-switches')) {
  const [sm, dynamic] = group.querySelectorAll('input');
  dynamic.addEventListener('change', () => {
    if (dynamic.checked) sm.checked = true;
  });
  sm.addEventListener('change', () => {
    if (!sm.checked) dynamic.checked = false;
  });
}

// The bridge passes JSON through the parent frame. Only request nearby cards.
const pendingCovers = new Set();
let activeCovers = 0;
const coverObserver = new IntersectionObserver(entries => {
  for (const { target, isIntersecting } of entries) {
    if (isIntersecting) pendingCovers.add(target);
    else pendingCovers.delete(target);
  }
  loadThumbnails();
}, { rootMargin: '180px 0px' });

function loadThumbnails() {
  for (const cover of pendingCovers) {
    if (activeCovers >= 4) break;
    pendingCovers.delete(cover);
    if (!cover.isConnected || cover.closest('[hidden]')) continue;
    coverObserver.unobserve(cover);
    activeCovers++;
    cover.disabled = true;
    cover.textContent = '加载中…';
    cover.classList.remove('retry');
    bridge.apiGet('library/image', { ...cover.dataset, kind: 'thumbnail' })
      .then(async result => {
        if (!cover.isConnected) return;
        const image = new Image();
        image.alt = cover.getAttribute('aria-label');
        image.decoding = 'async';
        image.src = `data:image/${result.format};base64,${result.image}`;
        await image.decode();
        cover.replaceChildren(image);
        cover.onclick = () => openPreview(cover);
      })
      .catch(() => {
        cover.textContent = '缩略图加载失败，点击重试';
        cover.classList.add('retry');
        cover.onclick = () => {
          pendingCovers.add(cover);
          loadThumbnails();
        };
      })
      .finally(() => {
        cover.disabled = false;
        activeCovers--;
        loadThumbnails();
      });
  }
}

document.querySelector('#preview-close').addEventListener('click', () => previewDialog.close());
previewDialog.addEventListener('close', () => {
  if (previewDialog.open) return;
  activePreview = null;
  previewImage.remove();
  previewImage.removeAttribute('src');
});

async function openPreview(cover) {
  const request = { ...cover.dataset };
  activePreview = request;
  const thumbnail = cover.querySelector('img');
  previewImage.alt = cover.getAttribute('aria-label');
  previewStatus.textContent = '正在加载原图…';
  if (thumbnail) {
    previewImage.src = thumbnail.src;
    previewDialog.append(previewImage);
  }
  previewDownload.onclick = () => downloadImage(previewDownload, request);
  previewDialog.showModal();
  document.querySelector('#preview-close').focus({ preventScroll: true });
  try {
    const result = await bridge.apiGet('library/image', { ...request, kind: 'original' });
    if (activePreview !== request || !previewDialog.open) return;
    previewImage.src = `data:image/${result.format};base64,${result.image}`;
    previewDialog.append(previewImage);
    previewStatus.textContent = '';
  } catch {
    if (activePreview === request) previewStatus.textContent = '原图加载失败，请关闭后重试。';
  }
}

async function downloadImage(button, params) {
  button.disabled = true;
  button.textContent = '下载中…';
  try {
    await bridge.download('library/image', { ...params, kind: 'download' });
    button.textContent = '下载';
  } catch {
    button.textContent = '重试下载';
  } finally {
    button.disabled = false;
  }
}

function renderRanking(panel, period, rows) {
  panel.querySelectorAll('[data-period]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.period === period));
  });
  const list = panel.querySelector('[data-results]');
  list.replaceChildren();
  panel.querySelector('.panel-status').textContent = rows.length ? '' : '暂无生图记录';

  for (const [index, row] of rows.entries()) {
    const item = document.createElement('li');
    const rank = document.createElement('strong');
    rank.className = 'rank';
    rank.textContent = index + 1;
    const details = document.createElement('div');
    details.className = 'rank-details';
    const username = document.createElement('span');
    username.textContent = row.nickname ? `${row.nickname} · ${row.user}` : row.user;
    const track = document.createElement('div');
    track.className = 'rank-track';
    track.setAttribute('aria-hidden', 'true');
    const bar = document.createElement('div');
    bar.style.width = `${row.count / rows[0].count * 100}%`;
    track.append(bar);
    details.append(username, track);
    const count = document.createElement('strong');
    count.className = 'rank-count';
    count.textContent = `${row.count} 张`;
    item.append(rank, details, count);
    list.append(item);
  }
}

function appendCards(grid, rows) {
  for (const row of rows) {
    const card = document.createElement('article');
    const title = document.createElement('strong');
    title.textContent = row.name || row.prompt || '无描述';
    const caption = document.createElement('div');
    caption.className = 'card-caption';
    caption.append(title);
    const actions = document.createElement('div');
    actions.className = 'library-actions';
    const description = row.description || row.model;
    if (description) {
      const detail = document.createElement('p');
      detail.textContent = description;
      caption.append(detail);
    }
    if (row.image) {
      const cover = document.createElement('button');
      cover.type = 'button';
      cover.className = 'card-cover';
      cover.setAttribute('aria-label', `放大预览 ${title.textContent}`);
      cover.dataset.view = row.family ? 'presets' : 'gallery';
      cover.dataset.id = row.id;
      if (row.family) cover.dataset.family = row.family;
      card.append(cover);
      coverObserver.observe(cover);

      const enlarge = document.createElement('button');
      enlarge.type = 'button';
      enlarge.textContent = '放大预览';
      enlarge.addEventListener('click', () => openPreview(cover));
      const download = document.createElement('button');
      download.type = 'button';
      download.textContent = '下载';
      download.addEventListener('click', () => downloadImage(download, cover.dataset));
      actions.append(enlarge, download);
    } else {
      const placeholder = document.createElement('p');
      placeholder.className = 'card-placeholder';
      placeholder.textContent = '暂无展示图';
      card.append(placeholder);
    }
    if (row.id && (row.family === 'nai4' || row.family === 'nai5')) {
      const edit = document.createElement('button');
      edit.type = 'button';
      edit.textContent = '编辑';
      edit.setAttribute('aria-controls', 'preset-editor');
      edit.setAttribute('aria-expanded', 'false');
      edit.addEventListener('click', () => openPresetEditor(row, edit));
      actions.append(edit);
    }
    if (actions.childElementCount) caption.append(actions);
    card.append(caption);
    grid.append(card);
  }
}

async function loadView(view, panel, page = 0) {
  if ((!page && loaded.has(view)) || loading.has(view)) return;
  const request = { view, page };
  loading.set(view, request);
  const more = panel.querySelector('.load-more');
  if (more) more.disabled = true;
  const status = panel.querySelector('[data-library-status]');
  status.textContent = '正在加载…';
  try {
    await bridge.ready();
    const data = await bridge.apiGet('library', request);
    if (loading.get(view) !== request) return;
    if (view === 'ranking') {
      const periods = panel.querySelector('.periods');
      periods.onclick = event => {
        const period = event.target.closest('[data-period]')?.dataset.period;
        if (period) renderRanking(panel, period, data.rankings[period]);
      };
      renderRanking(panel, 'total', data.rankings.total);
    } else {
      const grid = panel.querySelector('[data-results]');
      const rows = view === 'gallery' ? data.images : data.presets;
      if (!page) {
        for (const cover of grid.querySelectorAll('.card-cover')) {
          coverObserver.unobserve(cover);
          pendingCovers.delete(cover);
        }
        grid.replaceChildren();
      }
      appendCards(grid, rows);
      status.textContent = grid.childElementCount ? '' : view === 'gallery' ? '暂无保存的图片' : '暂无预设';
      more.hidden = !data.has_more;
      more.onclick = () => loadView(view, panel, page + 1);
      if (view === 'presets') presetNew.disabled = false;
    }
    loaded.add(view);
  } catch {
    if (loading.get(view) !== request) return;
    if (page) {
      status.textContent = '加载失败，请重试。';
      return;
    }
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.textContent = '重试';
    retry.addEventListener('click', () => loadView(view, panel));
    status.replaceChildren('加载失败。', retry);
  } finally {
    if (loading.get(view) === request) {
      loading.delete(view);
      if (more) more.disabled = false;
    }
  }
}

function openPresetEditor(preset, launcher) {
  if (!presetForm.hidden) {
    presetForm.elements.namedItem('name').focus();
    return;
  }
  editedPreset = preset;
  editorLauncher = launcher;
  presetForm.reset();
  for (const section of presetForm.querySelectorAll('details')) {
    section.open = section === presetParameters;
  }
  for (const input of presetParameters.querySelectorAll('input')) {
    if (input.type === 'checkbox') input.checked = preset?.[input.name] ?? false;
    else input.value = preset?.[input.name] ?? '';
  }
  presetModel.querySelector('[data-existing-model]')?.remove();
  if (preset) {
    for (const name of ['name', 'artist_prompt', 'negative_prompt', 'description', 'preview_prompt', 'preview_size']) {
      presetForm.elements.namedItem(name).value = preset[name] ?? '';
    }
    if (![...presetModel.options].some(option => option.value === preset.model)) {
      const existing = new Option(preset.model, preset.model);
      existing.dataset.existingModel = '';
      presetModel.add(existing);
    }
    presetModel.value = preset.model;
  }
  presetModel.disabled = Boolean(preset);
  inheritNegative.checked = preset?.negative_prompt == null;
  presetNegative.disabled = inheritNegative.checked;
  document.querySelector('#preset-editor-title').textContent = preset ? '编辑预设' : '新增预设';
  presetStatus.textContent = '';
  presetFeedback.textContent = '';
  launcher.setAttribute('aria-expanded', 'true');
  presetForm.hidden = false;
  presetForm.elements.namedItem('name').focus();
}

function closePresetEditor() {
  presetForm.hidden = true;
  editorLauncher.setAttribute('aria-expanded', 'false');
  editorLauncher.focus();
}

presetNew.addEventListener('click', () => openPresetEditor(null, presetNew));
presetCancel.addEventListener('click', closePresetEditor);
inheritNegative.addEventListener('change', () => {
  presetNegative.disabled = inheritNegative.checked;
});
presetForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (presetSave.disabled) return;
  const payload = Object.fromEntries(new FormData(presetForm));
  delete payload.inherit_negative;
  payload.model = presetModel.value;
  payload.family = editedPreset?.family ?? (payload.model.startsWith('nai-diffusion-4-') ? 'nai4' : 'nai5');
  if (editedPreset) payload.id = editedPreset.id;
  if (inheritNegative.checked) payload.negative_prompt = null;
  for (const input of presetParameters.querySelectorAll('input')) {
    if (input.type === 'checkbox') payload[input.name] = input.checked;
    else if (input.type === 'number') payload[input.name] = input.value === '' ? null : input.valueAsNumber;
    else payload[input.name] = input.value.trim() || null;
  }
  presetFields.disabled = true;
  presetSave.disabled = true;
  presetCancel.disabled = true;
  presetStatus.textContent = '正在保存…';
  try {
    const saved = await bridge.apiPost('library/presets/save', payload);
    closePresetEditor();
    presetFeedback.textContent = '预设已保存';
    // Preset edits do not change the preview file or the order of the cards.
    if (editedPreset) {
      Object.assign(editedPreset, payload);
      const card = editorLauncher.closest('article');
      card.querySelector('strong').textContent = payload.name;
      card.querySelector('.card-caption p').textContent = payload.description || payload.model;
      const cover = card.querySelector('.card-cover');
      if (cover) cover.setAttribute('aria-label', `放大预览 ${payload.name}`);
    } else if (presetPanel.querySelector('.load-more').hidden) {
      appendCards(presetPanel.querySelector('[data-results]'), [{ ...payload, id: saved.id }]);
      presetPanel.querySelector('[data-library-status]').textContent = '';
    } else {
      presetFeedback.textContent = '预设已保存，可在预设库末页查看。';
    }
    document.dispatchEvent(new Event('presets-changed'));
  } catch (error) {
    presetStatus.textContent = error.message || '保存失败，请重试。';
  } finally {
    presetFields.disabled = false;
    presetSave.disabled = false;
    presetCancel.disabled = false;
  }
});

function selectTab(selected) {
  for (const tab of tabs) {
    const active = tab === selected;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    const panel = document.getElementById(tab.getAttribute('aria-controls'));
    panel.hidden = !active;
    if (!active || tab.id === 'tab-canvas') continue;
    if (tab.id === 'tab-apng') loadApngCover();
    else loadView(tab.id.slice(4), panel);
  }
}

const syncOrientation = () => {
  tablist.setAttribute('aria-orientation', compactLayout.matches ? 'horizontal' : 'vertical');
};
compactLayout.addEventListener('change', syncOrientation);
syncOrientation();

for (const tab of tabs) tab.addEventListener('click', () => selectTab(tab));
document.addEventListener('canvas-generated', () => {
  for (const view of ['ranking', 'gallery']) {
    loaded.delete(view);
    loading.delete(view);
    const panel = document.getElementById(`panel-${view}`);
    if (!panel.hidden) loadView(view, panel);
  }
});
tablist.addEventListener('keydown', event => {
  const index = tabs.indexOf(event.target);
  if (index === -1) return;
  const previous = compactLayout.matches ? 'ArrowLeft' : 'ArrowUp';
  const next = compactLayout.matches ? 'ArrowRight' : 'ArrowDown';
  let target;
  if (event.key === previous) target = tabs[(index + tabs.length - 1) % tabs.length];
  if (event.key === next) target = tabs[(index + 1) % tabs.length];
  if (event.key === 'Home') target = tabs[0];
  if (event.key === 'End') target = tabs.at(-1);
  if (!target) return;
  event.preventDefault();
  target.focus();
  selectTab(target);
});
