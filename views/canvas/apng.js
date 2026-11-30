const bridge = window.AstrBotPluginView;
const form = document.querySelector('#apng-cover-form');
const input = document.querySelector('#apng-cover-file');
const save = document.querySelector('#apng-cover-save');
const remove = document.querySelector('#apng-cover-remove');
const defaultOutput = document.querySelector('#apng-default');
const defaultHint = document.querySelector('#apng-default-hint');
const status = document.querySelector('#apng-cover-status');
const hint = document.querySelector('#apng-cover-hint');
const previewTitle = document.querySelector('#apng-cover-preview-title');
const preview = document.createElement('img');
preview.alt = 'APNG 封面';
const placeholder = document.querySelector('#apng-cover-empty');
const mimeTypes = ['image/png', 'image/jpeg', 'image/webp'];
let storedCover = '';
let defaultEnabled = false;
let selectedPreview = '';
let limit = 0;
let loaded = false;
let busy = false;

function renderCover() {
  input.disabled = !loaded || busy;
  save.disabled = !loaded || busy || !selectedPreview;
  remove.disabled = !loaded || busy || !storedCover;
  defaultOutput.disabled = !loaded || busy || (!storedCover && !defaultEnabled);
  defaultOutput.checked = defaultEnabled;
  if (storedCover) defaultHint.textContent = '开启后，聊天生图默认使用这张封面。';
  else if (defaultEnabled) defaultHint.textContent = '封面已失效，请重新保存封面或关闭默认发送。';
  else defaultHint.textContent = '保存封面后即可开启。';
  previewTitle.textContent = selectedPreview ? '待保存封面' : '封面预览';
  const source = selectedPreview || storedCover;
  placeholder.hidden = Boolean(source);
  if (source) {
    if (preview.getAttribute('src') !== source) preview.src = source;
    if (!preview.isConnected) placeholder.before(preview);
  } else {
    preview.remove();
    preview.removeAttribute('src');
    placeholder.textContent = loaded ? '尚未设置封面' : busy ? '正在读取封面…' : '封面暂不可用';
  }
}

function applySettings(result) {
  storedCover = result.cover;
  defaultEnabled = result.enabled === true;
}

export async function loadApngCover() {
  if (loaded || busy) return;
  busy = true;
  status.textContent = '';
  renderCover();
  try {
    await bridge.ready();
    const result = await bridge.apiGet('apng/cover');
    applySettings(result);
    limit = result.max_bytes;
    hint.textContent = `支持 PNG、JPEG、WebP，最大 ${limit / 1048576} MiB。`;
    loaded = true;
  } catch {
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.textContent = '重试';
    retry.addEventListener('click', loadApngCover);
    status.replaceChildren('封面设置加载失败。', retry);
  } finally {
    busy = false;
    renderCover();
  }
}

function clearSelection() {
  if (selectedPreview) URL.revokeObjectURL(selectedPreview);
  selectedPreview = '';
  input.value = '';
}

input.addEventListener('change', () => {
  if (selectedPreview) URL.revokeObjectURL(selectedPreview);
  selectedPreview = '';
  const file = input.files[0];
  status.textContent = '';
  if (file) {
    if (!file.size || file.size > limit) {
      status.textContent = `请选择不超过 ${limit / 1048576} MiB 的图片。`;
      input.value = '';
    } else if (file.type && !mimeTypes.includes(file.type)) {
      status.textContent = '请选择 PNG、JPEG 或 WebP 图片。';
      input.value = '';
    } else {
      selectedPreview = URL.createObjectURL(file);
    }
  }
  renderCover();
});

async function updateCover(file) {
  if (!loaded || busy) return;
  busy = true;
  status.textContent = file ? '正在保存封面…' : '正在移除封面…';
  renderCover();
  try {
    let image = '';
    if (file) {
      image = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        const onError = () => reject(new Error('读取图片失败，请重新选择。'));
        reader.onload = () => {
          const encoded = String(reader.result).split(',', 2)[1];
          if (encoded) resolve(encoded);
          else onError();
        };
        reader.onerror = onError;
        reader.readAsDataURL(file);
      });
    }
    const result = await bridge.apiPost('apng/cover', {image});
    applySettings(result);
    clearSelection();
    status.textContent = file ? '封面已保存。' : '封面已移除。';
  } catch (error) {
    status.textContent = error.message || '更新封面失败，请重试。';
  } finally {
    busy = false;
    renderCover();
    if (!selectedPreview && !form.closest('[hidden]')) input.focus();
  }
}

form.addEventListener('submit', event => {
  event.preventDefault();
  if (selectedPreview && input.files[0]) updateCover(input.files[0]);
});
remove.addEventListener('click', () => {
  if (storedCover) updateCover();
});
defaultOutput.addEventListener('change', async () => {
  if (defaultOutput.disabled) return;
  const enabled = defaultOutput.checked;
  busy = true;
  status.textContent = '正在更新默认发送设置…';
  renderCover();
  defaultOutput.checked = enabled;
  try {
    applySettings(await bridge.apiPost('apng/cover', {enabled}));
    status.textContent = defaultEnabled ? '聊天生图默认发送 APNG。' : '聊天生图默认发送普通图片。';
  } catch (error) {
    status.textContent = error.message || '更新默认发送设置失败，请重试。';
  } finally {
    busy = false;
    renderCover();
    if (!defaultOutput.disabled && document.activeElement === document.body && !form.closest('[hidden]')) {
      defaultOutput.focus();
    }
  }
});
