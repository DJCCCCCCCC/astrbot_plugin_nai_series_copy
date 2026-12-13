"""Preset operations kept separate from model routing and translation."""

from __future__ import annotations

import re
import uuid
from contextlib import nullcontext
from dataclasses import asdict

from .commands import resolve_size
from .models import (
    GENERATION_DEFAULTS,
    GenerationRequest,
    Preset,
    find_preset,
    generation_parameters,
    model_family,
    normalize_model,
    parse_presets,
)
from .storage import Store

PRESET_HELP = (
    "查看图册 /nai预设 [nai4|nai5] [页码]\n"
    "管理共享预设（仅 AstrBot 管理员）\n"
    "/nai预设 添加 nai5 柔光 --画师 soft lighting, watercolor --负面 blurry\n"
    "/nai预设 修改 nai5 柔光 --改名 水彩 --说明 适合风景\n"
    "/nai预设 修改 nai5 水彩 --步数 28 --CFG 5 --CFG重缩放 0.3 --种子 42\n"
    "/nai预设 修改 nai5 水彩 --采样器 k_euler_ancestral --噪声调度 karras --SMEA 关 --动态SMEA 关\n"
    "/nai预设 删除 nai5 水彩\n"
    "模型族可选 nai4 或 nai5，修改和删除也可用预设 ID。删除需按提示确认。\n"
    "修改只更新指定字段。可用 --画师、--负面、--说明、--试画、--尺寸。\n"
    "生图参数可填“默认”恢复继承。--种子 默认 恢复随机。动态 SMEA 开启时会同时开启 SMEA。\n"
    "新增时省略负面词，或设置 --负面 默认，可沿用模型负面词。--负面 清空 将预设负面词设为空。"
)


def manage_preset(config: dict, store: Store, text: str) -> str:
    """Apply one administrator command to the shared preset library.

    Args:
        config: Mutable AstrBot plugin configuration.
        store: Persistent user settings and preview storage.
        text: Arguments after the chat command, including the operation.

    Returns:
        A confirmation prompt or the result of the change.

    Raises:
        ValueError: The command is malformed or the preset cannot be resolved.
    """
    header, *options = re.split(r"(?<!\S)--", text)
    parts = header.split(maxsplit=2)
    if len(parts) != 3 or parts[1].lower() not in ("nai4", "nai5"):
        raise ValueError(PRESET_HELP)
    action, family, name = parts[0], parts[1].lower(), parts[2].strip()
    if action in ("添加", "新增"):
        preset = Preset(id="", name=name, model=family, artist_prompt="")
        action = "添加"
    elif action in ("删除", "修改", "编辑"):
        preset = find_preset(parse_presets(config.get("presets", [])), name, family)
        if preset is None:
            raise ValueError(f"未找到 {family} 预设，请用 /nai预设 {family} 查看。")
        if action == "删除":
            if not options:
                return (
                    f"将删除共享预设「{family} / {preset.name}」及展示图，清除相关默认和会话选择。"
                    f"确认删除请发送\n/nai预设 删除 {family} {preset.id} --确认"
                )
            if len(options) != 1 or options[0].strip() != "确认":
                raise ValueError("删除仅支持 --确认，请用 /nai预设 帮助 查看用法。")
            _write_preset(config, store, preset, delete=True)
            try:
                store.preview_path(preset).unlink(missing_ok=True)
            except OSError:
                return f"已删除 {family} 预设「{preset.name}」，展示图文件未能清理。"
            return f"已删除 {family} 预设「{preset.name}」。"
        action = "修改"
    else:
        raise ValueError(PRESET_HELP)

    fields = {
        "画师": "artist_prompt",
        "画师串": "artist_prompt",
        "负面": "negative_prompt",
        "负面词": "negative_prompt",
        "说明": "description",
        "试画": "preview_prompt",
        "尺寸": "preview_size",
        "改名": "name",
        "步数": "steps",
        "cfg": "scale",
        "cfg重缩放": "cfg_rescale",
        "cfg-rescale": "cfg_rescale",
        "采样器": "sampler",
        "噪声调度": "noise_schedule",
        "种子": "seed",
        "smea": "sm",
        "动态smea": "sm_dyn",
    }
    if not options:
        raise ValueError(
            "请指定要保存的字段，例如 --画师 watercolor, soft lighting。详见 /nai预设 帮助"
        )
    changes = {}
    for option in options:
        pair = option.split(maxsplit=1)
        if len(pair) != 2 or pair[0].lower() not in fields:
            raise ValueError("选项无效或缺少内容，请用 /nai预设 帮助 查看用法。")
        key, value = fields[pair[0].lower()], pair[1].strip()
        if key in changes:
            raise ValueError(f"重复指定了 --{pair[0]}")
        if key == "name" and action == "添加":
            raise ValueError("添加时请直接填写预设名称，--改名 仅用于修改。")
        if key in ("sm", "sm_dyn"):
            if value.lower() not in ("开", "开启", "true", "关", "关闭", "false", "默认"):
                raise ValueError(f"--{pair[0]} 请填写 开 或 关")
            value = value.lower() in ("开", "开启", "true")
        elif value == "默认" and (key in GENERATION_DEFAULTS or key == "negative_prompt"):
            value = None
        elif key == "seed" and value == "随机":
            value = None
        elif key in ("artist_prompt", "negative_prompt", "description") and value == "清空":
            value = ""
        changes[key] = value
    if changes.get("sm") is False and "sm_dyn" not in changes:
        changes["sm_dyn"] = False
    data = {**asdict(preset), "family": family, **changes}
    save_preset(config, store, data)
    return f"已{action} {family} 预设「{data['name']}」。可用 /预设 {family} {data['name']} 切换。"


def save_preset(config: dict, store: Store, data: dict) -> str:
    """Validate and save a complete preset from chat or the dashboard.

    Args:
        config: Mutable AstrBot plugin configuration.
        store: Persistent user settings and preview storage.
        data: Preset fields with a model family and an optional existing ID.

    Returns:
        The stable ID of the saved preset.

    Raises:
        ValueError: The fields, model family or preview dimensions are invalid.
    """
    if not isinstance(data, dict):
        raise ValueError("请求内容必须是对象")
    family = data.get("family")
    if family not in ("nai4", "nai5"):
        raise ValueError("请选择 NAI 4.5 或 NAI 5")
    keys = ("name", "model", "artist_prompt", "description", "preview_prompt", "preview_size")
    if any(not isinstance(data.get(key), str) for key in keys):
        raise ValueError("预设字段格式无效")
    if data.get("negative_prompt") is not None and not isinstance(data["negative_prompt"], str):
        raise ValueError("负面提示词格式无效")
    name = data["name"].strip()
    model = normalize_model(data["model"].strip())
    if not name or len(data["name"]) > 100 or name.casefold() in ("none", "无"):
        raise ValueError("预设名称不能为空、保留名称或超过 100 字符")
    if not data["model"].strip() or model_family(model) != family:
        raise ValueError("模型与预设模型族不匹配")
    if (
        any(len(data[key]) > 12000 for key in ("artist_prompt", "preview_prompt"))
        or len(data.get("negative_prompt") or "") > 12000
        or len(data["description"]) > 1000
        or len(data["preview_size"]) > 32
    ):
        raise ValueError("预设文本过长")
    width, height = resolve_size(data["preview_size"].strip())
    GenerationRequest(model, "preview", "", width=width, height=height)
    requested_id = data.get("id", "")
    if not isinstance(requested_id, str):
        raise ValueError("预设 ID 格式无效")
    if requested_id and GENERATION_DEFAULTS.keys() - data.keys():
        # An already open dashboard may submit only the original text fields.
        current = find_preset(parse_presets(config.get("presets", [])), requested_id, family)
        if current:
            data = {**current.parameters, **data}
    preset = Preset(
        id=requested_id,
        name=name,
        model=model,
        artist_prompt=data["artist_prompt"].strip(),
        negative_prompt=data.get("negative_prompt"),
        description=data["description"].strip(),
        preview_prompt=data["preview_prompt"].strip(),
        preview_size=data["preview_size"].strip(),
        **generation_parameters(data),
    )
    return _write_preset(config, store, preset)


def _write_preset(config: dict, store: Store, preset: Preset, *, delete: bool = False) -> str:
    """Persist a preset and update only references in its own model family.

    Args:
        config: Mutable AstrBot plugin configuration.
        store: SQLite store containing session selections.
        preset: Validated preset with an empty ID for creation.
        delete: Remove the existing preset instead of updating its fields.

    Returns:
        The affected preset ID.

    Raises:
        ValueError: The target is stale, ambiguous or cannot be saved.
    """
    save = getattr(config, "save_config", None)
    if not callable(save):
        raise ValueError("当前配置不支持保存预设")
    raw = config.get("presets", [])
    if not isinstance(raw, list):
        raise ValueError("当前预设配置不是列表，请先在插件设置中修复")
    presets = parse_presets(raw)
    family = preset.family
    existing = (
        next((p for p in presets if p.id == preset.id and p.family == family), None)
        if preset.id
        else None
    )
    if (preset.id or delete) and existing is None:
        raise ValueError("预设不存在或所属模型族已改变")
    preset_id = preset.id or uuid.uuid4().hex
    identities = {preset.name.casefold(), preset_id.casefold()}
    for item in presets:
        if (
            item.family == family
            and item is not existing
            and (item.name.casefold() in identities or item.id.casefold() in identities)
        ):
            raise ValueError("预设名称或 ID 与现有预设冲突")
    updated = list(raw)
    entry = {"__template_key": family, **asdict(preset), "id": preset_id}
    # Numeric config controls turn blanks into zero, which is a valid seed and rescale.
    for key in ("steps", "scale", "cfg_rescale", "seed", "sampler", "noise_schedule"):
        entry[key] = "" if entry[key] is None else str(entry[key])
    if existing:
        # Legacy entries may be strings or skipped placeholders, so indexes can differ.
        indexes = (i for i, value in enumerate(raw) if parse_presets([value]))
        index = next(i for i, item in zip(indexes, presets) if item is existing)
        if delete:
            updated.pop(index)
        else:
            if isinstance(raw[index], dict):
                entry = {**raw[index], **entry}
                if not preset.artist_prompt:
                    entry.pop("prompt", None)
                    entry.pop("artist", None)
            updated[index] = entry
    else:
        updated.append(entry)

    changes = {"presets": updated}
    references = set()
    if existing and (delete or existing.name != preset.name):
        references = {existing.name.casefold(), existing.id.casefold()}
        for key in (f"default_preset_{family}", f"llm_preset_{family}"):
            if str(config.get(key, "")).strip().casefold() in references:
                changes[key] = "" if delete else preset_id
    old_values = {key: config[key] for key in changes if key in config}
    # Keep session changes uncommitted until AstrBot has saved the configuration.
    with store.connect() if references else nullcontext() as db:
        if db is not None:
            # SQLite's built-in lower() does not case-fold non-ASCII preset names.
            db.create_function(
                "matches_preset", 1, lambda value: str(value or "").strip().casefold() in references
            )
            path = f"$.presets.{family}"
            where = " WHERE key LIKE 'session:%' AND matches_preset(json_extract(value, ?))"
            if delete:
                db.execute("UPDATE state SET value=json_remove(value, ?)" + where, (path, path))
            else:
                db.execute(
                    "UPDATE state SET value=json_set(value, ?, ?)" + where, (path, preset_id, path)
                )
        config.update(changes)
        try:
            save()
        except Exception:
            for key in changes:
                if key not in old_values:
                    config.pop(key, None)
            config.update(old_values)
            raise
    return preset_id


def preset_lines(presets: list[Preset]) -> list[str]:
    return [
        f"{preset.name} [{preset.family}] - {preset.description or '无说明'}" for preset in presets
    ]


def compose_prompt(preset: Preset | None, prompt: str) -> str:
    pieces = []
    if preset and preset.artist_prompt:
        pieces.append(preset.artist_prompt)
    if prompt.strip():
        pieces.append(prompt.strip())
    return ", ".join(piece for piece in pieces if piece)


__all__ = [
    "Preset",
    "compose_prompt",
    "model_family",
    "normalize_model",
    "parse_presets",
    "preset_lines",
    "find_preset",
    "manage_preset",
    "save_preset",
    "PRESET_HELP",
]
