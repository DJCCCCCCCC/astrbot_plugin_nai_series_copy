"""Discover generation options and store reusable character prompts."""

import hashlib
import json
import re

from .commands import SIZE_PRESETS
from .models import REFERENCE_TYPE_LABELS, reference_strength_max, reference_types

CATALOG_PAGE_SIZE = 20


def _owner(event) -> str:
    """Resolve a personal character library owner independently of the conversation.

    Args:
        event: AstrBot message event providing the authenticated platform identity.

    Returns:
        A stable hash for the sender on the current platform.

    Raises:
        ValueError: The platform or sender identity is missing.
    """
    platform, sender = event.get_platform_name(), event.get_sender_id()
    if not platform or not sender:
        raise ValueError("无法确认当前用户身份")
    identity = json.dumps([str(platform), str(sender)], ensure_ascii=False)
    return hashlib.sha256(identity.encode()).hexdigest()


def _shared_roles(plugin) -> dict[str, list[dict]]:
    """Index configured roles by normalized ID while retaining duplicate entries.

    Args:
        plugin: NAI plugin holding the current character reference settings.

    Returns:
        Configured role entries grouped by case-insensitive ID.
    """
    roles = plugin.config.get("character_references")
    by_id = {}
    for role in roles if isinstance(roles, list) else ():
        if isinstance(role, dict):
            role_id = str(role.get("id") or "").strip()
            if role_id:
                by_id.setdefault(role_id.casefold(), []).append({**role, "id": role_id})
    return by_id


def list_options(plugin, event, family: str, query: str = "", page: int = 1) -> str:
    """Return a page of generation choices without revealing saved character prompts.

    Args:
        plugin: NAI plugin providing configuration and persistent storage.
        event: Message event identifying the sender and personal roles.
        family: Model family, either nai4 or nai5.
        query: Optional case-insensitive search for a preset name or role or preset ID.
        page: One-based page number for the preset and character results.

    Returns:
        JSON describing the selected model and its available choices.

    Raises:
        ValueError: The model family, query, page, or sender identity is invalid.
    """
    if family not in ("nai4", "nai5"):
        raise ValueError("请选择 nai4 或 nai5")
    if not isinstance(query, str) or len(query) > 100 or type(page) is not int or page < 1:
        raise ValueError("搜索词最多 100 字符，页码从 1 开始")
    model = plugin._model(family)
    search = query.strip().casefold()
    presets = [
        {"id": preset.id, "name": preset.name}
        for preset in plugin._load_presets()
        if preset.family == family
        and (search in preset.id.casefold() or search in preset.name.casefold())
    ]
    shared = _shared_roles(plugin)
    characters = [
        {"id": roles[0]["id"], "scope": "shared"}
        for key, roles in shared.items()
        if search in key
        and len(roles) == 1
        and isinstance(roles[0].get("prompt"), str)
        and 1 <= len(roles[0]["prompt"].strip()) <= 2000
    ]
    with plugin.store.connect() as db:
        characters.extend(
            {"id": role_id, "scope": "personal"}
            for role_key, role_id in db.execute(
                "SELECT role_key, role_id FROM personal_characters WHERE owner=?", (_owner(event),)
            )
            if search in role_key and role_key not in shared
        )
    characters.sort(key=lambda role: role["id"].casefold())
    offset = (page - 1) * CATALOG_PAGE_SIZE
    end = offset + CATALOG_PAGE_SIZE
    return json.dumps(
        {
            "family": family,
            "model": model,
            "presets": presets[offset:end],
            "characters": characters[offset:end],
            "sizes": [
                {"id": f"{width}x{height}", "name": name, "width": width, "height": height}
                for name, (width, height) in SIZE_PRESETS.items()
            ],
            "precise_reference_types": [
                REFERENCE_TYPE_LABELS[kind] for kind in reference_types(model)
            ],
            "precise_reference_strength_max": reference_strength_max(model),
            "page": page,
            "next_page": page + 1 if max(len(presets), len(characters)) > end else None,
        },
        ensure_ascii=False,
    )


def save_character(plugin, event, role_id: str, description: str, scope: str = "personal") -> str:
    """Create a personal or administrator-approved shared character reference.

    Args:
        plugin: NAI plugin providing configuration and persistent storage.
        event: Message event identifying the sender and their permissions.
        role_id: New character ID, such as ``月影`` or ``moon-shadow``.
        description: Visual character description sent as an independent character prompt.
        scope: ``personal`` for the sender, or ``shared`` for an administrator.

    Returns:
        A short status confirming creation or an identical existing record.

    Raises:
        ValueError: The input is invalid, the sender lacks permission, or the ID conflicts.
    """
    if not isinstance(role_id, str) or not re.fullmatch(r"[\w.-]{1,64}", role_id.strip()):
        raise ValueError("角色 ID 应为 1–64 个文字、数字、下划线、点或连字符")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 2000:
        raise ValueError("角色描述应为 1–2000 字符")
    if scope not in ("personal", "shared"):
        raise ValueError("角色保存范围必须为 personal 或 shared")
    if scope == "shared" and not event.is_admin():
        raise ValueError("只有管理员可以创建共享角色")
    role_id, description = role_id.strip(), description.strip()
    role_key = role_id.casefold()
    owner = _owner(event)
    with plugin.store.connect() as db:
        # Serialize new private and shared IDs so neither can shadow the other.
        db.execute("BEGIN IMMEDIATE")
        existing = _shared_roles(plugin).get(role_key, [])
        if existing:
            if (
                scope == "shared"
                and len(existing) == 1
                and existing[0].get("prompt") == description
            ):
                return f"共享角色 {existing[0]['id']} 已存在，可以直接使用。"
            raise ValueError(f"角色 ID {role_id} 已被共享角色使用，请换一个 ID")
        if scope == "personal":
            db.execute(
                "INSERT INTO personal_characters (role_key, owner, role_id, prompt) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (role_key, owner) DO NOTHING",
                (role_key, owner, role_id, description),
            )
            saved_id, saved_prompt = db.execute(
                "SELECT role_id, prompt FROM personal_characters WHERE role_key=? AND owner=?",
                (role_key, owner),
            ).fetchone()
            if saved_prompt != description:
                raise ValueError(f"个人角色 ID {role_id} 已存在，请换一个 ID")
            return f"个人角色 {saved_id} 已保存。"
        if db.execute(
            "SELECT 1 FROM personal_characters WHERE role_key=? LIMIT 1", (role_key,)
        ).fetchone():
            raise ValueError(f"角色 ID {role_id} 已被使用，请换一个 ID")
        key = "character_references"
        had_settings = key in plugin.config
        settings = plugin.config.get(key)
        if had_settings and not isinstance(settings, list):
            raise ValueError("共享角色参考库配置无效，请在插件设置中修复")
        save_config = getattr(plugin.config, "save_config", None)
        if not callable(save_config):
            raise ValueError("当前配置不支持保存共享角色")
        plugin.config[key] = [
            *(settings or []),
            {"__template_key": "character", "id": role_id, "prompt": description},
        ]
        try:
            save_config()
        except Exception as exc:
            if had_settings:
                plugin.config[key] = settings
            else:
                plugin.config.pop(key, None)
            raise ValueError("共享角色配置保存失败") from exc
    return f"共享角色 {role_id} 已保存。"


def character_prompt(plugin, event, role_id: str) -> str:
    """Look up a shared or current-sender character by a case-insensitive ID.

    Args:
        plugin: NAI plugin providing configuration and persistent storage.
        event: Message event identifying the sender and their personal roles.
        role_id: Configured or previously saved character ID.

    Returns:
        The character's independent generation prompt.

    Raises:
        ValueError: The ID does not resolve to exactly one valid, visible role.
    """
    if not isinstance(role_id, str) or not role_id.strip():
        raise ValueError("请指定角色文本参考 ID")
    role_id = role_id.strip()
    role_key = role_id.casefold()
    shared = _shared_roles(plugin).get(role_key, [])
    if len(shared) > 1:
        raise ValueError(f"角色文本参考库中有重复的 ID：{role_id}")
    if shared:
        prompt = shared[0].get("prompt")
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 2000:
            raise ValueError(f"角色 {role_id} 的描述应为 1–2000 字符")
        return prompt.strip()
    with plugin.store.connect() as db:
        role = db.execute(
            "SELECT prompt FROM personal_characters WHERE role_key=? AND owner=?",
            (role_key, _owner(event)),
        ).fetchone()
        if role:
            return role[0]
    raise ValueError(
        f"角色文本参考库中没有此 ID：{role_id}。临时短描述请用 --角色1 描述，图片精准参考请用 --ref 角色 [序号]"
    )
