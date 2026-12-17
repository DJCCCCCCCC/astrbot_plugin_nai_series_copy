"""Parse only explicit trailing flags; keep NAI weight syntax untouched."""

import re

from .models import MAX_CHARACTERS, character_position

SIZE_PRESETS = {
    "竖图": (832, 1216),
    "横图": (1216, 832),
    "方图": (1024, 1024),
    "小方图": (640, 640),
    "小竖图": (512, 768),
    "长竖图": (768, 1280),
    "长横图": (1280, 768),
    "大竖图": (1024, 1536),
    "大横图": (1536, 1024),
}


def generation_args(text):
    """Separate the scene from options and resolve the character argument syntax.

    Args:
        text: Command arguments after the generation command.

    Returns:
        The scene and flags, with either a library ID or ordered inline prompts.

    Raises:
        ValueError: An option is invalid, ambiguous or missing its value.
    """
    flags = {}
    pattern = (
        r"(?:^|\s)--(raw|图改|img2img|preset|model|size|steps|scale|count|"
        r"strength|noise|image|route|ref|ref-strength|参考|角色(?:ID|\d+)?|"
        r"负面\d+|坐标\d+|服装|生站|伪装|还原|反推)(?=\s|$)"
    )
    matches = list(re.finditer(pattern, text))
    if not matches:
        return text.strip(), flags
    prompt = text[: matches[0].start()].strip()
    for index, match in enumerate(matches):
        value = text[
            match.end() : matches[index + 1].start() if index + 1 < len(matches) else len(text)
        ].strip()
        name = match.group(1)
        key = "img2img" if name == "图改" else name
        if key == "服装":
            raise ValueError("服装精准参考请使用 --ref 服装 序号，例如 --ref 服装 2")
        if key in flags:
            raise ValueError(f"重复参数 --{name}")
        if key in ("raw", "img2img", "伪装", "还原", "反推"):
            if value:
                raise ValueError(f"--{name} 不接受参数, 请把描述放在选项前")
            flags[key] = True
        else:
            is_role = key.startswith("角色")
            if is_role and (value[:1], value[-1:]) in (('"', '"'), ("“", "”")):
                value = value[1:-1].strip()
            if not value:
                raise ValueError(f"--{key} 缺少值")
            flags[key] = value if is_role else value.strip('"')
    role_keys = [key for key in flags if key.startswith("角色")]
    if "角色" in flags or "角色ID" in flags:
        if len(role_keys) != 1:
            raise ValueError("请单独使用 --角色 或 --角色ID，多人请从 --角色1 开始编号")
        if "角色ID" in flags:
            flags["角色"] = flags.pop("角色ID")
        elif len(flags["角色"]) > 10:
            flags["character_prompts"] = (flags.pop("角色"),)
    elif role_keys:
        if len(role_keys) > MAX_CHARACTERS:
            raise ValueError(f"临时角色最多 {MAX_CHARACTERS} 个")
        expected = [f"角色{i}" for i in range(1, len(role_keys) + 1)]
        if any(key not in flags for key in expected):
            raise ValueError("临时角色请从 --角色1 开始连续编号")
        flags["character_prompts"] = tuple(flags.pop(key) for key in expected)
    count = 1 if "角色" in flags else len(flags.get("character_prompts", ()))
    indices = {str(i + 1): i for i in range(count)}
    for key in list(flags):
        if key.startswith(("负面", "坐标")):
            if key[2:] not in indices:
                raise ValueError(f"--{key} 缺少对应角色，请先用 --角色 或 --角色1 等指定角色")
            index = indices[key[2:]]
            value = flags.pop(key)
            if key.startswith("负面"):
                flags.setdefault("character_negative_prompts", [""] * count)[index] = value
            else:
                flags.setdefault("character_positions", [None] * count)[index] = character_position(
                    value
                )
    if "ref" in flags:
        parts = re.sub(r"\s*([+＋])\s*", r"\1", flags["ref"]).split()
        if not parts or len(parts) > 2:
            raise ValueError("精准参考格式为 --ref 类型 [图片序号]")
        flags["ref"] = parts[0]
        if len(parts) == 2:
            if not re.fullmatch(r"[1-9][0-9]{0,2}", parts[1]):
                raise ValueError("精准参考图片序号必须是从 1 开始的整数（最多三位）")
            if "image" in flags:
                raise ValueError("--ref 已指定图片序号，请去掉 --image")
            flags["ref_index"] = parts[1]
    if "生站" in flags:
        if not flags["生站"].strip():
            raise ValueError("--生站 缺少生图站 ID")
        if "route" in flags:
            raise ValueError("--生站 和 --route 只能选一个")
    return prompt, flags


def resolve_size(value):
    if value in SIZE_PRESETS:
        return SIZE_PRESETS[value]
    match = re.fullmatch(r"(\d+)[xX×](\d+)", value.strip())
    if not match:
        raise ValueError("尺寸请用 竖图/横图/方图 或 832x1216")
    return int(match[1]), int(match[2])
