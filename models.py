"""Domain models and normalization helpers for the Nai series plugin."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

GENERATION_SIZE_STEP = 64
GENERATION_MAX_SIDE = 2048
GENERATION_MAX_PIXELS = 2097152
# Independent character prompts per image, separate from the batch size.
CHARACTER_LIMITS = {"nai4": 6, "nai5": 22}
MAX_CHARACTERS = max(CHARACTER_LIMITS.values())
GENERATION_DEFAULTS = {
    "steps": 28,
    "scale": 5.0,
    "cfg_rescale": 0.0,
    "sampler": "k_euler_ancestral",
    "noise_schedule": "karras",
    "seed": None,
    "sm": False,
    "sm_dyn": False,
}

MODEL_ALIASES = {
    "nai4": "nai-diffusion-4-5-full",
    "nai45": "nai-diffusion-4-5-full",
    "4": "nai-diffusion-4-5-full",
    "4.5": "nai-diffusion-4-5-full",
    "nai5": "nai-diffusion-5-full",
    "5": "nai-diffusion-5-full",
    "curated": "nai-diffusion-4-5-curated",
    "nai4-curated": "nai-diffusion-4-5-curated",
    "nai5-curated": "nai-diffusion-5-curated",
}
REFERENCE_TYPE_LABELS = {
    "costume": "服装",
    "character": "角色",
    "style": "风格",
    "character&style": "角色＋风格",
}
REFERENCE_TYPE_ALIASES = {
    **{label: code for code, label in REFERENCE_TYPE_LABELS.items()},
    "人物": "character",
    "画风": "style",
    "角色和画风": "character&style",
    "角色和风格": "character&style",
    "角色＋画风": "character&style",
}


def normalize_model(value: str | None, default: str = "nai-diffusion-4-5-full") -> str:
    """Resolve friendly aliases while preserving explicit provider model IDs."""
    raw = (value or default).strip().lower()
    return MODEL_ALIASES.get(raw, raw or default)


def model_family(model: str) -> str:
    normalized = normalize_model(model)
    if normalized.startswith("nai-diffusion-5-"):
        return "nai5"
    if normalized.startswith("nai-diffusion-4-"):
        return "nai4"
    return re.sub(r"[^a-z0-9]+", "_", normalized).strip("_") or "custom"


def reference_types(model: str) -> tuple[str, ...]:
    """Return supported precise-reference types for a model.

    Args:
        model: Model identifier or alias.

    Returns:
        Supported reference types, or an empty tuple for an unsupported model.
    """
    normalized = normalize_model(model)
    if normalized == "nai-diffusion-5-full-cr":
        return ("character",)
    if normalized in {"nai-diffusion-5-full", "nai-diffusion-5-curated"}:
        return ("costume", "character", "style", "character&style")
    if normalized in {"nai-diffusion-4-5-full", "nai-diffusion-4-5-curated"}:
        return ("character", "style", "character&style")
    return ()


def reference_strength_max(model: str) -> float:
    """Return the model's maximum precise-reference strength.

    Args:
        model: Model identifier or alias.

    Returns:
        Maximum strength, or zero for an unsupported model.
    """
    if not reference_types(model):
        return 0.0
    return 5.0 if model_family(model) == "nai5" else 1.0


def generation_parameters(values: dict) -> dict:
    """Parse optional sampling overrides from settings, chat or the canvas.

    Args:
        values: Input fields, including any unrelated preset or command fields.

    Returns:
        Typed overrides without blank fields. Zero and false remain explicit.

    Raises:
        ValueError: A field is invalid or outside the accepted range.
    """
    result = {}
    for key in GENERATION_DEFAULTS:
        value = values.get(key)
        if isinstance(value, str):
            value = value.strip()
        if value is None or value == "":
            continue
        if key in ("steps", "seed"):
            low, high, label = (1, 28, "步数") if key == "steps" else (0, 2**32 - 1, "种子")
            if not re.fullmatch(r"[0-9]{1,10}", str(value)) or not low <= int(value) <= high:
                raise ValueError(f"{label}必须是 {low}-{high} 的整数")
            value = int(value)
        elif key in ("scale", "cfg_rescale"):
            low, label = (1, "CFG") if key == "scale" else (0, "CFG Rescale")
            try:
                if isinstance(value, bool):
                    raise ValueError
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{label} 必须是有效数字") from None
            if not low <= value <= 20:
                raise ValueError(f"{label} 必须在 {low}-20 之间")
        elif key in ("sampler", "noise_schedule"):
            if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value):
                raise ValueError("采样器或噪声调度无效")
        elif not isinstance(value, bool):
            raise ValueError("SMEA 和动态 SMEA 必须是开关值")
        result[key] = value
    if result.get("sm_dyn"):
        result["sm"] = True
    elif result.get("sm") is False:
        result["sm_dyn"] = False
    return result


@dataclass(frozen=True)
class Preset:
    id: str
    name: str
    model: str
    artist_prompt: str
    negative_prompt: str | None = None
    preview_prompt: str = "solo, 1girl, portrait, looking at viewer"
    preview_size: str = "832x1216"
    description: str = ""
    steps: int | str | None = None
    scale: float | str | None = None
    cfg_rescale: float | str | None = None
    sampler: str | None = None
    noise_schedule: str | None = None
    seed: int | str | None = None
    sm: bool = False
    sm_dyn: bool = False

    @property
    def parameters(self) -> dict:
        """Return the sampling overrides for this preset.

        Returns:
            The fields to apply on top of model defaults.
        """
        return {
            key: getattr(self, key) for key in GENERATION_DEFAULTS if getattr(self, key) is not None
        }

    @property
    def family(self) -> str:
        return model_family(self.model)


def character_position(value: str | tuple | list) -> tuple[float, float]:
    """Validate a normalized character center from chat, translation or a saved job.

    Args:
        value: An x,y string or a pair of JSON numbers.

    Returns:
        The coordinate pair in the original model-independent canvas.

    Raises:
        ValueError: Either coordinate is missing, nonnumeric or outside the unit square.
    """
    message = "角色坐标应为两个 0–1 的数字，例如 0.25,0.5"
    if isinstance(value, str):
        value = value.strip()
        if (value[:1], value[-1:]) in (("(", ")"), ("[", "]"), ("（", "）")):
            value = value[1:-1]
        parts = re.split("[,，]", value)
        if len(parts) != 2 or not all(
            re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", part.strip()) for part in parts
        ):
            raise ValueError(message)
        value = tuple(float(part) for part in parts)
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(n) not in (float, int) or not 0 <= n <= 1 for n in value)
    ):
        raise ValueError(message)
    return float(value[0]), float(value[1])


@dataclass(frozen=True)
class GenerationRequest:
    model: str
    prompt: str
    negative_prompt: str
    width: int = 832
    height: int = 1216
    steps: int = 28
    scale: float = 5.0
    sampler: str = "k_euler_ancestral"
    noise_schedule: str = "karras"
    cfg_rescale: float = 0.0
    quality: bool = True
    action: str = "generate"
    reference_id: str = ""
    image: str = field(default="", repr=False)
    strength: float = 0.6
    noise: float = 0.1
    precise_reference_type: str = ""
    precise_reference_strength: float = 1.0
    precise_reference_id: str = ""
    precise_reference_image: str = field(default="", repr=False)
    request_mode: str = ""
    character_prompts: tuple[str, ...] = ()
    seed: int | None = None
    sm: bool = False
    sm_dyn: bool = False
    character_negative_prompts: tuple[str, ...] = ()
    character_positions: tuple[tuple[float, float] | None, ...] = ()

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,120}", self.model):
            raise ValueError("模型名格式无效")
        if not self.prompt.strip() or len(self.prompt) > 16000:
            raise ValueError("提示词应为 1-16000 字符")
        if any(
            v < GENERATION_SIZE_STEP or v > GENERATION_MAX_SIDE or v % GENERATION_SIZE_STEP
            for v in (self.width, self.height)
        ):
            raise ValueError("宽高必须是 64-2048 范围内的 64 倍数")
        if self.width * self.height > GENERATION_MAX_PIXELS:
            raise ValueError("图片面积不得超过 2097152 像素")
        if type(self.steps) is not int or not 1 <= self.steps <= 28:
            raise ValueError("步数必须是 1-28 的整数")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("种子必须是整数")
        parameters = generation_parameters(vars(self))
        if GENERATION_DEFAULTS.keys() - parameters.keys() - {"seed"}:
            raise ValueError("生图参数不能为空")
        for key, value in parameters.items():
            object.__setattr__(self, key, value)
        if self.action == "img2img":
            object.__setattr__(self, "sm", False)
            object.__setattr__(self, "sm_dyn", False)
        if self.action not in ("generate", "img2img"):
            raise ValueError("不支持的生成模式")
        if not isinstance(self.character_prompts, (list, tuple)):
            raise ValueError("角色提示词必须是列表")
        count = len(self.character_prompts)
        if count:
            if self.action != "generate" or not reference_types(self.model):
                raise ValueError("角色提示词仅支持 NAI 4.5 或 NAI 5 文生图")
            limit = CHARACTER_LIMITS[model_family(self.model)]
            if count > limit:
                raise ValueError(f"当前模型最多支持 {limit} 个独立角色，已指定 {count} 个")
        if any(
            not isinstance(item, str) or not item.strip() or len(item) > 2000
            for item in self.character_prompts
        ):
            raise ValueError("每个角色的提示词应为 1–2000 字符")
        object.__setattr__(
            self, "character_prompts", tuple(item.strip() for item in self.character_prompts)
        )
        for values in (self.character_negative_prompts, self.character_positions):
            if not isinstance(values, (list, tuple)) or len(values) not in (0, count):
                raise ValueError("角色负面词和坐标必须与角色编号对应")
        if any(
            not isinstance(text, str) or len(text) > 2000
            for text in self.character_negative_prompts
        ):
            raise ValueError("每个角色的负面词最多 2000 字符")
        object.__setattr__(
            self,
            "character_negative_prompts",
            tuple(text.strip() for text in self.character_negative_prompts) or ("",) * count,
        )
        object.__setattr__(
            self,
            "character_positions",
            tuple(
                character_position(pos) if pos is not None else None
                for pos in self.character_positions
            )
            or (None,) * count,
        )
        if self.request_mode not in ("", "openai", "native"):
            raise ValueError("生图接口协议无效")
        if self.reference_id and not re.fullmatch(r"[a-f0-9]{64}", self.reference_id):
            raise ValueError("参考图编号无效")
        if self.action == "img2img" and not (self.reference_id or self.image):
            raise ValueError("图生图需要参考图")
        if self.action == "generate" and (self.reference_id or self.image):
            raise ValueError("文生图不能携带参考图")
        if not isinstance(self.precise_reference_type, str):
            raise ValueError("精准参考类型无效")
        reference_type = re.sub(r"\s*[+＋]\s*", "＋", self.precise_reference_type.strip().lower())
        object.__setattr__(
            self,
            "precise_reference_type",
            REFERENCE_TYPE_ALIASES.get(reference_type, reference_type),
        )
        if self.precise_reference_type:
            choices = reference_types(self.model)
            if not choices:
                raise ValueError("精准参考仅支持 NAI 4.5 或 NAI 5 Full 和 Curated")
            if self.precise_reference_type not in choices:
                if self.precise_reference_type == "costume" and model_family(self.model) == "nai4":
                    raise ValueError("服装精准参考仅支持 NAI 5")
                labels = "、".join(REFERENCE_TYPE_LABELS[choice] for choice in choices)
                raise ValueError(f"当前模型支持的精准参考类型有{labels}")
            if self.request_mode == "openai":
                raise ValueError("精准参考需要切换到 NovelAI 原生模式")
            if self.action != "generate":
                raise ValueError("精准参考不能和图生图同时使用")
            if self.precise_reference_id and not re.fullmatch(
                r"[a-f0-9]{64}", self.precise_reference_id
            ):
                raise ValueError("精准参考图编号无效")
            if not (self.precise_reference_id or self.precise_reference_image):
                raise ValueError("精准参考需要一张图片")
            if (
                isinstance(self.precise_reference_strength, bool)
                or not isinstance(self.precise_reference_strength, (float, int))
                or not 0 <= self.precise_reference_strength <= reference_strength_max(self.model)
            ):
                raise ValueError(
                    f"精准参考强度必须在 0–{reference_strength_max(self.model):g} 之间"
                )
        elif self.precise_reference_id or self.precise_reference_image:
            raise ValueError("请选择精准参考类型")
        if any(
            isinstance(v, bool)
            or not isinstance(v, (float, int))
            or not math.isfinite(v)
            or not 0 <= v <= 1
            for v in (self.strength, self.noise)
        ):
            raise ValueError("strength/noise 必须在 0-1 之间")

    @property
    def has_character_options(self) -> bool:
        """Check whether this request needs native per-character controls.

        Returns:
            True if any role has a negative prompt or a specified center.
        """
        return any(self.character_negative_prompts) or any(self.character_positions)

    @property
    def size(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass
class SessionState:
    model: str = "nai-diffusion-4-5-full"
    presets: dict[str, str] = field(default_factory=dict)
    last_request: dict[str, Any] | None = None


def _as_dict(item: Any) -> dict[str, Any] | None:
    if isinstance(item, dict):
        return item
    if isinstance(item, str):
        raw = item.strip()
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            if ":" in raw:
                name, prompt = raw.split(":", 1)
                return {"name": name.strip(), "artist_prompt": prompt.strip()}
    return None


def parse_presets(value: Any) -> list[Preset]:
    """Accept JSON text, list objects, or legacy name:prompt entries."""
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else []
        except json.JSONDecodeError as exc:
            raise ValueError("预设 JSON 无效") from exc
    if not isinstance(value, list):
        raise ValueError("预设必须是列表")
    result: list[Preset] = []
    for index, raw_item in enumerate(value):
        item = _as_dict(raw_item)
        if not item:
            continue
        name = str(item.get("name") or item.get("id") or f"preset-{index + 1}").strip()
        preset_id = str(item.get("id") or name).strip()
        artist = str(
            item.get("artist_prompt") or item.get("prompt") or item.get("artist") or ""
        ).strip()
        if not name:
            raise ValueError("预设名称不能为空")
        try:
            overrides = generation_parameters(item)
        except ValueError:
            # Keep malformed settings editable without disabling unrelated presets.
            # The selected preset is validated again before any request is queued.
            overrides = {
                key: item[key] for key in GENERATION_DEFAULTS if item.get(key) not in (None, "")
            }
        result.append(
            Preset(
                id=preset_id,
                name=name,
                model=normalize_model(str(item.get("model") or item.get("model_name") or "nai4")),
                artist_prompt=artist,
                negative_prompt=str(item["negative_prompt"]).strip()
                if item.get("negative_prompt") is not None
                else None,
                preview_prompt=str(
                    item.get("preview_prompt") or "solo, 1girl, portrait, looking at viewer"
                ).strip(),
                preview_size=str(item.get("preview_size") or "832x1216").strip(),
                description=str(item.get("description") or "").strip(),
                **overrides,
            )
        )
    identities = [(p.family, p.id.casefold()) for p in result]
    names = [(p.family, p.name.casefold()) for p in result]
    if len(set(identities)) != len(identities) or len(set(names)) != len(names):
        raise ValueError("同一模型族内预设名称和 ID 不得重复")
    return result


def find_preset(presets: list[Preset], query: str, model: str | None = None) -> Preset | None:
    needle = query.strip().casefold()
    candidates = [p for p in presets if model is None or p.family == model_family(model)]
    matches = [p for p in candidates if p.id.casefold() == needle or p.name.casefold() == needle]
    if len(matches) > 1:
        raise ValueError("预设重名, 请指定 nai4 或 nai5")
    return matches[0] if matches else None
