"""Nai series commands and silent, durable background image tools."""

import asyncio
import base64
import hashlib
import json
import math
import re
import sqlite3
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.message_components import At, File, Image, Node, Plain, Reply
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.web import error_response, file_response, json_response
from astrbot.api.web import request as web_request
from astrbot.core.message.message_event_result import ResultContentType
from astrbot.core.platform.astrbot_message import MessageMember
from astrbot.core.platform.message_session import MessageSession
from astrbot.core.platform.message_type import MessageType
from astrbot.core.star.filter.command import GreedyStr
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path
from PIL import Image as PILImage
from starlette.responses import Response

from .apng import APNG_COVER_LIMIT, encode_apng, normalize_apng_cover, restore_apng
from .background import ACTIVE, LABELS, BackgroundQueue
from .commands import generation_args, resolve_size
from .gallery import library_page, render_gallery, save_preview, thumbnail
from .llm_library import character_prompt, list_options, save_character
from .models import (
    CHARACTER_LIMITS,
    GENERATION_DEFAULTS,
    MAX_CHARACTERS,
    GenerationRequest,
    Preset,
    SessionState,
    find_preset,
    generation_parameters,
    model_family,
    normalize_model,
    parse_presets,
    reference_strength_max,
    reference_types,
)
from .nai_metadata import read_nai_metadata
from .presets import PRESET_HELP, manage_preset, save_preset
from .providers import GenerationError, ProviderRouter
from .references import (
    collect_images,
    inspect_precise_reference,
    nearest_img2img_size,
    normalize_image,
    qq_avatar_prompt,
    resolve_apng_attachment,
    resolve_image,
    resolve_image_attachment,
    resolve_qq_avatars,
    vision_reference_size,
)
from .storage import APNG_COVER_KEY, VISIBLE_JOBS, Store
from .tools import make_tools
from .translator import CharacterCaption, PromptTranslator, has_chinese, split_translated_prompt

NAI_TOOLS = tuple(
    f"{family}_{mode}_image" for family in ("nai4", "nai5") for mode in ("generate", "edit")
)
NAI_LIBRARY_TOOLS = ("nai_list_options", "nai_save_character")
TEMPLATE_DIR = Path(__file__).parent / "templates"
TRANSLATION_IMAGE_THRESHOLD = 300
CANVAS_REFERENCE_LIMIT = 8 * 1024 * 1024
APNG_DEFAULT_KEY = "apng_default_enabled"


class BatchCommandWakeFilter(filter.CustomFilter):
    def filter(self, event, cfg):
        return bool(event.is_at_or_wake_command)


class NaiSeriesPlugin(Star):
    def __init__(self, context: Context, config: dict):
        super().__init__(context)
        self.config = config
        self.store = Store(StarTools.get_data_dir("astrbot_plugin_nai_series"))
        self.router = ProviderRouter(config)
        self.translator = PromptTranslator(config)
        selected = self.store.get("routing_preferences", {})
        if selected.get("translator") in self.translator.models:
            self.translator.next_index = self.translator.models.index(selected["translator"])
        for index, provider in enumerate(self.router.providers):
            if provider.name == selected.get("image"):
                self.router.next_index = index
        self.queue = BackgroundQueue(self.store, config, self._process_job, self._completed)
        context.register_web_api(
            "/astrbot_plugin_nai_series/canvas/options",
            self.canvas_options,
            ["GET"],
            "Get canvas options",
        )
        context.register_web_api(
            "/astrbot_plugin_nai_series/canvas/generate",
            self.canvas_generate,
            ["POST"],
            "Generate an image",
        )
        context.register_web_api(
            "/astrbot_plugin_nai_series/canvas/task/<task_id>",
            self.canvas_task,
            ["GET"],
            "Get an image task",
        )
        context.register_web_api(
            "/astrbot_plugin_nai_series/library", self.library, ["GET"], "Get library data"
        )
        context.register_web_api(
            "/astrbot_plugin_nai_series/library/image",
            self.library_image,
            ["GET"],
            "Get a library thumbnail, preview or original file",
        )
        context.register_web_api(
            "/astrbot_plugin_nai_series/library/presets/save",
            self.save_library_preset,
            ["POST"],
            "Save preset",
        )
        context.register_web_api(
            "/astrbot_plugin_nai_series/apng/cover",
            self.apng_cover,
            ["GET", "POST"],
            "Manage the APNG cover image",
        )
        self._tool_names = []
        changed = False
        if config.get(APNG_DEFAULT_KEY) is None:
            # A null schema default distinguishes an upgrade from an explicit off setting.
            _, config[APNG_DEFAULT_KEY] = self.store.apng_settings()
            changed = True
        if self.translator.migrated_models is not None:
            config["translator_models"] = self.translator.migrated_models
            changed = True
        if self.router.migrated_endpoints:
            config["image_endpoints"] = self.router.migrated_endpoints
            changed = True
        if config.get("image_endpoints"):
            for name in ("primary", "secondary", "third"):
                for field, empty in (
                    ("base_url", ""),
                    ("api_key", ""),
                    ("precise_reference", False),
                ):
                    key = f"{name}_{field}"
                    if config.get(key):
                        config[key] = empty
                        changed = True
        for preset in config.get("presets", []):
            if isinstance(preset, dict) and not preset.get("id"):
                preset["id"] = uuid.uuid4().hex
                changed = True
        for family in ("nai4", "nai5"):
            key = f"llm_preset_{family}"
            name = str(config.get(key, "")).strip()
            if name and name not in ("none", "无"):
                preset = find_preset(self._load_presets(), name, family)
                if preset and config[key] != preset.id:
                    config[key] = preset.id
                    changed = True
        if changed and callable(getattr(config, "save_config", None)):
            config.save_config()
        self._load_presets()
        if config.get("enable_llm_tool", False):
            try:
                self._llm_preset(self._llm_family())
            except ValueError as exc:
                logger.warning("[NaiSeries] %s", exc)
            tools = make_tools(self)
            self.context.add_llm_tools(*tools)
            self._tool_names = [tool.name for tool in tools]

    async def terminate(self):
        await self.queue.close()
        for name in self._tool_names:
            self.context.provider_manager.llm_tools.remove_func(name)

    async def initialize(self):
        manager = getattr(self.context, "platform_manager", None)
        if manager and getattr(manager, "platform_insts", []):
            self.queue.start()

    @filter.on_astrbot_loaded()
    async def on_loaded(self):
        self.queue.start()

    @property
    def pending(self):
        return sum(job["state"] in ACTIVE for job in self.store.jobs())

    @filter.on_llm_request()
    async def silence_tool_status(self, event: AstrMessageEvent, req):
        if event.get_extra("_nai_completion", False):
            if req.func_tool:
                for name in (*NAI_TOOLS, *NAI_LIBRARY_TOOLS):
                    req.func_tool.remove_tool(name)
            return
        recent = self.store.jobs(self._key(event), limit=4, origin="tool")
        facts = [
            f"{j['request']['model']}: {j['state']}, 原描述 {j.get('original_prompt', '')[:500]}, "
            f"实际提示词 {j['request']['prompt'][:700]}"
            for j in recent
            if j.get("state") in {"delivered", "generated", "sending", "send_unknown", "failed"}
        ]
        if facts:
            req.system_prompt = (req.system_prompt or "") + (
                "\n你最近为当前用户处理的生图记录(以任务状态为准, 不要声称看到了图像细节):\n"
                + "\n".join(facts)
            )
        if not self.config.get("enable_llm_tool", False):
            return
        req.system_prompt = (
            (req.system_prompt or "")
            + f"\n用户要求 NAI 生图时使用 {self._llm_family()} 的生图工具。需要选择预设或角色时，"
            "可先调用 nai_list_options 查询。用户让你设计、保存角色时，可自行编写外观描述并调用 "
            "nai_save_character。先等保存成功，再用返回的角色 ID 生图。只要求管理角色时直接答复。"
            "按本次要求选择尺寸和参考方式，未指定的预设用聊天默认值。每个生图请求只提交一次。"
        )
        if event.get_extra("_nai_send_guard"):
            return
        original_send = event.send

        async def guarded_send(message):
            if getattr(message, "type", None) == "tool_call":
                content = str(getattr(message, "chain", ""))
                if any(name in content for name in (*NAI_TOOLS, *NAI_LIBRARY_TOOLS)):
                    return
            if event.get_extra("_nai_silent"):
                message.chain = [part for part in message.chain if not isinstance(part, Plain)]
                if not message.chain:
                    return
            return await original_send(message)

        # Guard only this event, leaving other tools and all platform APIs untouched.
        event.send = guarded_send
        event.set_extra("_nai_original_send", original_send)
        event.set_extra("_nai_send_guard", True)
        original_stream = getattr(event, "send_streaming", None)
        if original_stream:

            async def guarded_stream(generator, use_fallback=False):
                # Do not leak streamed preambles before the model chooses its tool.
                buffered = [chain async for chain in generator]

                async def replay():
                    for chain in buffered:
                        if not event.get_extra("_nai_silent"):
                            yield chain

                return await original_stream(replay(), use_fallback)

            event.send_streaming = guarded_stream

    @filter.on_using_llm_tool()
    async def before_tool(self, event: AstrMessageEvent, tool, tool_args):
        if not event.get_extra("_nai_send_guard"):
            return
        pending = event.get_extra("_nai_preamble", [])
        event.set_extra("_nai_preamble", [])
        if tool.name in NAI_TOOLS:
            event.set_extra("_nai_silent", True)
        elif tool.name in NAI_LIBRARY_TOOLS:
            return
        elif pending:
            await event.get_extra("_nai_original_send")(MessageChain(chain=pending))

    @filter.on_agent_done()
    async def agent_done(self, event: AstrMessageEvent, run_context, resp):
        event.set_extra("_nai_agent_done", True)

    @filter.on_decorating_result()
    async def silence_tool_reply(self, event: AstrMessageEvent):
        if not event.get_extra("_nai_send_guard") and not event.get_extra("_nai_silent"):
            return
        result = event.get_result()
        if not result:
            return
        if event.get_extra("_nai_silent"):
            result.chain = [part for part in result.chain if not isinstance(part, Plain)]
            if not result.chain:
                event.clear_result()
        elif result.result_content_type == ResultContentType.LLM_RESULT:
            pending = event.get_extra("_nai_preamble", [])
            if not event.get_extra("_nai_agent_done"):
                event.set_extra("_nai_preamble", pending + result.chain)
                event.clear_result()
            elif pending:
                result.chain = pending + result.chain
                event.set_extra("_nai_preamble", [])

    def _load_presets(self):
        return parse_presets(self.config.get("presets", []))

    def _key(self, event):
        return (
            "session:"
            + hashlib.sha256(
                f"{event.unified_msg_origin}:{event.get_sender_id()}".encode()
            ).hexdigest()
        )

    def _state(self, event):
        raw = self.store.get(self._key(event), {})
        return SessionState(
            model=raw.get("model", self.config.get("default_model", "nai4")),
            presets=raw.get("presets", {}),
            last_request=raw.get("last_request"),
        )

    def _persist(self, event, state):
        self.store.put(self._key(event), asdict(state))

    def _model(self, value):
        if value in ("nai4", "nai5"):
            model = normalize_model(self.config.get(f"model_{value}", value))
            if model_family(model) != value:
                raise ValueError(f"{value} 配置的模型名不属于该模型族")
            return model
        return normalize_model(value)

    def _preset(self, event, model, explicit=None):
        family = model_family(model)
        state = self._state(event)
        name = (
            explicit
            if explicit is not None
            else state.presets.get(family, self.config.get(f"default_preset_{family}", ""))
        )
        if name in ("", "none", "无"):
            return None
        preset = find_preset(self._load_presets(), str(name), model)
        if preset is None:
            raise ValueError(f"{family} 预设 {name} 已不存在, 请重新选择或 /预设 {family} none")
        return preset

    def _llm_family(self):
        family = str(self.config.get("llm_model", "nai5")).strip()
        if family not in ("nai4", "nai5"):
            raise ValueError("聊天生图模型必须选择 nai4 或 nai5")
        return family

    def _llm_preset(self, family, explicit=None):
        if explicit is not None and not isinstance(explicit, str):
            raise ValueError("预设请填写名称、ID 或 none")
        name = (explicit or "").strip()
        if not name:
            name = str(self.config.get(f"llm_preset_{family}", "")).strip()
            if not name:
                name = str(self.config.get(f"default_preset_{family}", "")).strip()
        if name in ("", "none", "无"):
            return "none"
        presets = self._load_presets()
        preset = find_preset(presets, name, family)
        if preset is None:
            available = ", ".join(p.name for p in presets if p.family == family)[:200] or "无"
            raise ValueError(f"{family} 聊天生图预设 {name[:80]} 不存在. 可用预设: {available}")
        return preset.id

    def _check_image_route(self, site_id: str, *, start_route: str = "", precise: bool = False):
        """Validate a selected image site and its precise reference capability.

        Args:
            site_id: A site explicitly pinned for this request.
            start_route: An optional starting point for automatic routing.
            precise: Whether the request uses precise reference.

        Raises:
            ValueError: The selected site is unavailable or lacks the required capability.
        """
        site_id = site_id.strip().lower()
        route = site_id or start_route.strip().lower()
        if route:
            names = [provider.name for provider in self.router.providers]
            if route not in names:
                raise ValueError("生图站 ID 未配置，可用线路: " + (", ".join(names) or "无"))
        if precise:
            supported = self.router.precise_reference_routes
            if site_id and site_id not in supported:
                raise ValueError(f"生图站 {site_id} 未启用精准参考")
            if not supported:
                raise ValueError("没有启用精准参考的 NovelAI 原生生图站")

    def _request(self, model, translated, preset, flags=None):
        flags = flags or {}
        family = model_family(model)
        width, height = resolve_size(
            str(flags.get("size", self.config.get(f"size_{family}", "竖图")))
        )
        artist = preset.artist_prompt if preset else ""
        negative = (
            preset.negative_prompt
            if preset and preset.negative_prompt is not None
            else str(self.config.get(f"negative_prompt_{family}", ""))
        )
        parameters = {
            key: self.config.get(f"{key}_{family}", default)
            for key, default in GENERATION_DEFAULTS.items()
        }
        if preset:
            try:
                parameters.update(generation_parameters(preset.parameters))
            except ValueError as exc:
                raise ValueError(f"预设「{preset.name}」参数有误，{exc}") from exc
        parameters.update(generation_parameters(flags))
        if "seed" in flags and flags["seed"] is None:
            parameters["seed"] = None
        if any(isinstance(flags.get(key), bool) for key in ("strength", "noise")):
            raise ValueError("strength/noise 必须在 0-1 之间")
        positive = ", ".join(p for p in (artist.strip(), translated.strip()) if p)
        if flags.get("img2img") and not positive:
            # Compatible image endpoints may require a nonempty prompt.
            positive = "image"
        return GenerationRequest(
            model=model,
            prompt=positive,
            negative_prompt=negative,
            width=width,
            height=height,
            **parameters,
            quality=False,
            action="img2img" if flags.get("img2img") else "generate",
            reference_id=flags.get("reference_id", ""),
            strength=float(flags.get("strength", 0.6)),
            noise=float(flags.get("noise", 0.1)),
            precise_reference_type=flags.get("ref", ""),
            precise_reference_strength=float(flags.get("ref-strength", 1.0)),
            precise_reference_id=flags.get("precise_reference_id", ""),
            character_prompts=flags.get("character_prompts", ()),
            character_negative_prompts=flags.get("character_negative_prompts", ()),
            character_positions=flags.get("character_positions", ()),
        )

    async def _reference_flags(self, event, model, prompt, flags, describe_reply=False):
        self._check_access(event)
        if "ref-strength" in flags and "ref" not in flags:
            raise ValueError("使用 --ref-strength 时也需要通过 --ref 指定精准参考类型")
        if "ref" in flags or "参考" in flags:
            return await self._explicit_reference_flags(event, model, prompt, flags)
        candidates = None
        if describe_reply and not any(flags.get(key) for key in ("img2img", "strength", "noise")):
            try:
                async with asyncio.timeout(30):
                    quoted = await collect_images(
                        event, strict=True, fetch_current=False, reply_only=True
                    )
            except TimeoutError:
                raise ValueError("引用消息读取超时, 请重新引用") from None
            if quoted:
                if flags.get("raw"):
                    raise ValueError("引用图片需要视觉翻译, 不能同时使用 --raw")
                if not self.translator.enabled:
                    raise ValueError("引用图片需要启用支持图片的翻译模型, 未提交生图")
                data = await resolve_image(event, flags.get("image"), candidates=quoted)
                if "size" not in flags:
                    flags = {**flags, "size": vision_reference_size(data)}
                return {
                    **flags,
                    "vision_reference_id": self.store.save_reference(self._key(event), data),
                }
        if not flags.get("img2img"):
            try:
                async with asyncio.timeout(30):
                    candidates = await collect_images(event, strict=True, fetch_current=False)
            except TimeoutError:
                raise ValueError("参考消息读取超时, 请直接附图") from None
            if candidates:
                flags = {**flags, "img2img": True}
        if not flags.get("img2img"):
            if any(k in flags for k in ("strength", "noise", "image")):
                raise ValueError("图生图参数需要参考图, 请附图或引用图片消息")
            return flags
        # Validate generation settings before downloading any reference.
        draft_flags = {"size": "方图", **flags, "reference_id": "0" * 64}
        draft = self._request(
            model, prompt, self._preset(event, model, flags.get("preset")), draft_flags
        )
        try:
            data = await resolve_image(event, flags.get("image"), candidates=candidates)
            if "size" in flags:
                size = (draft.width, draft.height)
            else:
                site_id = str(flags.get("生站", "")).strip().lower()
                xiaoan_sites = self.router.xiaoan_native_sites
                size = nearest_img2img_size(
                    data,
                    xiaoan_compatible=site_id in xiaoan_sites if site_id else bool(xiaoan_sites),
                )
                flags = {**flags, "size": f"{size[0]}x{size[1]}"}
            data = await asyncio.to_thread(normalize_image, data, size)
        except TimeoutError:
            raise ValueError("参考图读取超时, 请重新发图") from None
        return {**flags, "reference_id": self.store.save_reference(self._key(event), data)}

    async def _explicit_reference_flags(self, event, model, prompt, flags):
        """Validate and prepare explicitly indexed visual and precise references.

        Args:
            event: Chat message that supplies the referenced images.
            model: Target generation model.
            prompt: User's scene description.
            flags: Parsed command flags.

        Returns:
            Generation flags with the stored references and precise type.

        Raises:
            ValueError: The requested combination or image selection is invalid.
        """
        if any(key in flags for key in ("img2img", "strength", "noise")):
            raise ValueError("普通参考和精准参考不能与 --图改、--strength 或 --noise 同时使用")
        precise = "ref" in flags
        visual = "参考" in flags
        if visual and "image" in flags:
            raise ValueError("使用 --参考 时请直接在 --ref 类型 后填写精准参考图序号，去掉 --image")
        if visual and precise and "ref_index" not in flags:
            raise ValueError("双图参考需要分别填写图片序号，例如 --参考 1 --ref 角色 2")
        if visual and (flags.get("raw") or not self.translator.enabled):
            raise ValueError("--参考 需要启用支持图片的翻译模型并使用翻译")
        result = flags.copy()
        selections = {}
        if visual:
            index = result.pop("参考")
            if index is not None and not re.fullmatch(r"[1-9][0-9]{0,2}", index):
                raise ValueError("普通参考图片序号必须是从 1 开始的整数（最多三位）")
            selections["参考"] = index
        if precise:
            selections["ref"] = result.pop("ref_index", None) or result.pop("image", None)
        if visual and precise and selections["参考"] == selections["ref"]:
            raise ValueError("普通参考和精准参考请选择不同的图片")
        self._request(
            model,
            prompt or ("image" if visual else prompt),
            self._preset(event, model, result.get("preset")),
            {**result, "precise_reference_id": "0" * 64} if precise else result,
        )
        if precise:
            self._check_image_route(
                result.get("生站", ""), start_route=result.get("route", ""), precise=True
            )
        try:
            async with asyncio.timeout(30):
                candidates = await collect_images(event, strict=True, fetch_current=False)
                images = await asyncio.gather(
                    *(
                        resolve_image(
                            event,
                            index,
                            candidates=candidates,
                            precise=key == "ref",
                            reference_model=model,
                        )
                        for key, index in selections.items()
                    ),
                    return_exceptions=True,
                )
        except TimeoutError:
            raise ValueError("参考图读取超时，请重新附图或引用") from None
        for key, image in zip(selections, images, strict=True):
            if isinstance(image, (ValueError, GenerationError)):
                raise ValueError(f"--{key} 图片读取失败。{image}") from None
            if isinstance(image, BaseException):
                raise image
        owner = self._key(event)
        for key, image in zip(selections, images, strict=True):
            target = "vision_reference_id" if key == "参考" else "precise_reference_id"
            result[target] = self.store.save_reference(owner, image)
            if key == "参考" and "size" not in result:
                result["size"] = vision_reference_size(image)
        return result

    def _check_access(self, event):
        if self.config.get("admin_only", False) and not event.is_admin():
            raise ValueError("当前仅允许管理员生图")
        allowed = [str(x) for x in self.config.get("allowed_users", [])]
        if allowed and event.get_sender_id() not in allowed and not event.is_admin():
            raise ValueError("当前用户未获得生图权限")

    def _submit(
        self,
        event,
        model,
        prompt,
        *,
        flags=None,
        snapshot=None,
        save_as=None,
        silent=False,
        count=1,
        completion=None,
        origin="command",
    ):
        self._check_access(event)
        flags = flags or {}
        if not snapshot and (
            (not prompt.strip() and not (flags.get("img2img") or flags.get("vision_reference_id")))
            or len(prompt) > 12000
        ):
            raise ValueError("请提供 1-12000 字符的画面描述")
        preset = None if snapshot else self._preset(event, model, flags.get("preset"))
        draft = (
            GenerationRequest(**{**snapshot, "request_mode": "", "seed": None})
            if snapshot
            else self._request(
                model,
                "image" if not prompt and flags.get("vision_reference_id") else prompt,
                preset,
                flags,
            )
        )
        route = str(flags.get("route", "")).strip().lower()
        site_id = str(flags.get("生站", "")).strip().lower()
        self._check_image_route(
            site_id, start_route=route, precise=bool(draft.precise_reference_type)
        )
        cover_id = ""
        onebot_self_id = ""
        if self.config.get(APNG_DEFAULT_KEY) is True or flags.get("伪装"):
            cover_id, _ = self.store.apng_settings()
            if not cover_id or not self.store.reference_path(cover_id).is_file():
                raise ValueError("请先在工作区「APNG 伪装」中设置封面图")
            self_id_getter = getattr(event, "get_self_id", None)
            if event.get_platform_name() == "aiocqhttp" and callable(self_id_getter):
                onebot_self_id = str(self_id_getter() or "")
        forward_sender = "" if cover_id else self._qq_forward_sender(event)
        name_getter = getattr(event, "get_sender_name", None)
        if callable(name_getter):
            nickname = str(name_getter() or "").strip()
            if nickname:
                self.store.put(
                    "user_name:" + f"{event.get_platform_name()}:{event.get_sender_id()}",
                    nickname[:200],
                )
        count = self._count(count)
        batch_id = uuid.uuid4().hex[:12] if count > 1 else ""
        payloads = [
            {
                "owner": self._key(event),
                "usage_user": f"{event.get_platform_name()}:{event.get_sender_id()}",
                "usage_day": datetime.now().astimezone().date().isoformat(),
                "route": route,
                "image_endpoint": site_id,
                "quota_exempt": event.is_admin(),
                "umo": event.unified_msg_origin,
                "request": asdict(draft),
                "original_prompt": prompt,
                "vision_reference_id": flags.get("vision_reference_id", ""),
                "avatar_reference_ids": flags.get("avatar_reference_ids", ()),
                "translate_characters": flags.get("translate_characters", False),
                "apng_cover_id": cover_id,
                "onebot_self_id": onebot_self_id,
                "qq_forward_self_id": forward_sender,
                "artist": preset.artist_prompt if preset else "",
                "raw": bool(
                    snapshot
                    or flags.get("raw")
                    or (draft.action == "img2img" and not prompt.strip())
                ),
                "silent": silent,
                "preview": asdict(save_as) if save_as else None,
                "batch_id": batch_id,
                "batch_count": count,
                "completion": completion if origin == "tool" else None,
                "origin": origin,
            }
            for _ in range(count)
        ]
        ids = self.queue.submit_many(payloads)
        return ids[0] if count == 1 else ids

    def _count(self, value):
        try:
            count = int(value)
        except (TypeError, ValueError):
            raise ValueError("生图数量必须是整数") from None
        limit = max(1, min(8, int(self.config.get("batch_max_count", 4))))
        if not 1 <= count <= limit:
            raise ValueError(f"每次可生成 1-{limit} 张")
        return count

    async def _completion_target(self, event):
        manager = getattr(self.context, "conversation_manager", None)
        message = getattr(event, "message_obj", None)
        if manager is None or message is None:
            return None
        try:
            cid = await manager.get_curr_conversation_id(event.unified_msg_origin)
        except Exception:
            return None
        if not cid:
            return None
        return {
            "conversation_id": str(cid),
            "platform_id": event.get_platform_id(),
            "message_type": event.get_message_type().value,
            "self_id": str(message.self_id),
            "session_id": str(message.session_id),
            "sender_id": str(event.get_sender_id()),
            "sender_name": str(event.get_sender_name() or ""),
            "group_id": str(message.group_id or ""),
            "source_message_id": str(message.message_id or ""),
        }

    async def _completed(self, job):
        if job.get("origin") != "tool":
            return
        target = job.get("completion")
        if not target or job["state"] in ACTIVE:
            return
        batch_id = job.get("batch_id")
        jobs = (
            [j for j in self.store.jobs(job["owner"]) if j.get("batch_id") == batch_id]
            if batch_id
            else [job]
        )
        if len(jobs) != job.get("batch_count", 1) or any(j["state"] in ACTIVE for j in jobs):
            return
        manager = getattr(self.context, "conversation_manager", None)
        if manager is None:
            return
        try:
            cid = await manager.get_curr_conversation_id(job["umo"])
            if str(cid or "") != target["conversation_id"]:
                return
            conversation = await manager.get_conversation(job["umo"], cid)
            adapter = self.context.get_platform_inst(target["platform_id"])
            if conversation is None or adapter is None:
                return
            facts = "\n".join(
                f"{j['id']}: 模型 {j['request']['model']}, 状态 {j['state']}, "
                f"用户描述 {j.get('original_prompt', '')[:500]}, "
                f"实际提示词 {j['request']['prompt'][:700]}"
                for j in reversed(jobs)
            )
            chain = [At(qq=target["self_id"])] if target["group_id"] else []
            if target.get("source_message_id"):
                chain.append(
                    Reply(
                        id=target["source_message_id"],
                        sender_id=target["sender_id"],
                        sender_nickname=target["sender_name"],
                        message_str="",
                    )
                )
            abm = await StarTools.create_message(
                type=target["message_type"],
                self_id=target["self_id"],
                session_id=target["session_id"],
                sender=MessageMember(user_id=target["sender_id"], nickname=target["sender_name"]),
                message=chain,
                message_str="",
                group_id=target["group_id"],
            )
            event = adapter.create_event(abm)
            event.is_wake = True
            event.is_at_or_wake_command = True
            event.set_extra("_nai_completion", True)
            event.set_extra("_nai_completion_batch", batch_id or job["id"])
            req = event.request_llm(
                prompt=(
                    "后台生图已结束. 根据以下真实任务记录, 用原有人格自然地对原用户说一句话. "
                    "仅状态为已发送的图片确认送达。发送结果未确认时可提醒用户通过 /nai任务 和 /nai取图 取回图片。"
                    "不再调用生图工具, 不要输出任务编号或机械的状态播报, "
                    "不要臆测提示词以外的画面细节.\n" + facts
                ),
                conversation=conversation,
            )
            if not self.store.claim("completion:" + (batch_id or job["id"])):
                return
            event.set_extra("provider_request", req)
            adapter.commit_event(event)
        except Exception:
            logger.exception("[NaiSeries] completion callback failed for task=%s", job["id"])

    async def _send(self, umo, components):
        matched = await asyncio.wait_for(
            self.context.send_message(umo, MessageChain(chain=components)), timeout=120
        )
        if matched is False:
            raise RuntimeError("platform_unavailable")

    def _qq_forward_sender(self, event: AstrMessageEvent) -> str:
        """Resolve the bot account for a new image delivery.

        Args:
            event: The event requesting the image.

        Returns:
            The QQ bot ID or an empty string for ordinary image delivery.

        Raises:
            ValueError: Forwarding is enabled but the bot account is missing.
        """
        if (
            self.config.get("qq_forward_enabled") is not True
            or event.get_platform_name() != "aiocqhttp"
        ):
            return ""
        self_id = str(event.get_self_id() or "")
        if not re.fullmatch(r"[1-9][0-9]*", self_id):
            raise ValueError("无法识别 QQ 机器人账号，不能发送聊天记录")
        return self_id

    async def _send_qq_forward(
        self, umo: str, self_id: str, image: bytes, notice: str = ""
    ) -> None:
        """Send an image inside one forwarded message using the originating bot.

        Args:
            umo: Original AstrBot conversation identifier.
            self_id: QQ account that received the request.
            image: Original image bytes.
            notice: Optional reference status shown inside the same node.

        Raises:
            GenerationError: The conversation is invalid or delivery was not confirmed.
        """
        session = MessageSession.from_str(umo)
        platform = self.context.get_platform_inst(session.platform_id)
        if platform is None or platform.meta().name != "aiocqhttp":
            raise GenerationError("QQ 连接不可用，无法发送聊天记录")
        if session.message_type == MessageType.GROUP_MESSAGE:
            action, target = "send_group_forward_msg", "group_id"
            recipient = session.session_id.rsplit("_", 1)[-1]
        elif session.message_type == MessageType.FRIEND_MESSAGE:
            action, target = "send_private_forward_msg", "user_id"
            recipient = session.session_id
        else:
            raise GenerationError("聊天记录仅支持 QQ 群聊和私聊")
        if not recipient.isdecimal():
            raise GenerationError("QQ 会话编号无效，无法发送聊天记录")

        content = [await asyncio.to_thread(Image.fromBytes, image)]
        if notice:
            content.append(Plain(notice))
        node = Node(uin=self_id, name="NAI 生图", content=content)
        # Node.uin only controls the displayed author. Route the action explicitly
        # when several QQ accounts share one reverse WebSocket adapter.
        try:
            params = {
                target: int(recipient),
                "self_id": int(self_id),
                "messages": [await node.to_dict()],
            }
            await asyncio.wait_for(platform.get_client().call_action(action, **params), timeout=120)
        except Exception as exc:
            code = getattr(exc, "retcode", None)
            detail = f"（OneBot {code}）" if type(code) is int else ""
            raise GenerationError(f"QQ 聊天记录发送未确认{detail}，未自动改发原图") from exc

    async def _write_apng(self, image: bytes, cover_id: str, path: Path):
        """Package an image using the stored cover and atomically save the file.

        Args:
            image: Original bytes of the image to package.
            cover_id: Stored cover reference ID.
            path: Destination for the packaged file.

        Raises:
            GenerationError: The image, cover or destination could not be used.
        """
        temp = path.with_suffix(".tmp")
        try:
            cover = await asyncio.to_thread(self.store.reference_path(cover_id).read_bytes)
            apng = await asyncio.to_thread(encode_apng, image, cover)
            await asyncio.to_thread(temp.write_bytes, apng)
            temp.chmod(0o600)
            temp.replace(path)
        except ValueError as exc:
            raise GenerationError(f"APNG 伪装失败：{exc}") from exc
        except OSError as exc:
            raise GenerationError("APNG 伪装失败，无法读取封面或保存文件") from exc
        finally:
            temp.unlink(missing_ok=True)

    async def _send_apng_file(
        self, umo: str, path: Path, name: str, self_id: str = "", *, queued: bool = True
    ):
        """Send an APNG byte-for-byte through the conversation's file transport."""
        session = MessageSession.from_str(umo)
        lookup = getattr(self.context, "get_platform_inst", None)
        platform = lookup(session.platform_id) if callable(lookup) else None
        if platform is None or platform.meta().name != "aiocqhttp":
            await self._send(umo, [File(name=name, file=str(path))])
            return

        if session.message_type == MessageType.GROUP_MESSAGE:
            action, target = "upload_group_file", "group_id"
            recipient = session.session_id.rsplit("_", 1)[-1]
        else:
            action, target = "upload_private_file", "user_id"
            recipient = session.session_id
        if not recipient.isdigit():
            raise GenerationError("QQ 会话编号无效，APNG 文件已保留")

        # Passing bytes avoids requiring AstrBot and NapCat to share a filesystem.
        data = await asyncio.to_thread(path.read_bytes)
        encoded = await asyncio.to_thread(base64.b64encode, data)
        params = {
            target: int(recipient),
            "name": name,
            "file": "base64://" + encoded.decode("ascii"),
        }
        if self_id.isdigit():
            params["self_id"] = int(self_id)
        try:
            await asyncio.wait_for(platform.get_client().call_action(action, **params), timeout=120)
        except Exception as exc:
            code = getattr(exc, "retcode", None)
            detail = f"（OneBot {code}）" if type(code) is int else ""
            hint = "可用 /nai取图 取回 APNG" if queued else "可重新引用原图并重试"
            raise GenerationError(f"QQ 文件上传失败{detail}，{hint}") from exc

    async def apng_cover(self):
        """Read or update global APNG settings from the authenticated dashboard."""
        if not web_request.username:
            return error_response("请先登录 AstrBot", status_code=401)

        try:
            data = None
            new_cover = None
            if web_request.method == "POST":
                data = await web_request.json(default={})
                if not isinstance(data, dict) or not {"image", "enabled"}.intersection(data):
                    return error_response("APNG 设置无效", status_code=400)
                if "enabled" in data and not isinstance(data["enabled"], bool):
                    return error_response("默认启用开关必须是布尔值", status_code=400)
                if "image" in data:
                    encoded = data["image"]
                    if not isinstance(encoded, str):
                        return error_response("封面图数据无效", status_code=400)
                    if len(encoded) > (APNG_COVER_LIMIT + 2) // 3 * 4:
                        return error_response("封面图不得超过 8 MiB", status_code=400)
                    new_cover = ""
                    if encoded:
                        raw = await asyncio.to_thread(base64.b64decode, encoded, validate=True)
                        cover = await asyncio.to_thread(normalize_apng_cover, raw)
                        new_cover = self.store.save_reference(APNG_COVER_KEY, cover)
            saved_cover, _ = self.store.apng_settings()
            cover_id = saved_cover if new_cover is None else new_cover
            enabled = self.config.get(APNG_DEFAULT_KEY) is True
            if data is not None:
                enabled = data.get("enabled", enabled and new_cover != "")
                if enabled and (not cover_id or not self.store.reference_path(cover_id).is_file()):
                    return error_response("请先保存封面图，再开启默认伪装", status_code=400)
                cover_changed = cover_id != saved_cover
                previous_cover = self.store.get(APNG_COVER_KEY, "") if cover_changed else None
                if cover_changed:
                    self.store.put(APNG_COVER_KEY, cover_id)
                previous_default = self.config.get(APNG_DEFAULT_KEY)
                if enabled is not previous_default:
                    self.config[APNG_DEFAULT_KEY] = enabled
                    try:
                        save_config = getattr(self.config, "save_config", None)
                        if callable(save_config):
                            save_config()
                    except Exception as exc:
                        self.config[APNG_DEFAULT_KEY] = previous_default
                        if cover_changed:
                            self.store.put(APNG_COVER_KEY, previous_cover)
                        raise OSError("Failed to save the default APNG setting") from exc
            cover = b""
            if cover_id:
                path = self.store.reference_path(cover_id)
                if path.is_file():
                    cover = await asyncio.to_thread(path.read_bytes)
        except ValueError as exc:
            return error_response(str(exc), status_code=400)
        except (OSError, sqlite3.Error):
            logger.exception("[NaiSeries] Failed to access the APNG cover")
            return error_response("读取或保存封面失败", status_code=500)
        return json_response(
            {
                "cover": "data:image/png;base64," + base64.b64encode(cover).decode("ascii")
                if cover
                else "",
                "max_bytes": APNG_COVER_LIMIT,
                "enabled": enabled,
            }
        )

    async def library(self):
        """Return dashboard library data without provider credentials."""
        if not web_request.username:
            return error_response("请先登录 Dashboard", status_code=401)
        query = getattr(web_request, "query", {})
        view = query.get("view", "")
        try:
            page = max(0, int(query.get("page", 0)))
        except (TypeError, ValueError):
            return error_response("页码无效", status_code=400)
        if view not in ("", "ranking", "gallery", "presets"):
            return error_response("未知的图库页面", status_code=400)
        owner = "dashboard:" + hashlib.sha256(web_request.username.encode()).hexdigest()
        presets = self._load_presets() if view in ("", "presets") else []
        result = await asyncio.to_thread(library_page, self.store, view, page, owner, presets)
        return json_response(result, headers={"Cache-Control": "no-store"})

    async def library_image(self):
        """Serve one authorized library asset without blocking the chat event loop.

        Returns:
            A card thumbnail, full preview, file download or an HTTP error.
        """
        if not web_request.username:
            return error_response("请先登录 Dashboard", status_code=401)
        try:
            return await asyncio.to_thread(self._library_image_response)
        except (OSError, ValueError, PILImage.DecompressionBombError):
            return error_response("图片不可用", status_code=404)

    def _library_image_response(self):
        """Recheck access before using any cached bytes or file validators.

        Returns:
            The requested media response for the current dashboard user.

        Raises:
            OSError: The file has disappeared or cannot be decoded.
        """
        query = web_request.query
        view = query.get("view")
        item_id = query.get("id")
        kind = query.get("kind", "thumbnail")
        if not item_id or kind not in ("thumbnail", "original", "download"):
            return error_response("图片参数无效", status_code=400)
        if view == "gallery":
            owner = "dashboard:" + hashlib.sha256(web_request.username.encode()).hexdigest()
            with self.store.connect() as db:
                visible = db.execute(
                    f"SELECT 1 FROM jobs WHERE id=? AND {VISIBLE_JOBS}", (item_id, owner)
                ).fetchone()
            if not visible:
                return error_response("图片不可用", status_code=404)
            path = self.store.image_path(item_id)
        elif view == "presets":
            family = query.get("family")
            preset = next(
                (p for p in self._load_presets() if p.family == family and p.id == item_id), None
            )
            if not preset:
                return error_response("图片不可用", status_code=404)
            path = self.store.preview_path(preset)
        else:
            return error_response("图片来源无效", status_code=400)
        if kind == "thumbnail":
            stat = path.stat()
            revision = f"{stat.st_mtime_ns:x}-{stat.st_size:x}-{stat.st_ino:x}"
            etag = f'"thumb-1-{path.stem}-{revision}"'
            headers = {"Cache-Control": "private, no-cache", "ETag": etag}
            if getattr(web_request, "headers", {}).get("if-none-match") == etag:
                return Response(status_code=304, headers=headers)
            return json_response(
                {"image": thumbnail(path, revision), "format": "jpeg"}, headers=headers
            )

        # Provider files keep their original encoding even when stored with a .png suffix.
        with PILImage.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            fmt = image.format.lower()
        headers = {"Cache-Control": "private, no-store"}
        if kind == "download":
            name = "nai-image" if view == "gallery" else "nai-preset-preview"
            suffix = "jpg" if fmt == "jpeg" else fmt
            return file_response(
                path, filename=f"{name}.{suffix}", content_type=f"image/{fmt}", headers=headers
            )
        return json_response(
            {"image": base64.b64encode(path.read_bytes()).decode("ascii"), "format": fmt},
            headers=headers,
        )

    async def save_library_preset(self):
        """Create or update a preset from the authenticated dashboard."""
        if not web_request.username:
            return error_response("请先登录 Dashboard", status_code=401)
        try:
            preset_id = save_preset(self.config, self.store, await web_request.json())
            return json_response({"id": preset_id})
        except (ValueError, TypeError) as exc:
            return error_response(str(exc), status_code=400)
        except Exception:
            logger.exception("[NaiSeries] Failed to save preset")
            return error_response("保存预设失败，请查看日志", status_code=500)

    async def canvas_options(self):
        """Return canvas settings without exposing credentials."""
        if not web_request.username:
            return error_response("请先登录 Dashboard", status_code=401)
        presets = self._load_presets()
        families = {}
        for family in ("nai4", "nai5"):
            model = self._model(family)
            families[family] = {
                "presets": [
                    {"id": p.id, "name": p.name, **p.parameters}
                    for p in presets
                    if p.family == family
                ],
                "default_preset": str(self.config.get(f"default_preset_{family}", "")),
                **{
                    key: self.config.get(f"{key}_{family}", default)
                    for key, default in GENERATION_DEFAULTS.items()
                },
                "reference_types": reference_types(model),
                "reference_strength_max": reference_strength_max(model),
            }
        return json_response(
            {
                "families": families,
                "image_endpoints": [
                    {
                        "id": provider.name,
                        "request_mode": provider.request_mode,
                        "supports_precise_reference": provider.supports_precise_reference,
                    }
                    for provider in self.router.providers
                ],
                "reference_max_bytes": CANVAS_REFERENCE_LIMIT,
                "translator_enabled": self.translator.enabled,
                "translators": [
                    name for name, url, key, _ in self.translator.connections if url and key
                ],
            }
        )

    async def canvas_generate(self):
        """Submit a dashboard image task."""
        username = web_request.username
        if not username:
            return error_response("请先登录 Dashboard", status_code=401)
        data = await web_request.json(default={})
        if not isinstance(data, dict):
            return error_response("请求格式无效", status_code=400)
        try:
            site_id = data.get("image_endpoint", "")
            if not isinstance(site_id, str):
                raise ValueError("生图站 ID 无效")
            site_id = site_id.strip().lower()
            prompt = data.get("prompt", "")
            family = data.get("model", "nai4")
            if (
                not isinstance(prompt, str)
                or not prompt.strip()
                or len(prompt) > 12000
                or family not in ("nai4", "nai5")
            ):
                raise ValueError("请输入描述并选择有效模型")
            size = data.get("size", "1024x1024")
            if size not in (
                "1024x1024",
                "768x1280",
                "1280x768",
                "1024x1536",
                "1536x1024",
                "832x1216",
                "1216x832",
            ):
                raise ValueError("请选择有效尺寸")
            model = self._model(family)
            preset_id = data.get("preset", "")
            if not isinstance(preset_id, str):
                raise ValueError("预设无效")
            preset = find_preset(self._load_presets(), preset_id, model) if preset_id else None
            if preset_id and not preset:
                raise ValueError("预设不存在或不属于当前模型")
            translator = data.get("translator", "")
            if not isinstance(translator, str) or (
                translator and translator not in self.translator.models
            ):
                raise ValueError("翻译模型未配置")
            flags = {"size": size}
            for key in GENERATION_DEFAULTS:
                if key in data:
                    if key != "seed" and (data[key] is None or not str(data[key]).strip()):
                        raise ValueError(f"{key} 不能为空")
                    flags[key] = data[key]
            owner = "dashboard:" + hashlib.sha256(username.encode()).hexdigest()
            reference_type = data.get("reference_type", "")
            reference_image = data.get("reference_image", "")
            vision_reference_image = data.get("vision_reference_image", "")
            raw = bool(data.get("raw", False))
            if any(
                not isinstance(value, str)
                for value in (reference_type, reference_image, vision_reference_image)
            ):
                raise ValueError("参考图参数无效")
            if vision_reference_image and (raw or not self.translator.enabled):
                raise ValueError("普通参考图需要启用支持图片的翻译模型并使用翻译")
            precise = bool(reference_type or reference_image or "reference_strength" in data)
            self._check_image_route(site_id, precise=precise)
            if precise:
                if not reference_type or not reference_image:
                    raise ValueError("请同时选择参考类型并上传参考图")
                strength = data.get("reference_strength", 1.0)
                if isinstance(strength, bool) or not isinstance(strength, (int, float)):
                    raise ValueError("精准参考强度必须是数字")
                flags.update(
                    ref=reference_type,
                    precise_reference_id="0" * 64,
                    **{"ref-strength": strength},
                )
            draft = self._request(model, prompt, preset, flags)
            vision_reference_id = ""
            if reference_image or vision_reference_image:
                if (
                    len(vision_reference_image) + len(reference_image)
                    > (CANVAS_REFERENCE_LIMIT + 2) // 3 * 4 + 4
                ):
                    raise ValueError("参考图合计不得超过 8 MB")
                try:
                    raw_image = base64.b64decode(reference_image, validate=True)
                    raw_vision = base64.b64decode(vision_reference_image, validate=True)
                except ValueError:
                    raise ValueError("参考图编码无效") from None
                if len(raw_image) + len(raw_vision) > CANVAS_REFERENCE_LIMIT:
                    raise ValueError("参考图合计不得超过 8 MB")
                inputs = {
                    "vision_reference_id": raw_vision,
                    "precise_reference_id": raw_image,
                }
                selected = {key: payload for key, payload in inputs.items() if payload}
                prepared = await asyncio.gather(
                    *(
                        asyncio.to_thread(
                            normalize_image,
                            payload,
                            precise=key == "precise_reference_id",
                            reference_model=model,
                        )
                        for key, payload in selected.items()
                    ),
                    return_exceptions=True,
                )
                for reference in prepared:
                    if isinstance(reference, BaseException):
                        raise reference
                reference_ids = {
                    key: self.store.save_reference(owner, reference)
                    for key, reference in zip(selected, prepared, strict=True)
                }
                vision_reference_id = reference_ids.get("vision_reference_id", "")
                if reference_type:
                    draft = replace(
                        draft, precise_reference_id=reference_ids["precise_reference_id"]
                    )
            task_id = self.queue.submit(
                {
                    "owner": owner,
                    "usage_user": owner,
                    "usage_day": datetime.now().astimezone().date().isoformat(),
                    "quota_exempt": True,
                    "umo": "",
                    "image_endpoint": site_id,
                    "request": asdict(draft),
                    "original_prompt": prompt,
                    "vision_reference_id": vision_reference_id,
                    "artist": preset.artist_prompt if preset else "",
                    "translator": translator,
                    "raw": raw,
                    "silent": True,
                    "preview": None,
                    "batch_id": "",
                    "batch_count": 1,
                    "completion": None,
                    "origin": "canvas",
                }
            )
            return json_response({"id": task_id})
        except (ValueError, TypeError, GenerationError) as exc:
            return error_response(str(exc), status_code=400)

    async def canvas_task(self, task_id: str):
        """Return the current dashboard task status and result."""
        username = web_request.username
        if not username:
            return error_response("请先登录 Dashboard", status_code=401)
        owner = "dashboard:" + hashlib.sha256(username.encode()).hexdigest()
        job = self.store.job(task_id, owner)
        if not job or job.get("origin") != "canvas":
            return error_response("任务不存在", status_code=404)
        result = {
            "state": job["state"],
            "error": job.get("generation_error", "生成失败，请检查插件日志"),
        }
        if job.get("precise_reference_status"):
            result["precise_reference_status"] = job["precise_reference_status"]
        if job["state"] in ("generated", "delivered"):
            try:
                result["image"] = base64.b64encode(
                    await asyncio.to_thread(self.store.image_path(task_id).read_bytes)
                ).decode()
            except OSError:
                return error_response("图片不可用", status_code=404)
        return json_response(result)

    async def _translate_request(
        self, job: dict, vision_image: bytes | None, avatars: tuple[bytes, ...]
    ) -> tuple[GenerationRequest, str]:
        """Bind translated scene and role fields to the queued request before generation.

        Args:
            job: The queued task with the user's input and preset snapshot.
            vision_image: Optional image for scene description.
            avatars: Ordered QQ avatar images for character extraction.

        Returns:
            The effective request and the original translation for preview.

        Raises:
            ValueError: A translation, role assignment or site selection is invalid.
        """
        draft = GenerationRequest(**job["request"])
        prompt = job["original_prompt"]
        native_available = any(
            getattr(site, "request_mode", "") == "native"
            and (not job.get("image_endpoint") or job["image_endpoint"] == site.name)
            for site in self.router.providers
        )
        if draft.has_character_options and not native_available:
            raise ValueError("角色负面词和自定义坐标需要 NovelAI 原生生图站，未提交生图")
        if job["raw"]:
            return draft, prompt

        translation_args = {}
        if job.get("translator"):
            translation_args["start_model"] = job["translator"]
        if avatars:
            translation_args["avatars"] = avatars
        elif vision_image is not None:
            translation_args["image"] = vision_image
            if draft.precise_reference_id:
                translation_args["scene_reference"] = True
        if job.get("translate_characters") and self.translator.enabled:
            translation_args["characters"] = draft.character_prompts
        separate = draft.action == "generate" and bool(reference_types(draft.model))
        limit = CHARACTER_LIMITS[model_family(draft.model)] if separate else MAX_CHARACTERS
        if separate:
            translation_args["max_characters"] = limit
            if native_available:
                translation_args["character_options"] = True

        translated = await self.translator.translate(prompt, **translation_args)
        positive, negative, roles = split_translated_prompt(
            translated,
            required_count=len(avatars) or len(translation_args.get("characters", ())),
            separate_characters=separate,
            max_characters=limit,
        )
        if translated != prompt and positive == translated:
            positive = ", ".join(translated.splitlines())
        if draft.character_prompts and roles:
            if len(roles) != len(draft.character_prompts):
                if any(role.negative or role.position for role in roles):
                    raise ValueError("翻译结果中的角色设置与指定角色数量不匹配，未提交生图")
                roles = ()
            else:
                # Preserve original library and English tags. Manual settings win per field.
                roles = tuple(
                    CharacterCaption(
                        role.prompt
                        if "characters" in translation_args and has_chinese(original)
                        else original,
                        draft.character_negative_prompts[index] or role.negative,
                        draft.character_positions[index] or role.position,
                    )
                    for index, (original, role) in enumerate(
                        zip(draft.character_prompts, roles, strict=True)
                    )
                )
        request = replace(
            draft,
            prompt=", ".join(p for p in (job["artist"].strip(), positive.strip()) if p),
            negative_prompt=", ".join(p for p in (draft.negative_prompt.strip(), negative) if p)
            if negative
            else draft.negative_prompt,
            character_prompts=tuple(role.prompt for role in roles) or draft.character_prompts,
            character_negative_prompts=tuple(role.negative for role in roles)
            or draft.character_negative_prompts,
            character_positions=tuple(role.position for role in roles) or draft.character_positions,
        )
        if request.has_character_options and not native_available:
            raise ValueError("角色负面词和自定义坐标需要 NovelAI 原生生图站，未提交生图")
        return request, translated

    async def _process_job(self, job, queue):
        try:
            if job["state"] != "generated":
                reference = None
                precise_reference_id = job["request"].get("precise_reference_id")
                reference_id = job["request"].get("reference_id") or precise_reference_id
                if reference_id:
                    try:
                        reference = await asyncio.to_thread(
                            self.store.reference_path(reference_id).read_bytes
                        )
                        if precise_reference_id:
                            reference = await asyncio.to_thread(
                                normalize_image,
                                reference,
                                precise=True,
                                reference_model=job["request"]["model"],
                            )
                    except (OSError, ValueError, GenerationError):
                        raise GenerationError("参考图已失效, 未提交生成") from None
                vision_image = None
                if job.get("vision_reference_id"):
                    try:
                        vision_image = await asyncio.to_thread(
                            self.store.reference_path(job["vision_reference_id"]).read_bytes
                        )
                    except OSError:
                        raise GenerationError("引用图片已失效, 未提交生成") from None
                avatar_ids = job.get("avatar_reference_ids", ())
                try:
                    avatars = tuple(
                        await asyncio.gather(
                            *(
                                asyncio.to_thread(self.store.reference_path(identifier).read_bytes)
                                for identifier in avatar_ids
                            )
                        )
                    )
                except (OSError, ValueError):
                    raise GenerationError("头像参考已失效，未提交生图") from None
                queue.transition(job, "translating")
                try:
                    request, translated = await self._translate_request(job, vision_image, avatars)
                except ValueError as exc:
                    # Translator errors contain a local summary, never an upstream body.
                    raise GenerationError(str(exc)) from None
                if (
                    not job["silent"]
                    and translated != job["original_prompt"]
                    and self.config.get("show_translated_prompt", False)
                ):
                    components = [Plain(f"翻译: {translated}")]
                    if self.config.get(
                        "translation_as_image", self.config.get("send_text_as_image", True)
                    ) and len(translated) > max(
                        0,
                        int(
                            self.config.get(
                                "translation_image_threshold", TRANSLATION_IMAGE_THRESHOLD
                            )
                        ),
                    ):
                        try:
                            image_path = await asyncio.wait_for(
                                self.html_render(
                                    (TEMPLATE_DIR / "translation.html").read_text(encoding="utf-8"),
                                    {"translation": translated},
                                    return_url=False,
                                    umo=job["umo"],
                                ),
                                timeout=20,
                            )
                            components = [Image.fromFileSystem(image_path)]
                        except Exception as exc:
                            logger.warning(
                                "[NaiSeries] translation render failed: %s", type(exc).__name__
                            )
                    try:
                        await self._send(job["umo"], components)
                    except Exception as exc:
                        result = getattr(exc, "result", None)
                        retcode = result.get("retcode") if isinstance(result, dict) else None
                        logger.warning(
                            "[NaiSeries] task=%s translation preview delivery failed error=%s retcode=%s",
                            job["id"],
                            type(exc).__name__,
                            retcode if type(retcode) is int else None,
                        )
                        raise GenerationError(
                            "翻译已完成，但译文预览发送失败，未提交生图"
                        ) from None
                queue.transition(job, "running", request=asdict(request))
                outbound = request
                if reference is not None:
                    image_field = (
                        "precise_reference_image" if request.precise_reference_type else "image"
                    )
                    outbound = replace(
                        request, **{image_field: base64.b64encode(reference).decode()}
                    )
                if job.get("image_endpoint"):
                    images, _route = await self.router.generate(
                        outbound, site_id=job["image_endpoint"]
                    )
                elif job.get("route"):
                    images, _route = await self.router.generate(outbound, start_route=job["route"])
                else:
                    images, _route = await self.router.generate(outbound)
                if len(images) != 1:
                    raise GenerationError("接口返回图片数量与单张请求不一致")
                path = self.store.image_path(job["id"])
                temp = path.with_suffix(".tmp")
                temp.write_bytes(images[0].data)
                temp.chmod(0o600)
                temp.replace(path)
                state = self.store.get(job["owner"], {})
                state["last_request"] = asdict(request)
                self.store.put(job["owner"], state)
                if request.precise_reference_type:
                    precise_status = await asyncio.to_thread(
                        inspect_precise_reference, images[0].data, request.precise_reference_type
                    )
                    queue.transition(job, "generated", precise_reference_status=precise_status)
                else:
                    queue.transition(job, "generated")
                if job["preview"]:
                    await asyncio.to_thread(
                        save_preview,
                        images[0].data,
                        self.store.preview_path(Preset(**job["preview"])),
                    )
            if job.get("origin") == "canvas":
                queue.transition(job, "delivered")
                return
            image = await asyncio.to_thread(self.store.image_path(job["id"]).read_bytes)
            apng_path = None
            if cover_id := job.get("apng_cover_id"):
                apng_path = self.store.apng_path(job["id"])
                await self._write_apng(image, cover_id, apng_path)
            message = ""
            if job["request"].get("precise_reference_type"):
                status = job.get("precise_reference_status", "unknown")
                message = {
                    "not_applied": "精准参考未生效：结果元数据显示参考参数为空。图片已生成，未自动重试。",
                    "parameters_present": "",
                    "unknown": "无法从结果元数据验证精准参考是否生效。图片已生成，未自动重试。",
                }.get(status, "无法从结果元数据验证精准参考是否生效。图片已生成，未自动重试。")
            queue.transition(job, "sending")
            if apng_path is not None:
                await self._send_apng_file(
                    job["umo"],
                    apng_path,
                    f"nai-{job['id']}-apng.png",
                    job.get("onebot_self_id", ""),
                )
            elif forward_sender := job.get("qq_forward_self_id"):
                try:
                    await self._send_qq_forward(job["umo"], forward_sender, image, message)
                except GenerationError as exc:
                    raise GenerationError(
                        f"{exc.message}，可用 /nai取图 {job['id']} 重新发送"
                    ) from exc
            else:
                components = [Image.fromBytes(image)]
                if message:
                    components.append(Plain(message))
                await self._send(job["umo"], components)
            queue.transition(job, "delivered")
            if apng_path is not None and message:
                try:
                    await self._send(job["umo"], [Plain(message)])
                except Exception:
                    logger.warning(
                        "[NaiSeries] APNG reference notice failed for task=%s", job["id"]
                    )
            logger.info(
                "[NaiSeries] delivered task=%s model=%s", job["id"], job["request"]["model"]
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if isinstance(exc, GenerationError):
                queue.transition(
                    job,
                    job["state"],
                    http_status=exc.status,
                    request_id=exc.request_id,
                    generation_error=exc.message,
                )
                logger.warning(
                    "[NaiSeries] task=%s status=%s request_id=%s",
                    job["id"],
                    exc.status,
                    exc.request_id,
                )
            logger.warning(
                "[NaiSeries] task=%s stage=%s error=%s", job["id"], job["state"], type(exc).__name__
            )
            if not job["silent"]:
                try:
                    await self._send(
                        job["umo"],
                        [
                            Plain(
                                f"任务 {job['id']} 未完成"
                                + (f": {exc.message}" if isinstance(exc, GenerationError) else "")
                                + ", 用 /nai任务 查看状态."
                            )
                        ],
                    )
                except Exception:
                    pass
            raise

    async def _nai_metadata_result(self, event: AstrMessageEvent, image: bytes):
        """Build the chat result for an image's embedded NovelAI metadata.

        Args:
            event: Conversation requesting the metadata.
            image: Original bytes of the attachment.

        Returns:
            The configured plain-text or rendered image result.

        Raises:
            ValueError: No readable NovelAI metadata is present.
        """
        metadata = await asyncio.to_thread(read_nai_metadata, image)
        sections = [("正向提示词", metadata.prompt), ("负向提示词", metadata.negative_prompt)]
        for index, (positive, negative) in enumerate(metadata.characters, start=1):
            sections.extend(
                [(f"角色 {index} 正向提示词", positive), (f"角色 {index} 负向提示词", negative)]
            )
        sections = [(label, value) for label, value in sections if value]
        if self.config.get("metadata_as_image", True):
            try:
                path = await asyncio.wait_for(
                    self.html_render(
                        (TEMPLATE_DIR / "nai_metadata.html").read_text(encoding="utf-8"),
                        {"sections": sections, "parameters": metadata.parameters},
                        return_url=False,
                        umo=event.unified_msg_origin,
                    ),
                    timeout=20,
                )
                return event.chain_result([Image.fromFileSystem(path)])
            except Exception as exc:
                logger.warning("[NaiSeries] metadata render failed: %s", type(exc).__name__)
        parts = ["NovelAI 图片元数据", *(f"{label}\n{value}" for label, value in sections)]
        if metadata.parameters:
            parts.append(
                "生成参数\n"
                + "\n".join(f"{label}：{value}" for label, value in metadata.parameters)
            )
        return event.plain_result("\n\n".join(parts))

    async def _run(self, event, family, text, count_override=None, img2img=False):
        event.should_call_llm(True)
        try:
            prompt, flags = generation_args(text)
            if flags.get("还原"):
                if (
                    prompt
                    or flags.keys() - {"还原", "image"}
                    or count_override is not None
                    or img2img
                ):
                    raise ValueError("还原请单独使用 --还原，多张附件时可加 --image 序号")
                try:
                    async with asyncio.timeout(60):
                        attachment = await resolve_apng_attachment(event, flags.get("image"))
                        image = await asyncio.to_thread(restore_apng, attachment)
                except TimeoutError:
                    raise ValueError("读取 APNG 文件超时，请重新附上原文件") from None
                if forward_sender := self._qq_forward_sender(event):
                    await self._send_qq_forward(event.unified_msg_origin, forward_sender, image)
                else:
                    yield event.chain_result([Image.fromBytes(image)])
                return
            inspect = flags.get("反推")
            disguise = (
                flags.get("伪装")
                and not prompt
                and not (flags.keys() - {"伪装", "image"})
                and count_override is None
                and not img2img
            )
            if inspect or disguise:
                if inspect and (
                    prompt
                    or flags.keys() - {"反推", "image"}
                    or count_override is not None
                    or img2img
                ):
                    raise ValueError("反推请单独使用 --反推，多张附件时可加 --image 序号")
                if disguise:
                    cover_id, _ = self.store.apng_settings()
                    if not cover_id or not self.store.reference_path(cover_id).is_file():
                        raise ValueError("请先在工作区「APNG 伪装」中设置封面图")
                try:
                    async with asyncio.timeout(60):
                        image = await resolve_image_attachment(event, flags.get("image"))
                except TimeoutError:
                    raise ValueError("读取图片超时，请重新附上原文件") from None
                if inspect:
                    yield await self._nai_metadata_result(event, image)
                else:
                    temp_dir = Path(get_astrbot_temp_path())
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    path = temp_dir / f"nai-apng-{uuid.uuid4().hex}.png"
                    await self._write_apng(image, cover_id, path)
                    try:
                        await self._send_apng_file(
                            event.unified_msg_origin,
                            path,
                            path.name,
                            str(event.get_self_id() or "")
                            if event.get_platform_name() == "aiocqhttp"
                            else "",
                            queued=False,
                        )
                    except GenerationError:
                        raise
                    except Exception as exc:
                        logger.warning("[NaiSeries] APNG upload failed: %s", type(exc).__name__)
                        raise GenerationError("APNG 文件发送失败，可重新引用原图并重试") from exc
                return
            if img2img:
                flags["img2img"] = True
            flagged_count = flags.pop("count", None)
            if count_override is not None and flagged_count is not None:
                raise ValueError("批量指令已指定数量, 不要再写 --count")
            count = self._count(
                count_override
                if count_override is not None
                else flagged_count
                if flagged_count is not None
                else 1
            )
            model = self._model(flags.pop("model", family))
            if family in ("nai4", "nai5") and model_family(model) != family:
                raise ValueError(f"请使用 /{model_family(model)} 调用另一模型族")
            if "角色" in flags:
                flags["character_prompts"] = (character_prompt(self, event, flags.pop("角色")),)
            elif roles := flags.get("character_prompts"):
                flags["translate_characters"] = any(has_chinese(role) for role in roles)
                if not prompt:
                    prompt = "solo" if len(roles) == 1 else f"{len(roles)} subjects"
            flags = await self._reference_flags(event, model, prompt, flags, describe_reply=True)
            if not any(
                flags.get(key)
                for key in ("ref", "img2img", "vision_reference_id", "character_prompts")
            ):
                prompt, mentioned = qq_avatar_prompt(
                    event,
                    prompt,
                    max_characters=CHARACTER_LIMITS.get(model_family(model), MAX_CHARACTERS),
                )
                if mentioned:
                    if flags.get("raw") or not self.translator.enabled:
                        raise ValueError("头像参考需要启用支持图片的翻译模型并使用翻译")
                    if not reference_types(model):
                        raise ValueError("头像参考需要支持角色提示词的 NAI 4.5 或 NAI 5 模型")
                    avatars = await resolve_qq_avatars(mentioned)
                    owner = self._key(event)
                    flags["avatar_reference_ids"] = tuple(
                        self.store.save_reference(owner, avatar) for avatar in avatars
                    )
            self._submit(
                event,
                model,
                prompt,
                flags=flags,
                count=count,
            )
            yield event.plain_result(f"已提交 {count} 张, 图片完成后自动发送.")
        except (ValueError, GenerationError) as exc:
            yield event.plain_result(f"未完成: {exc}")
        except Exception:
            logger.exception("[NaiSeries] generation or delivery failed")
            yield event.plain_result(
                "生成或图片发送失败, 请检查插件日志; 为避免重复计费没有自动重试"
            )

    @filter.command("nai4")
    async def cmd_nai4(self, event: AstrMessageEvent, prompt: GreedyStr = GreedyStr):
        async for item in self._run(event, "nai4", str(prompt or "")):
            yield item

    @filter.command("nai5")
    async def cmd_nai5(self, event: AstrMessageEvent, prompt: GreedyStr = GreedyStr):
        async for item in self._run(event, "nai5", str(prompt or "")):
            yield item

    @filter.regex(r"^--还原(?:\s|$)")
    async def cmd_restore_apng(self, event: AstrMessageEvent):
        """Restore an attached or quoted APNG as a static image."""
        async for item in self._run(event, "", event.get_message_str().strip()):
            yield item

    @filter.regex(r"^\d+nai[45](?:\s|$)")
    @filter.custom_filter(BatchCommandWakeFilter)
    async def cmd_batch(self, event: AstrMessageEvent):
        match = re.fullmatch(r"(\d+)nai([45])(?:\s+([\s\S]*))?", event.get_message_str().strip())
        if match is None:
            return
        async for item in self._run(event, "nai" + match[2], match[3] or "", match[1]):
            yield item

    @filter.command("nai生图")
    async def cmd_generate(self, event: AstrMessageEvent, prompt: GreedyStr = GreedyStr):
        async for item in self._run(event, self._state(event).model, str(prompt or "")):
            yield item

    @filter.command("nai图生图")
    async def cmd_img2img(self, event: AstrMessageEvent, prompt: GreedyStr = GreedyStr):
        async for item in self._run(
            event, self._state(event).model, str(prompt or ""), img2img=True
        ):
            yield item

    def _choose(self, event, family, name):
        model = self._model(family)
        if name not in ("none", "无"):
            preset = find_preset(self._load_presets(), name, model)
            if not preset:
                raise ValueError("没有此预设, 请使用 /nai预设 查看精确名称")
            name = preset.id
        else:
            name = "none"
        state = self._state(event)
        state.presets[model_family(model)] = name
        state.model = family
        self._persist(event, state)
        return f"已切换 {model_family(model)} 预设: {name}. 仅影响你在当前会话的设置."

    @filter.command("预设")
    async def cmd_preset(self, event: AstrMessageEvent, query: GreedyStr = GreedyStr):
        try:
            family, name = str(query).strip().split(maxsplit=1)
            yield event.plain_result(self._choose(event, family, name))
        except ValueError as exc:
            yield event.plain_result(f"{exc}. 用法: /预设 nai4|nai5 预设名")

    @filter.command("预设nai4")
    async def cmd_preset4(self, event: AstrMessageEvent, name: GreedyStr = GreedyStr):
        try:
            yield event.plain_result(self._choose(event, "nai4", str(name)))
        except ValueError as exc:
            yield event.plain_result(str(exc))

    @filter.command("预设nai5")
    async def cmd_preset5(self, event: AstrMessageEvent, name: GreedyStr = GreedyStr):
        try:
            yield event.plain_result(self._choose(event, "nai5", str(name)))
        except ValueError as exc:
            yield event.plain_result(str(exc))

    @filter.command("nai预设")
    async def cmd_gallery(self, event: AstrMessageEvent, query: GreedyStr = GreedyStr):
        """Show the gallery or manage shared presets as an administrator.

        Args:
            event: Chat event providing the sender's permissions.
            query: Optional family and page, or a preset management command.

        Yields:
            Gallery pages, usage guidance or the outcome of a preset change.
        """
        text = "" if query is GreedyStr else str(query or "").strip()
        args = text.split()
        if args and args[0] == "帮助":
            yield event.plain_result(PRESET_HELP)
            return
        if args and args[0] in ("添加", "新增", "修改", "编辑", "删除"):
            if not event.is_admin():
                yield event.plain_result("仅 AstrBot 管理员可以添加、修改或删除共享预设。")
                return
            try:
                result = manage_preset(self.config, self.store, text)
            except ValueError as exc:
                result = str(exc)
            except Exception:
                logger.exception("[NaiSeries] Failed to manage a chat preset")
                result = "预设保存失败，请查看日志。"
            yield event.plain_result(result)
            return
        try:
            presets = self._load_presets()
            if args and args[0] in ("nai4", "nai5"):
                family = args.pop(0)
                presets = [p for p in presets if p.family == family]
            if len(args) > 1 or (args and not args[0].isdecimal()):
                raise ValueError(
                    "查看图册请用 /nai预设 [nai4|nai5] [页码]，管理用法见 /nai预设 帮助"
                )
            pages = max(1, math.ceil(len(presets) / 6))
            page = int(args[0]) if args else 1
            if not 1 <= page <= pages:
                raise ValueError(f"页码必须在 1-{pages}")
            if not presets:
                yield event.plain_result("暂无预设。管理员可以在聊天中添加，详见 /nai预设 帮助。")
                return
            selected = presets[(page - 1) * 6 : page * 6]
            data = await asyncio.to_thread(
                render_gallery,
                selected,
                self.store,
                page,
                pages,
                self.config.get("gallery_font", ""),
            )
            yield event.chain_result([Image.fromBytes(data)])
            yield event.plain_result("\n".join(f"{p.family}: {p.name}" for p in selected))
        except ValueError as exc:
            yield event.plain_result(str(exc))

    def _query_preset(self, query):
        parts = query.strip().split(maxsplit=1)
        if len(parts) == 2 and parts[0] in ("nai4", "nai5"):
            preset = find_preset(self._load_presets(), parts[1], parts[0])
        else:
            preset = find_preset(self._load_presets(), query)
        if not preset:
            raise ValueError("未找到预设, 请用 /nai预设 查看")
        return preset

    async def _attachment(self, event):
        for component in event.get_messages():
            if isinstance(component, Image):
                return await component.convert_to_file_path()
            if isinstance(component, Reply):
                for quoted in component.chain or []:
                    if isinstance(quoted, Image):
                        return await quoted.convert_to_file_path()
                from astrbot.core.utils.quoted_message import extract_quoted_message_images

                references = await extract_quoted_message_images(event, component)
                if references:
                    return (
                        await Image.fromURL(references[0]).convert_to_file_path()
                        if references[0].startswith("http")
                        else references[0]
                    )
        return None

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("nai预设展示")
    async def cmd_bind_preview(self, event: AstrMessageEvent, query: GreedyStr = GreedyStr):
        try:
            preset = self._query_preset(str(query))
            path = await self._attachment(event)
            if not path:
                yield event.plain_result(
                    "请附图或引用图, 再发送 /nai预设展示 [nai4|nai5] 预设名. 自动生成样图使用 /nai预设试画"
                )
                return
            data = await asyncio.to_thread(Path(path).read_bytes)
            await asyncio.to_thread(save_preview, data, self.store.preview_path(preset))
            yield event.plain_result(
                f"已保存 {preset.family}/{preset.name} 展示图. /nai预设 查看图册."
            )
        except ValueError as exc:
            yield event.plain_result(str(exc))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("nai预设试画")
    async def cmd_sample(self, event: AstrMessageEvent, query: GreedyStr = GreedyStr):
        event.should_call_llm(True)
        try:
            preset = self._query_preset(str(query))
            task_id = self._submit(
                event,
                self._model(preset.family),
                preset.preview_prompt,
                flags={"preset": preset.id, "size": preset.preview_size},
                save_as=preset,
            )
            yield event.plain_result(f"已提交样图任务 {task_id}.")
        except (ValueError, GenerationError) as exc:
            yield event.plain_result(str(exc))

    @filter.command("nai模型")
    async def cmd_model(self, event: AstrMessageEvent, value: GreedyStr = GreedyStr):
        value = str(value or "").strip()
        state = self._state(event)
        if value:
            state.model = value
            self._persist(event, state)
        yield event.plain_result(
            f"/nai生图 当前模型: {self._model(state.model)}. /nai4 和 /nai5 始终使用各自模型配置."
        )

    @filter.command("nai翻译模型")
    async def cmd_translator_model(self, event: AstrMessageEvent, value: GreedyStr = GreedyStr):
        """Select the next translation model for all users."""
        if not event.is_admin():
            yield event.plain_result("仅管理员可切换翻译模型")
            return
        value = str(value or "").strip()
        if not value:
            yield event.plain_result("翻译模型: " + ", ".join(self.translator.models))
            return
        if value not in self.translator.models:
            yield event.plain_result("模型未配置，可用模型: " + ", ".join(self.translator.models))
            return
        self.translator.next_index = self.translator.models.index(value)
        settings = self.store.get("routing_preferences", {})
        settings["translator"] = value
        self.store.put("routing_preferences", settings)
        yield event.plain_result(f"后续翻译将优先使用 {value}，请求失败时切换")

    @filter.command("nai线路")
    async def cmd_route(self, event: AstrMessageEvent, value: GreedyStr = GreedyStr):
        """Select the next image provider for all users."""
        if not event.is_admin():
            yield event.plain_result("仅管理员可切换生图线路")
            return
        value = str(value or "").strip().lower()
        names = [provider.name for provider in self.router.providers]
        if value not in names:
            yield event.plain_result("可用线路: " + (", ".join(names) or "无"))
            return
        self.router.next_index = names.index(value)
        settings = self.store.get("routing_preferences", {})
        settings["image"] = value
        self.store.put("routing_preferences", settings)
        yield event.plain_result(f"后续普通生图将优先使用 {value}，明确未受理时切换")

    @filter.command("nai排行")
    async def cmd_ranking(self, event: AstrMessageEvent, period: str = "总"):
        """Show daily, weekly or all-time counts of successfully generated images."""
        periods = {
            "日": "日榜",
            "今日": "日榜",
            "日榜": "日榜",
            "周": "周榜",
            "本周": "周榜",
            "周榜": "周榜",
            "总": "总榜",
            "总榜": "总榜",
        }
        label = periods.get(period.strip())
        if not label:
            yield event.plain_result("用法: /nai排行 日、/nai排行 周 或 /nai排行 总")
            return
        today = datetime.now().astimezone().date()
        query = "SELECT user_id, COUNT(*) AS total FROM usage WHERE status='generated'"
        args = ()
        if label == "日榜":
            query += " AND day = ?"
            args = (today.isoformat(),)
        elif label == "周榜":
            query += " AND day >= ? AND day <= ?"
            args = ((today - timedelta(days=today.weekday())).isoformat(), today.isoformat())
        query += " GROUP BY user_id ORDER BY total DESC, user_id LIMIT 10"
        with self.store.connect() as db:
            rows = db.execute(query, args).fetchall()
        entries = []
        for i, (user, count) in enumerate(rows, 1):
            platform, _, identifier = user.partition(":")
            nickname = self.store.get("user_name:" + user, "")
            avatar = (
                f"https://q1.qlogo.cn/g?b=qq&nk={identifier}&s=100"
                if platform in ("aiocqhttp", "qq") and identifier.isdecimal()
                else ""
            )
            entries.append(
                {
                    "rank": i,
                    "user": user,
                    "id": identifier or user,
                    "nickname": nickname,
                    "count": count,
                    "avatar": avatar,
                }
            )
        lines = [
            f"{row['rank']}. {row['nickname'] + ' (' + row['id'] + ')' if row['nickname'] else row['user']}: {row['count']} 张"
            for row in entries
        ]
        text = f"NAI 生图{label}（成功生成）\n" + ("\n".join(lines) if lines else "暂无记录")
        if not self.config.get("ranking_as_image", self.config.get("send_text_as_image", True)):
            yield event.plain_result(text)
            return
        try:
            image_path = await asyncio.wait_for(
                self.html_render(
                    (TEMPLATE_DIR / "ranking.html").read_text(encoding="utf-8"),
                    {
                        "label": label,
                        "rows": entries,
                        "maximum": max((row["count"] for row in entries), default=1),
                    },
                    return_url=False,
                    umo=event.unified_msg_origin,
                ),
                timeout=20,
            )
        except Exception as exc:
            logger.warning("[NaiSeries] ranking render failed: %s", type(exc).__name__)
            yield event.plain_result(text)
            return
        yield event.image_result(image_path)

    @filter.command("nai状态")
    async def cmd_status(self, event: AstrMessageEvent):
        try:
            rows = []
            for family in ("nai4", "nai5"):
                model = self._model(family)
                preset = self._preset(event, model)
                request = self._request(model, "状态检查", preset)
                rows.append(
                    f"{family}: {model}\n预设: {preset.name if preset else '无'} | {request.size} | {request.steps} 步\n负面词: {len(request.negative_prompt)} 字符"
                )
            yield event.plain_result(
                "\n\n".join(rows)
                + f"\n处理中: {self.pending}\nLLM 工具: {'开' if self._tool_names else '关'}"
                + f"\n聊天生图模型: {self._model(self._llm_family())}"
                + f"\n聊天生图预设: {self._llm_preset(self._llm_family())}"
            )
        except ValueError as exc:
            yield event.plain_result(str(exc))

    @filter.command("nai重绘")
    async def cmd_reroll(self, event: AstrMessageEvent):
        event.should_call_llm(True)
        snapshot = self._state(event).last_request
        if not snapshot:
            yield event.plain_result("当前会话没有历史生图请求")
            return
        try:
            task_id = self._submit(event, snapshot["model"], "", snapshot=snapshot)
            yield event.plain_result(f"已提交重绘任务 {task_id}.")
        except (ValueError, GenerationError) as exc:
            yield event.plain_result(str(exc))

    @filter.command("nai参数")
    async def cmd_parameters(self, event: AstrMessageEvent):
        snapshot = self._state(event).last_request
        if not snapshot:
            yield event.plain_result("当前会话没有历史生图参数")
            return
        seed = snapshot.get("seed")
        text = (
            f"上次实际请求\n模型: {snapshot['model']}\n尺寸: {snapshot['width']}x{snapshot['height']}"
            f" | 步数: {snapshot['steps']} | CFG: {snapshot['scale']}"
            f" | CFG Rescale: {snapshot.get('cfg_rescale', 0)}"
            f"\n采样器: {snapshot.get('sampler', '')} | 噪声调度: {snapshot.get('noise_schedule', '')}"
            f"\n种子: {seed if seed is not None else '随机'} | SMEA: {snapshot.get('sm', False)}"
            f" | 动态 SMEA: {snapshot.get('sm_dyn', False)}"
            f"\n正向: {snapshot['prompt']}\n负面: {snapshot['negative_prompt']}"
        )
        negatives = snapshot.get("character_negative_prompts", ())
        positions = snapshot.get("character_positions", ())
        for index, role in enumerate(snapshot.get("character_prompts", ())):
            text += f"\n角色{index + 1}: {role}"
            if negatives and negatives[index]:
                text += f"\n角色{index + 1}负面: {negatives[index]}"
            if any(positions):
                x, y = positions[index] or (0.5, 0.5)
                text += f"\n角色{index + 1}坐标: {x:g}, {y:g}"
        for start in range(0, len(text), 1800):
            yield event.plain_result(text[start : start + 1800])

    @filter.command("nai取消")
    async def cmd_cancel(self, event: AstrMessageEvent, task_id: str = ""):
        count = await self.queue.cancel(self._key(event), task_id.strip())
        if count:
            yield event.plain_result(f"已取消 {count} 个本地任务; 已提交的任务仍可能计费.")
        else:
            yield event.plain_result("当前没有你的待处理任务")

    @filter.command("nai任务")
    async def cmd_tasks(self, event: AstrMessageEvent):
        jobs = self.store.jobs(self._key(event), limit=8)
        rejected = self.store.get("rejected:" + self._key(event), "")
        yield event.plain_result(
            "\n".join(
                f"{j['id']} | {j['request']['model']} | {LABELS.get(j['state'], j['state'])}"
                + (f" | HTTP {j['http_status']}" if j.get("http_status") else "")
                + (f" | 请求编号 {j['request_id']}" if j.get("request_id") else "")
                + (f" | {j['generation_error']}" if j.get("generation_error") else "")
                for j in jobs
            )
            + (f"\n上次未提交: {rejected}" if rejected else "")
            or "当前没有生图任务"
        )

    @filter.command("nai取图")
    async def cmd_retrieve(self, event: AstrMessageEvent, task_id: str):
        job = self.store.job(task_id.strip(), self._key(event))
        if not job or not self.store.image_path(job["id"]).is_file():
            yield event.plain_result("未找到可取回的图片, 请用 /nai任务 查看任务编号.")
            return
        if job["state"] in ACTIVE:
            yield event.plain_result("任务正在处理, 请稍后取图.")
            return
        if job.get("apng_cover_id"):
            path = self.store.apng_path(job["id"])
            if not path.is_file():
                yield event.plain_result("未找到该任务的 APNG 文件")
                return
            event.should_call_llm(True)
            try:
                await self._send_apng_file(
                    job["umo"], path, f"nai-{job['id']}-apng.png", job.get("onebot_self_id", "")
                )
            except (GenerationError, OSError, RuntimeError) as exc:
                yield event.plain_result(
                    str(exc) if isinstance(exc, GenerationError) else "发送 APNG 文件失败"
                )
            return
        data = await asyncio.to_thread(self.store.image_path(job["id"]).read_bytes)
        try:
            if forward_sender := self._qq_forward_sender(event):
                event.should_call_llm(True)
                await self._send_qq_forward(event.unified_msg_origin, forward_sender, data)
            else:
                yield event.chain_result([Image.fromBytes(data)])
        except (ValueError, GenerationError) as exc:
            yield event.plain_result(str(exc))

    @filter.command("nai帮助")
    async def cmd_help(self, event: AstrMessageEvent):
        yield event.plain_result(
            "图生图: 附图或引用图片 + /nai图生图 描述 --model nai5\n"
            "--ref 自动选择开启「支持精准参考」的原生生图站。\n"
            "附图或引用图片后发送 /nai5 描述 --ref 角色＋风格\n"
            "多图参考可发 /nai5 描述 --参考 1 --ref 角色 2，也可指定 --ref 服装 3。图片按附图在前、引用图在后的顺序编号。\n"
            "--角色 后面 10 个字符以内查角色库，超过 10 个字符直接用作临时提示词。长 ID 请用 --角色ID。\n"
            "临时角色从 1 连续编号，例如 /nai5 花园喝茶 --角色1 蓝发女仆 --角色2 金发魔法师。短描述也适用。\n"
            f"每张图的独立角色上限为 NAI 4.5 {CHARACTER_LIMITS['nai4']} 人、NAI 5 {CHARACTER_LIMITS['nai5']} 人。\n"
            "角色负面词和坐标仅原生站支持。例如 --角色1 金发女生 --负面1 glasses --坐标1 0.25,0.5。坐标范围 0–1。\n"
            "参考类型有角色、风格、角色＋风格。NAI 5 还支持服装。\n"
            "QQ 可在描述里 @ 用户，把头像分别用作角色外观参考。需要支持图片的翻译模型。\n"
            "/nai4、/nai5、/nai生图: 附图自动图生图; 引用图片先生成提示词再文生图\n"
            "--strength 0.6 --noise 0.1; 多图用 --image 1 选择; --图改 强制走图生图\n"
            "附图或引用图片后，可以只发 /nai5 --图改，省略画面描述。\n"
            "图生图默认按底图匹配最近的合法尺寸，可用 --size 指定，底图按比例居中裁剪。\n"
            "步数支持 1-28; /nai重绘 沿用上次参考图重新生成\n"
            "插件配置可开启「QQ 生图结果用聊天记录发送」。补发已生成的图片请用 /nai取图 任务编号。\n"
            "工作区的「APNG 伪装」可设置封面。工作区和插件配置均可开启默认伪装，也可用 --伪装 单次启用。\n"
            "附上或引用已有图片后，发送 /nai5 --伪装 直接封装成 APNG。\n"
            "附上或引用 APNG 文件后，发送 --还原 即可提取普通 PNG。\n"
            "附上或引用 NovelAI 原 PNG 后，发送 /nai5 --反推 查看提示词和生成参数。\n"
            "/nai排行 日|周|总: 查看生图排行榜，默认总榜\n"
            "单次锁定生图站: /nai5 描述 --生站 站点ID。省略时每次从首选站开始，明确未受理才切换。\n"
            "/nai预设 帮助 查看添加、修改、删除共享预设的用法（管理员）。\n"
            "Nai系列生图\n/nai4 描述 或 /nai5 描述\n批量: /3nai4 描述 或 /3nai5 描述\n选项放描述后: --count 3 --preset 名称 --raw --size 832x1216 --steps 23 --scale 5 --model 完整模型名\n/预设 nai4|nai5 名称 (none 关闭预设)\n/nai预设 [nai4|nai5] [页码]: 查看图册, 不产生生图费用\n/nai预设展示 [nai4|nai5] 名称 + 附图/引用图: 设置展示图(管理员)\n/nai预设试画 [nai4|nai5] 名称: 生成并保存样图(付费, 管理员)\n/nai模型 完整名 + /nai生图 描述\n/nai状态 /nai重绘 /nai任务\n/nai取消 [任务编号]: 取消自己当前会话的任务\n/nai取图 任务编号: 重新发送已保存图片, 不重新生图\n设置按当前用户和会话分别保存, 两模型预设互不影响."
        )

    async def library_as_tool(self, event, action, kwargs):
        """Return catalog or save results to the LLM so it can continue the turn.

        Args:
            event: The conversation event and the identity of the requesting user.
            action: Catalog lookup or character creation.
            kwargs: Arguments supplied by the registered tool.

        Returns:
            A tool result that the model can use before generating an image.
        """
        if event.get_extra("_nai_completion", False) or not self.config.get("enable_llm_tool"):
            return "聊天生图工具未启用或本轮已结束。"
        try:
            self._check_access(event)
            if action == "list":
                return list_options(
                    self, event, self._llm_family(), kwargs.get("query", ""), kwargs.get("page", 1)
                )
            if action == "save":
                return save_character(
                    self,
                    event,
                    kwargs.get("character_id"),
                    kwargs.get("description"),
                    scope=kwargs.get("scope", "personal"),
                )
            raise ValueError("未知的角色库操作")
        except ValueError as exc:
            return f"未完成：{exc}"
        except (OSError, sqlite3.Error) as exc:
            logger.warning("[NaiSeries] library access failed: %s", type(exc).__name__)
            return "角色库暂时不可用，请稍后重试。"

    def _tool_generation_flags(self, event, family, args):
        """Map LLM tool arguments to the flags used by the generation pipeline.

        Args:
            event: Event supplying the user identity and image attachments.
            family: Configured model family.
            args: Structured generation or edit tool arguments.

        Returns:
            Validated options for a single generation request.

        Raises:
            ValueError: An option is invalid or incompatible with the reference mode.
        """
        flags = {"preset": self._llm_preset(family, args.get("preset"))}
        if "size" in args:
            if not isinstance(args["size"], str):
                raise ValueError("尺寸请填写尺寸名称或 宽x高")
            width, height = resolve_size(args["size"].strip())
            flags["size"] = f"{width}x{height}"
        for key in ("steps", "scale", "strength", "noise", "reference_strength"):
            if key not in args:
                continue
            value = args[key]
            if type(value) not in (int, float) or (key == "steps" and type(value) is not int):
                raise ValueError(f"{key} 的数值格式无效")
            flags["ref-strength" if key == "reference_strength" else key] = value
        if "character_id" in args:
            flags["character_prompts"] = (character_prompt(self, event, args["character_id"]),)

        mode = args.get("reference_mode", "precise" if "reference_type" in args else "auto")
        if mode not in ("auto", "img2img", "describe", "precise"):
            raise ValueError("reference_mode 应为 auto、img2img、describe 或 precise")
        if args.get("_img2img"):
            if mode not in ("auto", "img2img"):
                raise ValueError("编辑工具只支持图生图，普通或精准参考请使用生图工具")
            mode = "img2img"
        for key in ("image_index", "reference_index"):
            if key in args and (type(args[key]) is not int or not 1 <= args[key] <= 16):
                raise ValueError(f"{key} 应为 1–16 的图片序号")
        image = str(args["image_index"]) if "image_index" in args else None
        if mode == "precise":
            if (
                not isinstance(args.get("reference_type"), str)
                or not args["reference_type"].strip()
            ):
                raise ValueError("精准参考需要指定 reference_type")
            flags["ref"] = args["reference_type"].strip()
            if "reference_index" in args:
                flags["ref_index"] = str(args["reference_index"])
                if image is not None:
                    flags["参考"] = image
            elif image is not None:
                flags["ref_index"] = image
        else:
            if any(k in args for k in ("reference_type", "reference_index", "reference_strength")):
                raise ValueError("精准参考参数需要使用 precise 模式")
            if mode == "describe":
                flags["参考"] = image
            elif image is not None:
                flags["image"] = image
            if mode == "img2img":
                flags["img2img"] = True
        return flags

    async def generate_as_tool(self, event, family, kwargs):
        if event.get_extra("_nai_completion", False):
            return None
        event.set_extra("_nai_silent", True)
        event.clear_result()
        if not self.config.get("enable_llm_tool", False):
            return None
        claim = None
        try:
            self._check_access(event)
            family = self._llm_family()
            requested_count = kwargs.get("count", 1)
            if type(requested_count) is not int and not (
                isinstance(requested_count, str) and requested_count.strip().isdigit()
            ):
                raise ValueError("生图数量必须是整数")
            count = self._count(requested_count)
            prompt = kwargs.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
                raise ValueError("请提供 1-12000 字符的画面描述")
            flags = self._tool_generation_flags(event, family, kwargs)
            # The auto and edit tools can select the same attachment in one turn.
            options = {"strength": 0.6, "noise": 0.1, **flags}
            options.pop("img2img", None)
            signature = hashlib.sha256(
                json.dumps([family, prompt, count, options], sort_keys=True).encode()
            ).hexdigest()
            submitted = event.get_extra("_nai_submitted", {})
            if signature in submitted:
                return None
            # Reserve before any await so parallel calls cannot enqueue twice.
            submitted[signature] = "preparing"
            event.set_extra("_nai_submitted", submitted)
            claim = (submitted, signature)
            flags = await self._reference_flags(event, self._model(family), prompt, flags)
            task_id = self._submit(
                event,
                self._model(family),
                prompt,
                flags=flags,
                silent=True,
                count=count,
                completion=await self._completion_target(event),
                origin="tool",
            )
            submitted[signature] = task_id
            event.set_extra("_nai_submitted", submitted)
            self.store.put("rejected:" + self._key(event), "")
        except (ValueError, GenerationError) as exc:
            event.set_extra("_nai_rejected", str(exc))
            self.store.put("rejected:" + self._key(event), str(exc))
            logger.warning("[NaiSeries] tool rejected: %s", exc)
            if not event.get_extra("_nai_rejection_sent", False):
                event.set_extra("_nai_rejection_sent", True)
                try:
                    await self._send(event.unified_msg_origin, [Plain(f"这次没能开始画: {exc}")])
                except Exception:
                    logger.warning("[NaiSeries] rejection notification failed")
        except Exception:
            logger.warning("[NaiSeries] tool submission failed")
        finally:
            if claim and claim[0].get(claim[1]) == "preparing":
                claim[0].pop(claim[1], None)
        # AstrBot treats None as a direct-result tool and ends the agent loop.
        return None
