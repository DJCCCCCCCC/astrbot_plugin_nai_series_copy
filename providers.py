"""Automatic routing for OpenAI Images-compatible and official NovelAI APIs."""

from __future__ import annotations

import asyncio
import base64
import io
import ipaddress
import json
import re
import secrets
import zipfile
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlparse

import aiohttp
from PIL import Image as PILImage

from .models import GenerationRequest, model_family, normalize_model


class GenerationError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, request_id: str = ""):
        super().__init__(message)
        self.message = message
        self.status = status
        self.request_id = request_id


def response_error(response, body=b""):
    # Only persist a validated correlation ID, never an untrusted error body.
    request_id = response.headers.get("X-Request-Id", "") or response.headers.get(
        "X-Oneapi-Request-Id", ""
    )
    upstream = ""
    try:
        error = json.loads(body).get("error", {})
        if isinstance(error, dict):
            request_id = request_id or str(error.get("request_id", ""))
            match = re.fullmatch(
                r"NAI upstream HTTP ([1-5][0-9]{2}); not retried", str(error.get("message", ""))
            )
            if match:
                upstream = f", 上游 HTTP {match[1]}"
    except (ValueError, AttributeError):
        pass
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", request_id):
        request_id = ""
    message = f"图片接口 HTTP {response.status}" + upstream
    if request_id:
        message += f", 请求编号 {request_id}"
    return GenerationError(message + "; 未自动重试", response.status, request_id)


def image_parameters(request):
    if request.precise_reference_type:
        if not request.precise_reference_image:
            raise GenerationError("精准参考图不可用, 未提交生图")
        return {
            "director_reference_descriptions": [
                {
                    "caption": {
                        "base_caption": request.precise_reference_type,
                        "char_captions": [],
                    },
                    "legacy_uc": False,
                }
            ],
            "director_reference_images": [request.precise_reference_image],
            "director_reference_strength_values": [request.precise_reference_strength],
            # V5 sends zero secondary strength without a separate fidelity setting.
            "director_reference_secondary_strength_values": [0.0],
            "director_reference_information_extracted": [1.0],
        }
    if request.action != "img2img":
        return {}
    if not request.image:
        raise GenerationError("参考图未就绪, 未提交生成")
    return {"image": request.image, "strength": request.strength, "noise": request.noise}


@dataclass(frozen=True)
class GeneratedImage:
    data: bytes
    mime: str = "image/png"


async def read_limited(response, limit=32 * 1024 * 1024):
    data = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        data.extend(chunk)
        if len(data) > limit:
            raise GenerationError("图片接口响应超出大小限制")
    return bytes(data)


class PublicResolver(aiohttp.resolver.DefaultResolver):
    async def resolve(self, host, port=0, family=0):
        records = await super().resolve(host, port, family)
        if any(not ipaddress.ip_address(record["host"]).is_global for record in records):
            raise GenerationError("图片下载地址不得指向内网")
        return records


async def download_image(url, timeout):
    parsed = urlparse(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise GenerationError("图片下载地址无效")
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        address = None
    if address and not address.is_global:
        raise GenerationError("图片下载地址不得指向内网")
    try:
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(resolver=PublicResolver()), timeout=timeout
        ) as session:
            async with session.get(url, allow_redirects=False) as response:
                if response.status != 200:
                    raise GenerationError(f"图片 URL 下载失败: HTTP {response.status}; 未重新生成")
                return await read_limited(response, 24 * 1024 * 1024)
    except asyncio.TimeoutError as exc:
        raise GenerationError("图片 URL 下载超时; 未重新生成") from exc
    except aiohttp.ClientError as exc:
        raise GenerationError("图片 URL 下载失败: 网络连接错误; 未重新生成") from exc


def _validate_image(data: bytes, *, formats: tuple[str, ...] = ("PNG", "JPEG", "WEBP")) -> None:
    if len(data) > 24 * 1024 * 1024:
        raise GenerationError("图片超出大小限制")
    try:
        with PILImage.open(io.BytesIO(data), formats=formats) as image:
            if image.width * image.height > 24000000:
                raise ValueError("Invalid image dimensions or format")
            image.load()
    except (OSError, ValueError, PILImage.DecompressionBombError) as exc:
        raise GenerationError("服务商返回的内容不是有效图片") from exc


def openai_response_objects(body: bytes, content_type: str = "") -> list[dict]:
    """Decode JSON or SSE independently of the requested transport mode."""
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GenerationError("接口返回格式无法识别") from exc
    is_sse = "event-stream" in content_type.lower() or text.lstrip().startswith(
        ("data:", "event:", ":")
    )
    if not is_sse:
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise GenerationError("接口返回格式无法识别: 不是有效 JSON 或 SSE") from exc
        if not isinstance(data, dict):
            raise GenerationError("接口返回格式无法识别: JSON 应为对象")
        return [data]

    events = []
    fields = []

    def flush():
        if not fields:
            return
        payload = "\n".join(fields).strip()
        fields.clear()
        if not payload or payload == "[DONE]":
            return
        try:
            data = json.loads(payload)
        except ValueError as exc:
            raise GenerationError("接口 SSE 返回格式无法识别: 事件不是有效 JSON") from exc
        if not isinstance(data, dict):
            raise GenerationError("接口 SSE 返回格式无法识别: 事件应为对象")
        events.append(data)

    for line in text.splitlines():
        if not line.strip():
            flush()
        elif line.startswith("data:"):
            fields.append(line[5:].lstrip(" "))
    flush()
    if not events:
        raise GenerationError("接口 SSE 返回里没有内容")
    return events


def chat_content_parts(content: Any) -> tuple[str, list[str]]:
    """Return text and explicit image URLs from chat multimodal content."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise GenerationError("接口返回格式无法识别: content 应为文本或数组")
    text, urls = [], []
    for part in content:
        if isinstance(part, str):
            text.append(part)
        elif isinstance(part, dict):
            if isinstance(part.get("text"), str):
                text.append(part["text"])
            image_url = part.get("image_url", part.get("url"))
            if isinstance(image_url, dict):
                image_url = image_url.get("url")
            if isinstance(image_url, str) and image_url:
                urls.append(image_url)
        else:
            raise GenerationError("接口返回格式无法识别: content 数组条目无效")
    return "".join(text), urls


def markdown_image_values(text: str) -> list[str]:
    """Extract image destinations while respecting balanced URL parentheses."""
    values = []
    marker = re.compile(r"!\[[^\]]*\]\(")
    for match in marker.finditer(text):
        position = match.end()
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            continue
        if text[position] == "<":
            end = text.find(">", position + 1)
            if end < 0:
                continue
            value = text[position + 1 : end]
            position = end + 1
        else:
            start = position
            depth = 0
            while position < len(text):
                char = text[position]
                if char == "(":
                    depth += 1
                elif char == ")":
                    if depth == 0:
                        break
                    depth -= 1
                elif char.isspace() and depth == 0:
                    break
                position += 1
            value = text[start:position]
        if not (value.startswith(("http://", "https://", "data:image/"))):
            continue
        values.append(value)
    return values


class OpenAIImagesProvider:
    request_mode = "openai"
    supports_precise_reference = False

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        timeout: int = 300,
        use_stream: bool = False,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.use_stream = use_stream

    async def _parse_image_value(
        self, value: str, timeout: aiohttp.ClientTimeout
    ) -> GeneratedImage:
        if not isinstance(value, str) or not value.strip():
            raise GenerationError("图片返回格式无法识别: 图片字段应为非空文本")
        value = value.strip()
        if value.startswith("data:"):
            match = re.fullmatch(r"data:image/[\w.+-]+;base64,([A-Za-z0-9+/=]+)", value)
            if not match:
                raise GenerationError("图片 data URI 格式无法识别")
            value = match[1]
        if value.startswith(("http://", "https://")):
            try:
                raw = await download_image(value, timeout)
            except GenerationError as exc:
                raise GenerationError(f"图片 URL 下载失败: {exc.message}") from exc
            except (ValueError, TypeError) as exc:
                raise GenerationError("图片 URL 下载失败: 地址格式无效") from exc
        else:
            try:
                raw = base64.b64decode(value, validate=True)
            except (ValueError, TypeError) as exc:
                raise GenerationError("图片 Base64 格式无法识别") from exc
        await asyncio.to_thread(_validate_image, raw)
        return GeneratedImage(raw)

    async def _parse_response(
        self, body: bytes, content_type: str, timeout: aiohttp.ClientTimeout
    ) -> list[GeneratedImage]:
        values = []
        texts: dict[int, list[str]] = {}
        recognized = False
        for data in openai_response_objects(body, content_type):
            if data.get("error") or data.get("event_type") == "error":
                raise GenerationError("图片接口返回上游错误; 未自动重新生成")
            if "data" in data:
                recognized = True
                if not isinstance(data["data"], list):
                    raise GenerationError("图片返回格式无法识别: data 应为数组")
                for item in data["data"]:
                    if not isinstance(item, dict):
                        raise GenerationError("图片返回格式无法识别: data 数组条目无效")
                    value = item.get("b64_json") or item.get("url")
                    if value:
                        values.append(value)
            if data.get("type") == "image_generation.completed":
                recognized = True
                value = data.get("b64_json")
                if value:
                    values.append(value)
            # Some relays expose NovelAI final-image events directly.
            if "image" in data:
                recognized = True
                if data.get("final") is not False and data.get("event_type") != "intermediate":
                    values.append(data["image"])
            if "choices" in data:
                recognized = True
                if not isinstance(data["choices"], list):
                    raise GenerationError("图片返回格式无法识别: choices 应为数组")
                for choice in data["choices"]:
                    if not isinstance(choice, dict):
                        raise GenerationError("图片返回格式无法识别: choices 数组条目无效")
                    message = choice.get("message", choice.get("delta", {}))
                    if not isinstance(message, dict):
                        raise GenerationError("图片返回格式无法识别: message 应为对象")
                    text, urls = chat_content_parts(message.get("content"))
                    index = choice.get("index", 0)
                    if type(index) is not int:
                        raise GenerationError("图片返回格式无法识别: choice 编号无效")
                    texts.setdefault(index, []).append(text)
                    values.extend(urls)
        for parts in texts.values():
            text = "".join(parts)
            values.extend(markdown_image_values(text))
            for value in re.findall(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+", text):
                if value not in values:
                    values.append(value)
        if not recognized:
            raise GenerationError("图片接口返回格式无法识别")
        if not values:
            raise GenerationError("图片接口返回里没有图片")
        images = []
        for value in values:
            images.append(await self._parse_image_value(value, timeout))
        return images

    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        base = f"{self.base_url.removesuffix('/v1')}/v1"
        if request.precise_reference_type:
            raise GenerationError("该图片线路未启用精准参考")
        if request.has_character_options:
            raise GenerationError("角色负面词和自定义坐标需要 NovelAI 原生生图站")
        url = f"{base}/images/generations"
        prompt = request.prompt
        if request.character_prompts:
            prompt += "\n\n" + "\n".join(
                f"Character {index}: {caption}"
                for index, caption in enumerate(request.character_prompts, 1)
            )
        payload = {
            "model": request.model,
            "prompt": prompt,
            "negative_prompt": request.negative_prompt,
            "size": request.size,
            "n": 1,
            "response_format": "b64_json",
            "steps": request.steps,
            "scale": request.scale,
            "sampler": request.sampler,
            "noise_schedule": request.noise_schedule,
            "cfg_rescale": request.cfg_rescale,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.sm:
            payload.update(sm=True, sm_dyn=request.sm_dyn)
        payload["stream"] = self.use_stream
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        if request.action == "img2img":
            payload.update(action=request.action, **image_parameters(request))
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                async with session.post(url, json=payload, headers=headers) as response:
                    body = await read_limited(response)
                    if response.status != 200:
                        raise response_error(response, body)
                    return await self._parse_response(
                        body, response.headers.get("content-type", "").lower(), timeout
                    )
            except asyncio.TimeoutError as exc:
                raise GenerationError(f"{self.name} 图片请求超时") from exc
            except aiohttp.ClientError as exc:
                raise GenerationError("图片网络请求失败, 未自动重试以避免重复计费") from exc
            except (ValueError, TypeError) as exc:
                raise GenerationError("图片接口返回了无效数据") from exc


class OfficialNovelAIProvider:
    request_mode = "native"

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        timeout: int = 300,
        *,
        supports_precise_reference: bool = True,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.supports_precise_reference = supports_precise_reference

    async def generate(self, request: GenerationRequest) -> list[GeneratedImage]:
        url = f"{self.base_url}/ai/generate-image"
        captions = []
        negative_captions = []
        for prompt, negative, position in zip(
            request.character_prompts,
            request.character_negative_prompts,
            request.character_positions,
            strict=True,
        ):
            x, y = position or (0.5, 0.5)
            # V4.5 uses a 5x5 grid. V5 accepts the original normalized positions.
            if position and model_family(request.model) == "nai4":
                x, y = ((2 * min(int(axis * 5), 4) + 1) / 10 for axis in position)
            centers = [{"x": x, "y": y}]
            captions.append({"char_caption": prompt, "centers": centers})
            negative_captions.append({"char_caption": negative, "centers": centers})
        payload = {
            "input": request.prompt,
            "model": request.model,
            "action": request.action,
            "parameters": {
                "width": request.width,
                "height": request.height,
                "scale": request.scale,
                "sampler": request.sampler,
                "steps": request.steps,
                "n_samples": 1,
                "noise_schedule": request.noise_schedule,
                "ucPreset": 3,
                "qualityToggle": request.quality,
                "negative_prompt": request.negative_prompt,
                "seed": request.seed if request.seed is not None else secrets.randbelow(2**32),
                "sm": request.sm,
                "sm_dyn": request.sm_dyn,
                "params_version": 4
                if normalize_model(request.model).startswith("nai-diffusion-5-")
                and (
                    request.request_mode == "native"
                    or request.precise_reference_type
                    or request.character_prompts
                )
                else 3,
                "cfg_rescale": request.cfg_rescale,
                "v4_prompt": {
                    "caption": {
                        "base_caption": request.prompt,
                        "char_captions": captions,
                    },
                    "use_coords": any(request.character_positions),
                    "use_order": True,
                },
                "v4_negative_prompt": {
                    "caption": {
                        "base_caption": request.negative_prompt,
                        "char_captions": negative_captions,
                    },
                    "legacy_uc": False,
                },
            },
        }
        payload["parameters"].update(image_parameters(request))
        if request.precise_reference_type:
            payload["parameters"]["image_format"] = "png"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                async with session.post(
                    url, json=payload, headers=headers, allow_redirects=False
                ) as response:
                    body = await read_limited(response)
                    if response.status not in (200, 201):
                        raise response_error(response, body)
                    content_type = response.headers.get("content-type", "").lower()
                    if "json" in content_type or body.lstrip().startswith(b"{"):
                        return self._parse_json_image(body)
                    if "event-stream" in content_type or body.startswith(b"data:"):
                        return self._parse_sse_images(body)
                    mime = content_type.split(";", 1)[0]
                    if mime in ("image/png", "image/jpeg", "image/webp"):
                        _validate_image(body)
                        return [GeneratedImage(body, mime)]
                    try:
                        archive = zipfile.ZipFile(io.BytesIO(body))
                    except zipfile.BadZipFile as exc:
                        raise GenerationError(
                            f"{self.name} 返回内容不是 JSON, SSE, 图片或 ZIP"
                        ) from exc
                    images: list[GeneratedImage] = []
                    for item in archive.infolist():
                        if item.is_dir() or not item.filename.lower().endswith(
                            (".png", ".jpg", ".jpeg")
                        ):
                            continue
                        if item.file_size > 24 * 1024 * 1024 or len(images) >= 8:
                            raise GenerationError("图片 ZIP 超出大小限制")
                        raw = archive.read(item)
                        _validate_image(raw)
                        mime = (
                            "image/jpeg"
                            if item.filename.lower().endswith((".jpg", ".jpeg"))
                            else "image/png"
                        )
                        images.append(GeneratedImage(raw, mime))
                    if not images:
                        raise GenerationError(f"{self.name} ZIP 中没有图片")
                    return images
            except asyncio.TimeoutError as exc:
                raise GenerationError(f"{self.name} 图片请求超时") from exc
            except aiohttp.ClientError as exc:
                raise GenerationError("图片网络请求失败, 未自动重试以避免重复计费") from exc
            except (ValueError, TypeError, zipfile.BadZipFile) as exc:
                raise GenerationError("图片接口返回了无效数据") from exc

    @staticmethod
    def _decode_image(value: str) -> GeneratedImage:
        raw = base64.b64decode(value, validate=True)
        _validate_image(raw)
        return GeneratedImage(raw)

    def _parse_json_image(self, body: bytes) -> list[GeneratedImage]:
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise GenerationError(f"{self.name} JSON 响应无法解析") from exc
        encoded = data.get("image") if isinstance(data, dict) else None
        if isinstance(encoded, str) and encoded:
            return [self._decode_image(encoded)]
        if isinstance(data, dict) and isinstance(data.get("images"), list):
            images = []
            for item in data["images"]:
                encoded = item.get("image") if isinstance(item, dict) else item
                if not isinstance(encoded, str) or not encoded:
                    raise GenerationError("图片 JSON 中存在无效条目")
                images.append(self._decode_image(encoded))
            if images:
                return images
        raise GenerationError(f"{self.name} JSON 响应没有图片")

    def _parse_sse_images(self, body: bytes) -> list[GeneratedImage]:
        images: list[GeneratedImage] = []
        for line in body.splitlines():
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload in {b"[DONE]", b""}:
                continue
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            encoded = data.get("image") if isinstance(data, dict) else None
            if not isinstance(data, dict):
                raise GenerationError("图片流事件格式错误")
            if data.get("error") or data.get("event_type") == "error":
                raise GenerationError("图片流返回上游错误")
            if (
                isinstance(encoded, str)
                and encoded
                and (data.get("final") is True or data.get("event_type") == "final")
            ):
                images = [self._decode_image(encoded)]
        if not images:
            raise GenerationError(f"{self.name} SSE 响应没有图片")
        return images


class ProviderRouter:
    """Route requests through the configured sites, with optional single-site selection."""

    def __init__(self, config: dict[str, Any]):
        timeout = int(config.get("request_timeout", 300))
        self.providers: list[OpenAIImagesProvider | OfficialNovelAIProvider] = []
        self.model_overrides: dict[str, str] = {}
        self.precise_reference_models: dict[str, str] = {}
        self.xiaoan_native_sites: set[str] = set()
        self.next_index = 0
        entries = config.get("image_endpoints", [])
        self.migrated_endpoints: list[dict[str, Any]] = []
        if not entries:
            for name in ("primary", "secondary", "third"):
                url = config.get(f"{name}_base_url")
                api_key = config.get(f"{name}_api_key")
                if (
                    isinstance(url, str)
                    and url.strip()
                    and isinstance(api_key, str)
                    and api_key.strip()
                ):
                    self.migrated_endpoints.append(
                        {
                            "__template_key": "image_endpoint",
                            "id": name,
                            "base_url": url.strip(),
                            "api_key": api_key.strip(),
                            "request_mode": config.get("request_mode", "openai"),
                            "supports_precise_reference": bool(
                                config.get(f"{name}_precise_reference", False)
                            ),
                        }
                    )
            entries = self.migrated_endpoints

        names: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name, url, api_key = (
                str(entry.get(key) or "").strip() for key in ("id", "base_url", "api_key")
            )
            if not (name and url and api_key):
                continue
            name = name.lower()
            if name in names:
                raise ValueError(f"生图站 ID 重复: {name}")
            names.add(name)
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username:
                raise ValueError(f"生图站 {name} 的地址必须是有效 HTTP(S) URL")
            official = parsed.hostname == "novelai.net" or parsed.hostname.endswith(".novelai.net")
            mode = entry.get("request_mode", "openai")
            if official and entries is self.migrated_endpoints:
                entry["request_mode"] = mode = "native"
                # Legacy official routes had precise reference enabled automatically.
                entry["supports_precise_reference"] = True
            if mode == "native":
                if parsed.hostname == "api.xiaoan.site":
                    self.xiaoan_native_sites.add(name)
                base = url.rstrip("/")
                if official:
                    base = f"{parsed.scheme}://{parsed.netloc}"
                elif base.endswith("/ai/generate-image"):
                    base = base.removesuffix("/ai/generate-image")
                else:
                    base = f"{base.removesuffix('/v1')}/v1"
                self.providers.append(
                    OfficialNovelAIProvider(
                        name,
                        base,
                        api_key,
                        timeout,
                        supports_precise_reference=entry.get("supports_precise_reference") is True,
                    )
                )
            elif mode == "openai":
                self.providers.append(
                    OpenAIImagesProvider(
                        name, url, api_key, timeout, bool(config.get("use_stream"))
                    )
                )
            else:
                raise ValueError(f"生图站 {name} 的请求模式无效")
            custom_model = str(entry.get("model") or "").strip()
            if custom_model:
                self.model_overrides[name] = custom_model
            if mode == "native" and entry.get("supports_precise_reference") is True:
                reference_model = str(entry.get("precise_reference_model") or "").strip()
                if reference_model:
                    self.precise_reference_models[name] = reference_model

    @property
    def precise_reference_routes(self) -> list[str]:
        return [p.name for p in self.providers if p.supports_precise_reference]

    async def generate(
        self, request: GenerationRequest, start_route: str = "", *, site_id: str = ""
    ) -> tuple[list[GeneratedImage], str]:
        if not self.providers:
            raise GenerationError("没有配置可用的 NAI 图片连接")
        errors: list[str] = []
        selected = site_id or start_route
        precise = bool(request.precise_reference_type)
        providers = self.providers
        if selected:
            names = [p.name for p in providers]
            if selected not in names:
                raise GenerationError("指定的生图线路不可用")
            start = names.index(selected)
        else:
            start = 0 if precise else self.next_index % len(providers)
        candidates = [providers[start]] if site_id else providers[start:] + providers[:start]
        if request.has_character_options:
            candidates = [provider for provider in candidates if provider.request_mode == "native"]
            if not candidates:
                raise GenerationError("角色负面词和自定义坐标需要 NovelAI 原生生图站，未提交生图")
        if precise:
            candidates = [
                provider for provider in candidates if provider.supports_precise_reference
            ]
            if not candidates:
                if site_id:
                    raise GenerationError("指定的生图线路不支持精准参考, 未提交生图")
                raise GenerationError("没有启用精准参考的生图线路, 未提交生图")
        for provider in candidates:
            model = self.model_overrides.get(provider.name, request.model)
            if precise:
                model = self.precise_reference_models.get(provider.name, model)
            try:
                outgoing = replace(request, model=model, request_mode=provider.request_mode)
            except ValueError as exc:
                message = f"生图站 {provider.name} 的模型无法处理本次请求：{exc}"
                if site_id:
                    raise GenerationError(message) from exc
                errors.append(message)
                continue
            if (
                precise
                and outgoing.precise_reference_image
                and model_family(model) != model_family(request.model)
            ):
                # Reference image geometry depends on the resolved model family.
                from .references import normalize_image

                reference = await asyncio.to_thread(
                    normalize_image,
                    base64.b64decode(outgoing.precise_reference_image, validate=True),
                    precise=True,
                    reference_model=model,
                )
                outgoing = replace(
                    outgoing, precise_reference_image=base64.b64encode(reference).decode("ascii")
                )
            try:
                return await provider.generate(outgoing), provider.name
            except GenerationError as exc:
                errors.append(exc.message)
                # Only explicit pre-generation rejection can select another route.
                if site_id or exc.status not in (401, 403, 404):
                    raise
        raise GenerationError("所有 NAI 图片连接均失败: " + " | ".join(errors))
