"""Optional tools registered only when enabled in plugin configuration."""

from typing import Any

from astrbot.core.agent.tool import FunctionTool
from pydantic.dataclasses import dataclass

from .models import REFERENCE_TYPE_LABELS, reference_strength_max, reference_types


@dataclass
class NaiImageTool(FunctionTool):
    plugin: Any = None
    family: str = "nai4"
    editing: bool = False

    async def call(self, context, **kwargs):
        if self.editing:
            kwargs["_img2img"] = True
        return await self.plugin.generate_as_tool(context.context.event, self.family, kwargs)


@dataclass
class NaiLibraryTool(FunctionTool):
    plugin: Any = None
    action: str = "list"

    async def call(self, context, **kwargs):
        return await self.plugin.library_as_tool(context.context.event, self.action, kwargs)


def make_tools(plugin):
    """Build the tools for the configured model family.

    Args:
        plugin: Plugin instance used for configuration and tool dispatch.

    Returns:
        Generation, editing, catalog lookup and character saving tools.
    """
    family = plugin._llm_family()
    try:
        model = plugin._model(family)
    except ValueError:
        model = ""
    supported_refs = reference_types(model) if model else ()
    max_count = max(1, min(8, int(plugin.config.get("batch_max_count", 4))))
    description = (
        f"仅当用户明确要求用 NAI 画图时调用。当前配置为 {model or family}，无需用户提供模型名。"
        "正向 prompt 使用英文 Danbooru 风格标签和必要的简短英文短语，以英文逗号分隔。"
        "忠实保留主体及数量、指定外观和衣着、动作与对象关系、场景和细节。"
        "数量、位置、否定与约束必须保留。保留用户给出的英文标签，非标准标签可用简短英文短语表达。"
        "画师串和负面词由插件按预设处理。可以补充适合的镜头角度、光照、通用画风和质量词。"
        "用户指定预设或已保存角色而当前选项不明确时，先用 nai_list_options 查询，再传入找到的 ID。"
        f"count 按用户要求填写 1–{max_count}，默认 1。超过上限时说明限制。"
        "图片在后台发送。一次生图请求只提交一次，无需发送进度或轮询。"
    )
    common_properties = {
        "prompt": {
            "type": "string",
            "description": (
                "英文 NAI 正向 tags 和短语，以英文逗号分隔，保留用户指定的所有内容。"
                "画师名由预设处理。示例：2 cats, playing with a ball, by the window, soft lighting"
            ),
        },
        "count": {
            "type": "integer",
            "description": "用户要求的图片张数，默认 1",
            "minimum": 1,
            "maximum": max_count,
        },
        "preset": {
            "type": "string",
            "description": "预设 ID 或名称。传 none 本次不使用预设，省略沿用聊天生图配置",
        },
        "size": {
            "type": "string",
            "description": "尺寸名称（如竖图、横图、方图）或宽x高（如 832x1216），省略沿用默认设置",
        },
        "steps": {
            "type": "integer",
            "minimum": 1,
            "maximum": 28,
            "description": "采样步数，省略沿用默认设置",
        },
        "scale": {
            "type": "number",
            "minimum": 1,
            "maximum": 20,
            "description": "提示词引导强度（CFG），省略沿用默认设置",
        },
        "image_index": {
            "type": "integer",
            "minimum": 1,
            "maximum": 16,
            "description": "图片从 1 编号，本轮消息中的图片在前，引用图在后。多图时按用户指定选择",
        },
        "strength": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "图生图重绘强度，越大改动越大，默认 0.6",
        },
        "noise": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "图生图的额外噪声，默认 0.1",
        },
    }
    modes = ["auto", "describe", "img2img"]
    mode_description = (
        "auto 无图时文生图，有附图或引用图时图生图。"
        "describe 先用图片理解提取内容，再文生图。img2img 用选定图片重绘。"
    )
    precise_description = ""
    if supported_refs:
        modes.append("precise")
        mode_description += "precise 使用原生精准参考，需要 reference_type。"
        precise_description = (
            "用户要求精准参考时选择 precise。普通参考与精准参考可以分别使用两张图。"
        )
    generation_properties = {
        **common_properties,
        "reference_mode": {
            "type": "string",
            "enum": modes,
            "description": mode_description,
        },
    }
    if supported_refs:
        generation_properties.update(
            reference_type={
                "type": "string",
                "enum": [REFERENCE_TYPE_LABELS[code] for code in supported_refs],
                "description": "精准参考类型，仅用于 reference_mode=precise",
            },
            reference_index={
                "type": "integer",
                "minimum": 1,
                "maximum": 16,
                "description": (
                    "选择精准参考图片。只传此字段或只传 image_index 时仅使用精准参考。"
                    "两者都传时，image_index 是普通参考图，reference_index 是另一张精准参考图。"
                ),
            },
            reference_strength={
                "type": "number",
                "minimum": 0,
                "maximum": reference_strength_max(model),
                "description": "精准参考强度，默认 1。仅用于 reference_mode=precise",
            },
            character_id={
                "type": "string",
                "description": "文生图使用的已保存角色 ID。可先用 nai_list_options 查询。图生图时省略",
            },
        )
    return [
        NaiImageTool(
            name=f"{family}_generate_image",
            family=family,
            plugin=plugin,
            description=(
                "用户要求参考图片内容时使用 describe。"
                f"{precise_description}"
                "参考图片只取本轮附图、引用或合并转发中的图片。多图时按用户指定编号，"
                "缺图或选择不明确时请用户补充。" + description
            ),
            parameters={
                "type": "object",
                "properties": generation_properties,
                "required": ["prompt"],
                "additionalProperties": False,
            },
        ),
        NaiImageTool(
            name=f"{family}_edit_image",
            family=family,
            plugin=plugin,
            editing=True,
            description=(
                "使用 NAI 图生图重绘附图、引用或合并转发中的图片。"
                "prompt 描述修改后的完整画面。多图时按用户指定编号，缺图或选择不明确时请用户补充。"
                "仅参考画面内容时，用生图工具的 describe 模式。" + description
            ),
            parameters={
                "type": "object",
                "properties": common_properties,
                "required": ["prompt"],
                "additionalProperties": False,
            },
        ),
        NaiLibraryTool(
            name="nai_list_options",
            plugin=plugin,
            description=(
                "查询当前可用的 NAI 模型、预设、角色、尺寸和精准参考类型。"
                "需要预设或角色 ID 时按名称或 ID 搜索。使用返回的 next_page 查看下一页。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "maxLength": 100,
                        "description": "预设或角色的名称或 ID，可省略",
                    },
                    "page": {"type": "integer", "minimum": 1, "description": "结果页码，默认 1"},
                },
                "additionalProperties": False,
            },
        ),
        NaiLibraryTool(
            name="nai_save_character",
            plugin=plugin,
            action="save",
            description=(
                "用户明确要求保存现有角色，或要求你设计新角色并加入角色库时调用。"
                "将角色的外观、衣着和辨识特征保存为可复用描述。"
                "默认存入用户个人角色库。只有用户明确要求共享时才指定 shared，需管理员权限。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "character_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 64,
                        "description": "便于查找和引用的角色 ID，可用文字、数字、下划线、点或连字符",
                    },
                    "description": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                        "description": "忠实描述角色的可复用英文 NAI 标签或短语，保留用户指定的特征",
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["personal", "shared"],
                        "description": "个人或共享角色库，默认 personal",
                    },
                },
                "required": ["character_id", "description"],
                "additionalProperties": False,
            },
        ),
    ]
