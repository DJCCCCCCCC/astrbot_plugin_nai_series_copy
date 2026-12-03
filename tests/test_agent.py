"""Exercise the real AstrBot agent loop, including preambles and status text."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import test_behavior as behavior
from test_behavior import Event, png


@unittest.skipIf(behavior.NaiSeriesPlugin is None, "Requires AstrBot")
class AgentTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = behavior.PluginTests.asyncSetUp
    asyncTearDown = behavior.PluginTests.asyncTearDown
    finish = behavior.PluginTests.finish

    async def test_library_only_turn_can_answer_and_completion_disables_library_tools(self):
        from astrbot.core.agent.tool import ToolSet
        from astrbot.core.message.message_event_result import MessageEventResult, ResultContentType
        from astrbot_plugin_nai_series.tools import make_tools

        self.plugin.config["enable_llm_tool"] = True
        event = Event()
        context = SimpleNamespace(context=SimpleNamespace(event=event))
        tools = ToolSet(tools=make_tools(self.plugin))
        request = SimpleNamespace(func_tool=tools, system_prompt="")
        await self.plugin.silence_tool_status(event, request)
        lookup = tools.get_tool("nai_list_options")
        await self.plugin.before_tool(event, lookup, {})
        options = await lookup.call(context)
        self.assertIn("nai5", options)
        await self.plugin.agent_done(event, None, None)
        event.result = (
            MessageEventResult()
            .message("可使用预设 B")
            .set_result_content_type(ResultContentType.LLM_RESULT)
        )
        await self.plugin.silence_tool_reply(event)
        self.assertEqual(event.result.chain[0].text, "可使用预设 B")
        self.assertFalse(self.plugin.store.jobs())

        event.set_extra("_nai_completion", True)
        await self.plugin.silence_tool_status(event, request)
        self.assertTrue(tools.empty())

    async def test_real_agent_silent_background_nonstream_and_stream(self):
        from astrbot.core.agent.hooks import BaseAgentRunHooks
        from astrbot.core.agent.run_context import ContextWrapper
        from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
        from astrbot.core.agent.tool import ToolSet
        from astrbot.core.astr_agent_run_util import run_agent
        from astrbot.core.astr_agent_tool_exec import FunctionToolExecutor
        from astrbot.core.provider.entities import LLMResponse, ProviderRequest
        from astrbot.core.provider.provider import Provider
        from astrbot_plugin_nai_series.providers import GeneratedImage
        from astrbot_plugin_nai_series.tools import make_tools

        plugin = self.plugin
        plugin.config["enable_llm_tool"] = True

        class ProviderStub(Provider):
            def __init__(self, calls):
                super().__init__({}, {})
                self.sequence = calls
                self.calls = 0
                self.silent_before_call = []

            def get_current_key(self):
                return "test"

            def set_key(self, key):
                pass

            async def get_models(self):
                return ["test"]

            async def text_chat(self, **kwargs):
                name, args = self.sequence[self.calls]
                self.silent_before_call.append(bool(event.get_extra("_nai_silent")))
                self.calls += 1
                return LLMResponse(
                    role="assistant",
                    completion_text="正在画, 稍等.",
                    tools_call_name=[name],
                    tools_call_args=[args],
                    tools_call_ids=[f"nai-test-{self.calls}"],
                )

            async def text_chat_stream(self, **kwargs):
                yield LLMResponse(role="assistant", completion_text="正在画", is_chunk=True)
                yield await self.text_chat(**kwargs)

        class Hooks(BaseAgentRunHooks):
            async def on_tool_start(self, context, tool, args):
                await plugin.before_tool(context.context.event, tool, args)

            async def on_tool_end(self, context, tool, args, result):
                context.context.event.clear_result()

            async def on_agent_done(self, context, response):
                await plugin.agent_done(context.context.event, context, response)

        for streaming in [False, True]:
            for status, use_library in ((False, False), (True, False), (True, True)):
                with self.subTest(streaming=streaming, status=status, use_library=use_library):
                    event = Event()
                    event.trace = MagicMock()
                    event.is_admin = lambda: False
                    event.is_stopped = lambda: False
                    event.get_platform_name = lambda: "aiocqhttp"
                    event.get_platform_id = lambda: "QQ"
                    event.set_result = lambda value: setattr(event, "result", value)

                    async def original_stream(generator, use_fallback=False):
                        async for chain in generator:
                            await event.send(chain)

                    event.send_streaming = original_stream
                    request = ProviderRequest(
                        prompt="画猫", contexts=[], func_tool=ToolSet(tools=make_tools(plugin))
                    )
                    await plugin.silence_tool_status(event, request)
                    gate = asyncio.Event()

                    async def generate(request):
                        await gate.wait()
                        return [GeneratedImage(png())], "test"

                    plugin.router.generate.side_effect = generate
                    role_id = "stream-cat" if streaming else "cat"
                    calls = []
                    options = {"prompt": "cat"}
                    if use_library:
                        calls.extend(
                            (
                                ("nai_list_options", {}),
                                (
                                    "nai_save_character",
                                    {"character_id": role_id, "description": "white paws"},
                                ),
                            )
                        )
                        options["character_id"] = role_id
                    calls.append(("nai5_generate_image", options))
                    provider = ProviderStub(calls)
                    runner = ToolLoopAgentRunner()
                    await runner.reset(
                        provider=provider,
                        request=request,
                        run_context=ContextWrapper(context=SimpleNamespace(event=event)),
                        tool_executor=FunctionToolExecutor(),
                        agent_hooks=Hooks(),
                        streaming=streaming,
                    )
                    if streaming:
                        await event.send_streaming(
                            run_agent(runner, show_tool_use=status, show_tool_call_result=status)
                        )
                    else:
                        async for chain in run_agent(
                            runner, show_tool_use=status, show_tool_call_result=status
                        ):
                            await plugin.silence_tool_reply(event)
                            if event.get_result():
                                await event.send(event.get_result())
                    self.assertTrue(runner.done())
                    self.assertEqual(provider.calls, len(calls))
                    self.assertEqual(provider.silent_before_call, [False] * len(calls))
                    self.assertFalse(event.messages)
                    self.assertEqual(plugin.pending, 1)
                    gate.set()
                    await self.finish()
                    actual = plugin.router.generate.await_args.args[0]
                    self.assertEqual(
                        actual.character_prompts, ("white paws",) if use_library else ()
                    )
