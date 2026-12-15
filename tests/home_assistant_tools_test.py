"""Optional Home Assistant Core 2026.12.2 protocol test. No real devices or HA instance."""
import argparse
import asyncio
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from homeassistant.components import intent
from homeassistant.components.homeassistant import llm as home_tools
from homeassistant.components.intent import llm as intent_tools
from homeassistant.components.light import intent as light_intent, llm as light_tools
from homeassistant.components.llama_cpp import entity
from homeassistant.components.llama_cpp.api import async_validate_completions
from homeassistant.components.media_player import intent as media_intent, llm as media_tools
from homeassistant.core import Context, State
from homeassistant.helpers import llm
from openai import AsyncOpenAI, APIConnectionError


async def device_tools():
    """Use HA's handlers, selectors and OpenAPI serializer with a synthetic inventory."""
    hass = SimpleNamespace(data={}, http=Mock(), states=Mock())
    states = [State('light.desk', 'off'), State('light.ceiling', 'on'), State('media_player.tv', 'off')]
    hass.states.async_all.side_effect = lambda domain=None: [s for s in states if not domain or s.domain == domain]
    ctx = llm.LLMContext('llama_cpp', Context(), 'de', 'conversation', None, 'conversation.test')
    with patch.object(intent, 'TimerManager'), patch.object(
            intent.integration_platform, 'async_process_integration_platforms', new=AsyncMock()):
        await intent.async_setup(hass, {})
    await light_intent.async_setup_intents(hass)
    await media_intent.async_setup_intents(hass)
    with ExitStack() as stack:
        stack.enter_context(patch.object(home_tools, 'async_get_exposed_entities', return_value={}))
        for platform in (intent_tools, light_tools, media_tools):
            stack.enter_context(patch.object(platform, 'async_should_expose', return_value=True))
        return [entity._format_tool(tool, llm.selector_serializer)
                for platform in (home_tools, intent_tools, light_tools, media_tools)
                for tool in platform.async_get_tools(hass, ctx, llm.LLM_API_ASSIST).tools]


async def check(client, process):
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError('Server exited during startup')
        try:
            model = (await client.with_options(timeout=2).models.list()).data[0].id
            break
        except APIConnectionError:
            await asyncio.sleep(.2)
    else:
        raise TimeoutError('Server not ready')

    tools = await device_tools()
    assert len(tools) == 14, [tool['function']['name'] for tool in tools]
    messages = [{'role': 'user', 'content': 'Schalte die Deckenlampe aus.'}]
    request = dict(model=model, messages=messages, temperature=0, user='test-conversation')
    for stream in (False, True):
        await async_validate_completions(client, model, stream=stream)
        for count in (0, 6, 14):
            args = {'tools': tools[:count]} if count else {}
            result = await client.chat.completions.create(**request, **args, max_tokens=3000,
                                                         stream=stream)
            events = entity._transform_stream(result) if stream else entity._transform_response(result.choices[0].message)
            assert [event async for event in events]
        print(f'Home Assistant setup, chat, 6 and 14 tools passed (stream={stream})')

    # Force one known value to test the adapter independently of the model's
    # choice of device. Keep every other tool in the request.
    light = next(t['function'] for t in tools if t['function']['name'] == 'light__HassLightSet')
    light['parameters'] = {'type': 'object', 'properties': {
        'brightness': {'type': 'integer', 'minimum': 37, 'maximum': 37}}, 'required': ['brightness']}
    for stream in (False, True):
        result = await client.chat.completions.create(**request, tools=tools, stream=stream, max_tokens=128,
            tool_choice={'type': 'function', 'function': {'name': light['name']}})
        events = entity._transform_stream(result) if stream else entity._transform_response(result.choices[0].message)
        calls = [call async for event in events for call in event.get('tool_calls', [])]
        assert len(calls) == 1 and calls[0].tool_name == light['name'] and calls[0].tool_args == {'brightness': 37}
        assistant = entity.conversation.AssistantContent('conversation.test', tool_calls=calls)
        reply = entity.conversation.ToolResultContent('conversation.test', calls[0].id, light['name'],
                                                       llm.ToolResult(data={'success': True}))
        convert = entity._convert_content_to_param if stream else entity._convert_content_to_chat_message
        follow_up = await client.chat.completions.create(
            **{**request, 'messages': messages + [convert(assistant), convert(reply)]},
            tools=tools, max_tokens=3)
        assert follow_up.choices
        print(f'HA decoded tool arguments and server accepted simulated result (stream={stream})')


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [str(args.server.resolve()), '--model-dir', str(args.model_dir.resolve()),
               '--port', str(port), '--threads', '4', '--allow-unauthenticated-lan']
    with subprocess.Popen(command, env={**os.environ, 'QWEN35_API_KEY': ''}) as process:
        try:
            async with AsyncOpenAI(base_url=f'http://127.0.0.1:{port}/v1', api_key='local',
                                   max_retries=0, timeout=120) as client:
                await check(client, process)
        finally:
            process.terminate()


if __name__ == '__main__':
    asyncio.run(main())
