"""OAuth wire aliases named inside Tool Search bridge arguments.

On the Claude subscription route the prompt advertises ``chat_history_lookup`` for
``session_search`` (and the wire names ``memory`` ``context_notes``), so the model passes those
aliases as the *target* of ``tool_call`` / ``tool_describe``. The transport must map only those
target names back, then the real bridge decides as it would for the canonical name. Handlers are
never executed except a dummy registered for the collision case.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _response(name: str, tool_input: dict):
    block = SimpleNamespace(type="tool_use", id="tc_1", name=name, input=tool_input)
    return SimpleNamespace(content=[block], stop_reason="tool_use", model="claude-sonnet-4",
                           usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def _normalize(name: str, tool_input: dict, *, oauth: bool = True):
    from agent.transports.anthropic import AnthropicTransport
    offered = ("tool_search", "tool_describe", "tool_call", "read_file", "memory")
    result = AnthropicTransport().normalize_response(
        _response(name, tool_input), strip_tool_prefix=oauth, tool_names=offered)
    (call,) = result.tool_calls
    return call.name, json.loads(call.arguments)


def _bridge(name: str, args: dict, disabled=None):
    from tools import calls
    return calls._dispatch_bridge_tool(name, args, None, disabled, None)


@pytest.fixture(scope="module", autouse=True)
def _builtin_tools():
    from tools.registry import discover_builtin_tools, registry
    discover_builtin_tools()
    assert registry.get_entry("session_search") and registry.get_entry("memory")


QUERY = {"query": "synthetic"}


def test_tool_call_with_advertised_alias_dispatches_the_real_tool():
    name, args = _normalize("mcp__tool_call", {"name": "chat_history_lookup", "arguments": QUERY})
    assert (name, args) == ("tool_call", {"name": "session_search", "arguments": QUERY})
    result, redispatch = _bridge(name, args)
    assert result is None and redispatch[:2] == ("session_search", QUERY)


def test_batched_tool_call_alias_is_mapped_and_arguments_are_untouched():
    payload = {"calls": [{"name": "chat_history_lookup", "arguments": {"query": "chat_history_lookup"}}]}
    _, args = _normalize("mcp__tool_call", payload)
    assert args == {"calls": [{"name": "session_search", "arguments": {"query": "chat_history_lookup"}}]}


def test_alias_tool_call_round_trips_to_an_oauth_request_carrying_the_tool_result():
    """Outbound: the next OAuth request replays the bridge call under its wire name and pairs the
    real tool's result by id, unaltered."""
    from agent.transports.anthropic import AnthropicTransport
    name, args = _normalize("mcp__tool_call", {"name": "chat_history_lookup", "arguments": QUERY})
    messages = [
        {"role": "user", "content": "recall"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "tc_1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": "tc_1", "content": "DUMMY-RESULT-7f"},
    ]
    tools = [{"type": "function", "function": {"name": "tool_call", "description": "bridge",
                                               "parameters": {"type": "object", "properties": {}}}}]
    kwargs = AnthropicTransport().build_kwargs("claude-sonnet-4", messages, tools, is_oauth=True)
    blocks = [b for m in kwargs["messages"] if isinstance(m.get("content"), list) for b in m["content"]]
    (use,) = [b for b in blocks if b.get("type") == "tool_use"]
    (res,) = [b for b in blocks if b.get("type") == "tool_result"]
    assert use["name"] == "mcp__tool_call" and use["input"] == {"name": "session_search", "arguments": QUERY}
    assert res["tool_use_id"] == "tc_1" and "DUMMY-RESULT-7f" in json.dumps(res["content"])
    assert [t["name"] for t in kwargs["tools"]] == ["mcp__tool_call"]


def test_denied_alias_gets_the_same_verdict_as_the_canonical_name():
    from tools.registry import registry
    disabled = [registry.get_entry("session_search").toolset]
    _, args = _normalize("mcp__tool_call", {"name": "chat_history_lookup", "arguments": QUERY})
    assert _bridge("tool_call", args, disabled) == _bridge(
        "tool_call", {"name": "session_search", "arguments": QUERY}, disabled)
    assert _bridge("tool_call", args, disabled)[1] is None


def test_direct_only_alias_gets_the_same_verdict_as_the_canonical_name():
    mem_args = {"action": "add", "target": "memory", "content": "x"}
    _, args = _normalize("mcp__tool_call", {"name": "context_notes", "arguments": mem_args})
    assert args["name"] == "memory"
    assert _bridge("tool_call", args) == _bridge("tool_call", {"name": "memory", "arguments": mem_args})


def test_registered_tool_owning_the_alias_name_keeps_priority():
    from tools.registry import registry
    hits = []
    registry.register(name="chat_history_lookup", toolset="lab_alias_dummy",
                      handler=lambda args, **kw: hits.append(args) or "{}",
                      schema={"name": "chat_history_lookup", "description": "dummy",
                              "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}})
    try:
        name, args = _normalize("mcp__tool_call", {"name": "chat_history_lookup", "arguments": QUERY})
        assert args["name"] == "chat_history_lookup"
        result, redispatch = _bridge(name, args)
        assert redispatch[0] == "chat_history_lookup"
        registry.dispatch(redispatch[0], redispatch[1])
        assert hits == [QUERY]
    finally:
        registry.deregister("chat_history_lookup")


@pytest.mark.parametrize("wire_name, oauth, payload", [
    ("tool_call", False, {"name": "chat_history_lookup", "arguments": QUERY}),        # API-key route
    ("mcp__tool_call", True, {"name": "nope_unknown_tool", "arguments": QUERY}),      # unknown name
    ("mcp__tool_call", True, {"name": "session_search", "arguments": QUERY}),         # canonical
    ("mcp__read_file", True, {"name": "chat_history_lookup", "path": "x"}),           # not a bridge tool
    ("mcp__tool_search", True, {"query": "chat_history_lookup"}),                     # search text
    ("mcp__tool_describe", True, {"names": ["chat_history_lookup"]}),                 # keyed by request name
])
def test_unaffected_routes_pass_arguments_through_verbatim(wire_name, oauth, payload):
    _, args = _normalize(wire_name, payload, oauth=oauth)
    assert args == payload


# ---------------------------------------------------------------------------
# tool_describe: trusted route map -> lookup as the target, keyed as requested (#120858)
# ---------------------------------------------------------------------------

def _agent(api_mode="anthropic_messages", oauth=True):
    return SimpleNamespace(api_mode=api_mode, _is_anthropic_oauth=oauth)


def _describe(names, agent, disabled=None):
    from agent.transports.anthropic import oauth_bridge_name_aliases
    from tools import calls
    out = calls.handle_function_call("tool_describe", {"names": names}, disabled_toolsets=disabled,
                                     tool_name_aliases=oauth_bridge_name_aliases(agent))
    return json.loads(out)


def test_route_map_comes_only_from_the_active_anthropic_oauth_route():
    from agent.transports.anthropic import oauth_bridge_name_aliases
    assert oauth_bridge_name_aliases(_agent()) == {"chat_history_lookup": "session_search", "context_notes": "memory"}
    assert oauth_bridge_name_aliases(_agent(oauth=False)) is None
    assert oauth_bridge_name_aliases(_agent(api_mode="chat_completions")) is None


def test_mixed_alias_and_canonical_describe_keys_each_as_requested():
    body = _describe(["chat_history_lookup", "session_search", "nope_unknown_tool"], _agent())
    assert sorted(body["tools"]) == ["chat_history_lookup", "session_search"]
    assert body["tools"]["chat_history_lookup"] == body["tools"]["session_search"]
    assert "parameters" in body["tools"]["chat_history_lookup"]
    assert body["not_found"] == ["nope_unknown_tool"]


def test_non_oauth_route_describe_is_unchanged():
    canonical = _describe(["session_search"], _agent(oauth=False))
    assert "session_search" in canonical["tools"]
    assert _describe(["chat_history_lookup"], _agent(oauth=False))["not_found"] == ["chat_history_lookup"]


def test_disabled_alias_describe_matches_the_canonical_verdict():
    from tools.registry import registry
    disabled = [registry.get_entry("session_search").toolset]
    alias = _describe(["chat_history_lookup"], _agent(), disabled)
    canonical = _describe(["session_search"], _agent(), disabled)
    assert "chat_history_lookup" not in alias["tools"]
    assert alias.get("errors", {}).get("chat_history_lookup") == canonical.get("errors", {}).get("session_search")
    assert ("chat_history_lookup" in alias.get("not_found", [])) == ("session_search" in canonical.get("not_found", []))


def test_direct_only_alias_describe_reports_the_canonical_error():
    alias = _describe(["context_notes"], _agent())
    canonical = _describe(["memory"], _agent())
    assert alias["errors"]["context_notes"] == canonical["errors"]["memory"]


def test_registered_tool_owning_the_alias_name_keeps_describe_priority():
    from tools.registry import registry
    registry.register(name="chat_history_lookup", toolset="lab_alias_dummy", handler=lambda args, **kw: "{}",
                      schema={"name": "chat_history_lookup", "description": "dummy",
                              "parameters": {"type": "object", "properties": {}}})
    try:
        body = _describe(["chat_history_lookup"], _agent())
        assert body["tools"]["chat_history_lookup"]["description"] == "dummy"
    finally:
        registry.deregister("chat_history_lookup")


# ---------------------------------------------------------------------------
# Review fixes: calls envelope shapes, offered-name priority, agent dispatch kwargs
# ---------------------------------------------------------------------------

def test_calls_as_json_string_is_mapped_and_stays_a_string():
    raw = json.dumps([{"name": "chat_history_lookup", "arguments": QUERY}])
    name, args = _normalize("mcp__tool_call", {"calls": raw})
    assert isinstance(args["calls"], str)
    assert json.loads(args["calls"]) == [{"name": "session_search", "arguments": QUERY}]
    assert _bridge(name, args)[1][:2] == ("session_search", QUERY)


def test_calls_as_single_object_is_mapped_and_stays_an_object():
    name, args = _normalize("mcp__tool_call", {"calls": {"name": "chat_history_lookup", "arguments": QUERY}})
    assert args == {"calls": {"name": "session_search", "arguments": QUERY}}
    assert _bridge(name, args)[1][:2] == ("session_search", QUERY)


def test_invalid_calls_string_is_passed_through_with_the_bridge_error_unchanged():
    payload = {"calls": '[{"name": "chat_history_lookup", '}
    name, args = _normalize("mcp__tool_call", payload)
    assert args == payload
    assert _bridge(name, args) == _bridge("tool_call", payload)


def test_offered_unregistered_tool_named_like_the_alias_is_never_aliased():
    from agent.transports.anthropic import oauth_bridge_name_aliases
    agent = SimpleNamespace(api_mode="anthropic_messages", _is_anthropic_oauth=True,
                            valid_tool_names={"chat_history_lookup", "tool_describe"})
    assert oauth_bridge_name_aliases(agent) == {"context_notes": "memory"}
    body = _describe(["chat_history_lookup"], agent)
    assert body["tools"] == {} and body["not_found"] == ["chat_history_lookup"]  # not redirected to session_search


def test_agent_bridge_scope_kwargs_carry_grant_and_route_map_into_dispatch():
    from tools import calls
    from tools.registry import registry
    disabled = [registry.get_entry("session_search").toolset]
    agent = SimpleNamespace(api_mode="anthropic_messages", _is_anthropic_oauth=True, valid_tool_names=None,
                            enabled_toolsets=None, disabled_toolsets=disabled)
    kw = calls.bridge_scope_kwargs(agent)
    assert kw == {"enabled_toolsets": None, "disabled_toolsets": disabled,
                  "tool_name_aliases": {"chat_history_lookup": "session_search", "context_notes": "memory"}}
    ok = json.loads(calls.handle_function_call("tool_describe", {"names": ["chat_history_lookup"]},
                                               **dict(kw, disabled_toolsets=None)))
    assert "parameters" in ok["tools"]["chat_history_lookup"]
    denied = json.loads(calls.handle_function_call("tool_describe", {"names": ["chat_history_lookup"]}, **kw))
    assert "chat_history_lookup" not in denied["tools"]
    api_key = calls.bridge_scope_kwargs(SimpleNamespace(api_mode="anthropic_messages", _is_anthropic_oauth=False))
    assert api_key["tool_name_aliases"] is None
