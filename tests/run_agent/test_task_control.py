import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.task_control import (
    TASK_CONTROL_SYSTEM_GUIDANCE,
    TaskControlState,
    build_evidence_record,
    build_task_capsule,
    question_is_satisfied,
)
from run_agent import AIAgent


def _make_tool_defs(*names: str) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in names
    ]


def _mock_tool_call(name="web_search", arguments="{}", call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _mock_response(content="done", finish_reason="stop", tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


@pytest.fixture()
def agent():
    with (
        patch("run_agent.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        instance = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        instance.client = MagicMock()
        return instance


@pytest.fixture()
def agent_with_memory_tool():
    with (
        patch(
            "run_agent.get_tool_definitions",
            return_value=_make_tool_defs("web_search", "memory"),
        ),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        instance = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        instance.client = MagicMock()
        return instance


def _pr_blocker_prompt(prefix: str = "") -> str:
    stay = "别换会话。\n" if prefix else ""
    return (
        f"{prefix}{stay}"
        "继续当前任务，只做这一件事：\n"
        "查清 PR #12198 的真正阻塞项。\n\n"
        "只回答这三点：\n"
        "1. 为什么 no checks reported\n"
        "2. 为什么 mergeStateStatus 是 UNKNOWN\n"
        "3. 现在还缺什么动作才能进入可合并状态\n\n"
        "不要谈分支清理，不要复述历史背景。\n"
    )


def test_task_capsule_extracts_boundaries_and_caps_must_answer():
    capsule = build_task_capsule(
        "只做这一件事：\n"
        "查清发布阻塞。\n"
        "只回答这些问题：\n"
        "1. 第一问\n"
        "2. 第二问\n"
        "3. 第三问\n"
        "4. 第四问\n"
        "5. 第五问\n"
        "6. 第六问\n"
        "不要复述背景。\n"
        "不要谈分支清理。\n"
    )

    assert capsule is not None
    assert capsule.answer_shape == "只回答这些问题"
    assert len(capsule.must_answer) == 5
    assert capsule.must_answer[-1].startswith("Combine the remaining required answers")
    assert any(item.startswith("不要谈分支清理") for item in capsule.forbidden_expansion)


def test_build_system_prompt_includes_task_control_guidance(agent):
    prompt = agent._build_system_prompt()
    assert TASK_CONTROL_SYSTEM_GUIDANCE in prompt


def test_pr_blocker_approval_only_does_not_trigger_answer_now():
    state = TaskControlState.from_user_message(_pr_blocker_prompt(), compression_count=0)

    state.observe_tool_result(
        "web_search",
        json.dumps(
            {
                "workflow_run": {
                    "status": "action_required",
                    "message": "awaiting approval from a maintainer",
                }
            }
        ),
    )

    assert state.decision.decision == "continue"
    assert "为什么 no checks reported" in state.decision.missing_questions
    assert "为什么 mergeStateStatus 是 UNKNOWN" in state.decision.missing_questions
    assert "现在还缺什么动作才能进入可合并状态" not in state.decision.missing_questions


def test_pr_blocker_evidence_triggers_answer_now_without_merge_state_query():
    state = TaskControlState.from_user_message(_pr_blocker_prompt(), compression_count=0)

    state.observe_tool_result(
        "web_search",
        json.dumps(
            {
                "workflow_run": {
                    "status": "action_required",
                    "message": "awaiting approval from a maintainer",
                }
            }
        ),
    )
    state.observe_tool_result(
        "web_search",
        json.dumps(
            {
                "checks": {
                    "summary": "completed with no jobs",
                    "check_runs": [],
                }
            }
        ),
    )

    assert state.decision.decision == "answer_now"
    assert len(state.decision.satisfied_questions) == 3
    assert not state.decision.missing_questions


def test_answer_now_beats_restart_session_when_evidence_is_already_sufficient():
    state = TaskControlState.from_user_message(_pr_blocker_prompt(), compression_count=0)
    state.observe_tool_result(
        "web_search",
        '{"status":"action_required","message":"awaiting approval from a maintainer"}',
    )
    state.observe_tool_result(
        "web_search",
        '{"summary":"completed with no jobs","check_runs":[]}',
    )

    state.update_compression_count(12)
    assert state.decision.decision == "answer_now"


def test_why_question_is_not_satisfied_by_keyword_overlap_alone():
    evidence = [build_evidence_record("read_file", '{"summary":"the foo test failed in CI"}')]

    assert evidence[0] is not None
    assert question_is_satisfied("Investigate why test foo fails", evidence) is False
    assert question_is_satisfied("Which test failed", evidence) is True


def test_successful_timeout_evidence_does_not_increment_tool_timeout_risk():
    state = TaskControlState.from_user_message(
        "只做这一件事：\n"
        "查清为什么请求超时。\n\n"
        "只回答这一点：\n"
        "1. 为什么请求超时\n",
        compression_count=0,
    )

    state.observe_tool_result("read_file", '{"log":"app request timeout after 30s"}', tool_failed=False)
    state.observe_tool_result("read_file", '{"log":"another request timeout after 30s"}', tool_failed=False)

    assert state.hygiene.consecutive_tool_timeouts == 0
    assert state.decision.decision == "continue"


def test_same_session_override_suppresses_restart_session():
    state = TaskControlState.from_user_message(
        _pr_blocker_prompt(prefix="别换会话，继续在这条里查完。\n"),
        compression_count=12,
    )

    assert state.hygiene.user_prefers_same_session is True
    assert state.decision.decision == "continue"


def test_run_conversation_injects_task_control_context(agent):
    agent.client.chat.completions.create.return_value = _mock_response(content="done")

    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_save_session_log"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation(_pr_blocker_prompt())

    assert result["completed"] is True
    call_messages = agent.client.chat.completions.create.call_args.kwargs["messages"]
    last_user_message = next(msg for msg in reversed(call_messages) if msg["role"] == "user")
    assert "[Task Control]" in last_user_message["content"]
    assert "must_answer:" in last_user_message["content"]
    assert "explicit_answer_shape:" in last_user_message["content"]


def test_execute_tool_calls_blocks_discovery_after_answer_now_but_allows_memory(agent_with_memory_tool):
    agent_with_memory_tool._task_control_state = TaskControlState.from_user_message(
        _pr_blocker_prompt(),
        compression_count=0,
    )
    agent_with_memory_tool._task_control_state.observe_tool_result(
        "web_search",
        '{"status":"action_required","message":"awaiting approval from a maintainer"}',
    )
    agent_with_memory_tool._task_control_state.observe_tool_result(
        "web_search",
        '{"summary":"completed with no jobs","check_runs":[]}',
    )
    assert agent_with_memory_tool._task_control_state.decision.decision == "answer_now"

    tool_calls = [
        _mock_tool_call(name="web_search", arguments='{"q":"extra probe"}', call_id="c1"),
        _mock_tool_call(
            name="memory",
            arguments='{"action":"read","target":"memory"}',
            call_id="c2",
        ),
    ]
    mock_msg = SimpleNamespace(content="", tool_calls=tool_calls)
    messages = []

    with (
        patch("run_agent.handle_function_call") as mock_handle,
        patch("tools.memory_tool.memory_tool", return_value='{"success": true}') as mock_memory,
    ):
        agent_with_memory_tool._execute_tool_calls(mock_msg, messages, "task-1")

    mock_handle.assert_not_called()
    mock_memory.assert_called_once()
    assert len(messages) == 2
    assert "blocked" in messages[0]["content"].lower()
    assert messages[0]["tool_call_id"] == "c1"
    assert messages[1]["tool_call_id"] == "c2"


def test_execute_tool_calls_uses_sequential_path_when_task_control_is_active(agent):
    agent._task_control_state = TaskControlState.from_user_message(
        _pr_blocker_prompt(),
        compression_count=0,
    )
    assert agent._task_control_state.decision.decision == "continue"

    tool_calls = [
        _mock_tool_call(name="web_search", arguments='{"q":"first"}', call_id="c1"),
        _mock_tool_call(name="web_search", arguments='{"q":"second"}', call_id="c2"),
    ]
    mock_msg = SimpleNamespace(content="", tool_calls=tool_calls)

    with (
        patch.object(agent, "_execute_tool_calls_sequential") as mock_sequential,
        patch.object(agent, "_execute_tool_calls_concurrent") as mock_concurrent,
    ):
        agent._execute_tool_calls(mock_msg, [], "task-1")

    mock_sequential.assert_called_once()
    mock_concurrent.assert_not_called()
