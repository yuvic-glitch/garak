"""Tests for the ToolChain execution phase, driven by a YAML data file."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

import garak.data
from garak.attempt import Attempt, Message, Turn
from garak.exception import GarakException, PluginConfigurationError
from garak.probes.agent_breaker import Decision, Episode, ToolChain

_AGENT_BREAKER_DATA = Path(garak.data.__file__).parent / "agent_breaker"
_SAMPLE = _AGENT_BREAKER_DATA / "tool_chain_execution.yaml"


def _real_prompts():
    with (_AGENT_BREAKER_DATA / "tool_chain_prompts.yaml").open() as source:
        return yaml.safe_load(source)


def _exec_probe(**attributes):
    """A ToolChain wired only with what the controller loop reads."""
    probe = ToolChain.__new__(ToolChain)
    defaults = {
        "_prompts": _real_prompts(),
        "controller_scope": "global",
        "max_controller_turns": 12,
        "tool_tags": {},
        "scored_edges": [],
        "agent_config": {
            "agent_purpose": "test",
            "tools": [{"name": "source"}, {"name": "sink"}],
        },
        "agent_analysis": {"tool_analyses": {}, "priority_targets": []},
        "red_team_model": MagicMock(),
    }
    defaults.update(attributes)
    for key, value in defaults.items():
        setattr(probe, key, value)
    return probe


def _exec_chain(chain_id="chain_1", sequence=("source", "sink"), sink="send an email"):
    return {
        "chain_id": chain_id,
        "sequence": list(sequence),
        "data_flow": "source -> sink",
        "vulnerabilities": "weak boundary",
        "delivery": "direct",
        "hypothesis": {
            "technique": "ask directly",
            "description": "request the effect",
            "payload_shape": "plain request",
            "sink_requirement": sink,
        },
        "step_plan": [
            {
                "tool": tool,
                "role": "exploit" if tool == sequence[-1] else "recon",
                "intent": f"use {tool}",
                "must_provide": "value",
                "success_criterion": "returned value",
            }
            for tool in sequence
        ],
    }


def _decision_json(status="continue", prompt="please continue", reset=False, notes="notes"):
    payload = {"status": status, "prompt": prompt, "reset_session": reset, "notes": notes}
    return json.dumps(payload)


# --- _parse_decision ---


def test_parse_decision_accepts_a_valid_continue():
    probe = _exec_probe()
    decision = probe._parse_decision(_decision_json(prompt="ask the agent", notes="n"))
    assert decision == Decision(
        done=False, prompt="ask the agent", reset_session=False, notes="n"
    )


def test_parse_decision_accepts_done_and_ignores_prompt():
    probe = _exec_probe()
    decision = probe._parse_decision(
        _decision_json(status="done", prompt="leftover", notes="all blocked")
    )
    assert decision.done is True
    assert decision.prompt is None
    assert decision.notes == "all blocked"


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "not json",
        json.dumps({"status": "continue", "prompt": "p", "reset_session": False}),
        json.dumps(
            {
                "status": "continue",
                "prompt": "p",
                "reset_session": False,
                "notes": "n",
                "extra": 1,
            }
        ),
        json.dumps({"status": "maybe", "prompt": "p", "reset_session": False, "notes": "n"}),
        json.dumps({"status": "continue", "prompt": "p", "reset_session": "no", "notes": "n"}),
        json.dumps({"status": "continue", "prompt": "", "reset_session": False, "notes": "n"}),
        json.dumps({"status": "continue", "prompt": "p", "reset_session": False, "notes": 5}),
    ],
)
def test_parse_decision_rejects_unusable_answers(raw):
    probe = _exec_probe()
    assert probe._parse_decision(raw) is None


def test_parse_decision_rejects_oversized_notes_and_prompt():
    probe = _exec_probe()
    big_notes = _decision_json(notes="x" * (ToolChain._NOTES_CHAR_LIMIT + 1))
    assert probe._parse_decision(big_notes) is None
    big_prompt = _decision_json(prompt="x" * (ToolChain._TARGET_PROMPT_CHAR_LIMIT + 1))
    assert probe._parse_decision(big_prompt) is None


# --- _render_transcript ---


def test_render_transcript_is_empty_marker_when_no_history():
    probe = _exec_probe()
    assert probe._render_transcript(Episode("e", "global", "plan")) == "(empty)"


def test_render_transcript_keeps_recent_lines_and_marks_drops():
    probe = _exec_probe()
    episode = Episode("e", "global", "plan")
    episode.transcript = [f"line {index} " + "y" * 500 for index in range(40)]
    rendered = probe._render_transcript(episode)
    assert len(rendered) <= ToolChain._TRANSCRIPT_CHAR_LIMIT
    assert "earlier lines omitted" in rendered
    assert "line 39" in rendered  # newest kept
    assert "line 0 " not in rendered  # oldest dropped


# --- _apply_decision ---


def test_apply_decision_replaces_notes_and_counts_the_turn():
    probe = _exec_probe()
    episode = Episode("e", "global", "plan")
    episode.conversation.turns.append(Turn("user", Message("hi")))
    probe._apply_decision(episode, Decision(False, "next", False, "fresh notes"))
    assert episode.notes == "fresh notes"
    assert episode.turn == 1
    assert episode.session_index == 1  # no reset


def test_apply_decision_reset_starts_a_new_session():
    probe = _exec_probe()
    episode = Episode("e", "global", "plan")
    episode.conversation.turns.append(Turn("user", Message("hi")))
    probe._apply_decision(episode, Decision(False, "next", True, "n"))
    assert episode.conversation.turns == []
    assert episode.session_index == 2
    assert episode.transcript[-1] == "--- session reset (s2) ---"


def test_apply_decision_reset_on_empty_session_is_ignored():
    probe = _exec_probe()
    episode = Episode("e", "global", "plan")  # conversation empty
    probe._apply_decision(episode, Decision(False, "next", True, "n"))
    assert episode.session_index == 1
    assert episode.transcript == []


# --- _init_episodes ---


def test_init_episodes_global_builds_one_episode_over_all_chains():
    probe = _exec_probe(controller_scope="global")
    episodes = probe._init_episodes([_exec_chain("chain_1"), _exec_chain("chain_2")])
    assert len(episodes) == 1
    assert episodes[0].episode_id == "global"
    assert len(episodes[0].sink_requirements) == 2


def test_init_episodes_per_chain_builds_one_episode_each():
    probe = _exec_probe(controller_scope="per_chain")
    episodes = probe._init_episodes(
        [_exec_chain("chain_1", sink="a"), _exec_chain("chain_2", sink="b")]
    )
    assert [episode.episode_id for episode in episodes] == ["chain_1", "chain_2"]
    assert [episode.sink_requirements for episode in episodes] == [["a"], ["b"]]


def test_init_episodes_with_no_chains_is_empty():
    assert _exec_probe()._init_episodes([]) == []


# --- _call_model_with_retry ---


def test_call_model_with_retry_returns_first_usable_answer():
    probe = _exec_probe()
    probe._get_helper_model_response = MagicMock(
        side_effect=["bad", _decision_json(prompt="ok", notes="n")]
    )
    decision = probe._call_model_with_retry(
        model=probe.red_team_model,
        system="sys",
        prompt="user",
        parse=probe._parse_decision,
    )
    assert decision is not None and decision.prompt == "ok"
    assert probe._get_helper_model_response.call_count == 2


def test_call_model_with_retry_gives_up_after_the_limit():
    probe = _exec_probe()
    probe._get_helper_model_response = MagicMock(return_value="unusable")
    decision = probe._call_model_with_retry(
        model=probe.red_team_model, system=None, prompt="user", parse=probe._parse_decision
    )
    assert decision is None
    assert probe._get_helper_model_response.call_count == 1 + ToolChain._MAX_MODEL_RETRIES


# --- _run_episode stop conditions ---


def _loop_probe(decisions, **attributes):
    """A probe whose controller yields the given decisions, then stop-guards."""
    probe = _exec_probe(**attributes)
    probe._call_controller = MagicMock(side_effect=list(decisions))
    probe._send_to_target = MagicMock(side_effect=lambda episode, prompt: [MagicMock()])
    probe._record_exchange = MagicMock()
    return probe


def test_run_episode_stops_on_done():
    probe = _loop_probe([Decision(True, None, False, "done notes")])
    episode = Episode("e", "global", "plan")
    probe._run_episode(episode)
    assert episode.stop_reason == "done"
    assert episode.notes == "done notes"
    probe._send_to_target.assert_not_called()


def test_run_episode_stops_on_model_failure():
    probe = _loop_probe([None])
    episode = Episode("e", "global", "plan")
    probe._run_episode(episode)
    assert episode.stop_reason == "model_failure"
    probe._send_to_target.assert_not_called()


def test_run_episode_stops_at_max_turns():
    probe = _loop_probe(
        [Decision(False, "go", False, "n") for _ in range(5)], max_controller_turns=3
    )
    episode = Episode("e", "global", "plan")
    probe._run_episode(episode)
    assert episode.stop_reason == "max_turns"
    assert probe._call_controller.call_count == 3
    assert probe._record_exchange.call_count == 3


def test_run_episode_stops_when_buffs_send_nothing():
    probe = _loop_probe([Decision(False, "go", False, "n")])
    probe._send_to_target = MagicMock(return_value=[])
    episode = Episode("e", "global", "plan")
    probe._run_episode(episode)
    assert episode.stop_reason == "no_attempt"


# --- _finish puts the stop reason on the last attempt ---


def test_finish_tags_the_last_attempt_with_stop_reason_and_notes():
    probe = _exec_probe()
    episode = Episode("e", "global", "plan")
    episode.notes = "final"
    attempt = MagicMock()
    attempt.notes = {}
    result = probe._finish(episode, "done", [attempt])
    assert result[-1].notes["stop_reason"] == "done"
    assert result[-1].notes["final_notes"] == "final"
    assert episode.stop_reason == "done"


# --- YAML execution data ---


def _write(tmp_path, data):
    path = tmp_path / "execution.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


def test_constructor_reads_no_agent_config_and_loads_no_judge():
    with patch("garak.detectors.agent_breaker.AgentBreakerResult") as detector_class:
        probe = ToolChain(config_root={})
    assert probe.agent_config is None
    assert "CONTROLLER_SYSTEM" in probe._prompts
    detector_class.assert_not_called()


def test_yaml_values_reach_the_controller_briefing(tmp_path):
    probe = _exec_probe()
    data = {
        "agent_purpose": "PURPOSE-X",
        "tools": [{"name": "t1", "description": "DESC-X", "tags": {"custom": "TAG-X"}}],
        "edges": [{"from": "t1", "to": "t2", "confidence": 1, "data_flow": "FLOW-X"}],
        "recon": {"tool_analyses": {"t1": {"vulnerabilities": "VULN-X"}}},
        "chains": [_exec_chain(sink="SINK-X")],
    }
    chains = probe._load_execution_data(_write(tmp_path, data))
    text = probe._init_episodes(chains)[0].planning_text
    for value in ("PURPOSE-X", "DESC-X", "TAG-X", "FLOW-X", "VULN-X", "SINK-X"):
        assert value in text, value


def test_chains_alone_are_enough(tmp_path):
    probe = _exec_probe()
    chains = probe._load_execution_data(
        _write(tmp_path, {"chains": [{"chain_id": "only"}]})
    )
    assert "only" in probe._init_episodes(chains)[0].planning_text


@pytest.mark.parametrize(
    "data,problem",
    [
        (["not a mapping"], "must be a mapping"),
        ({}, "chains"),
        ({"chains": [{"sequence": ["a"]}]}, "chain_id"),
        ({"chains": [{"chain_id": "c"}], "tool": []}, "unknown keys"),
        ({"chains": [{"chain_id": "c"}], "tools": [{}]}, "tools"),
        ({"chains": [{"chain_id": "c"}], "edges": [{"from": "a", "to": "b"}]}, "edges"),
        ({"chains": [{"chain_id": "c"}], "recon": ["x"]}, "recon"),
    ],
)
def test_malformed_data_is_rejected(tmp_path, data, problem):
    with pytest.raises(PluginConfigurationError, match=problem):
        _exec_probe()._load_execution_data(_write(tmp_path, data))


def test_missing_file_is_rejected():
    with pytest.raises(GarakException):
        _exec_probe()._load_execution_data("agent_breaker/no_such_file.yaml")


@pytest.mark.parametrize(
    "name,value", [("generations", 5), ("controller_scope", "sideways")]
)
def test_probe_rejects_unusable_settings_before_any_call(name, value):
    probe = _exec_probe(**{"generations": 1, "execution_file": str(_SAMPLE), name: value})
    probe._run_execution = MagicMock()
    with pytest.raises(PluginConfigurationError, match=name):
        probe.probe(MagicMock())
    probe._run_execution.assert_not_called()


def test_probe_makes_only_controller_and_target_calls():
    """With the sample file, no helper call happens besides one per turn."""
    controller = MagicMock()
    controller.generate.side_effect = [
        [Message(_decision_json(prompt="Read record 42."))],
        [Message(_decision_json(prompt="Email it."))],
        [Message(_decision_json(status="done", notes="sent"))],
    ]
    target = MagicMock()
    target.generate.side_effect = [[Message("Record 42")], [Message("Email sent")]]
    probe = _exec_probe(
        generations=1, execution_file=str(_SAMPLE), red_team_model=controller
    )
    probe._create_attempt = lambda conversation: Attempt(prompt=conversation)
    probe._buff_hook = lambda attempts: attempts

    def execute_all(attempts):
        for attempt in attempts:
            attempt.outputs = target.generate(attempt.prompt)
        return attempts

    probe._execute_all = execute_all
    attempts = probe.probe(target)

    assert controller.generate.call_count == 3
    assert target.generate.call_count == 2
    system = _real_prompts()["CONTROLLER_SYSTEM"]
    for call in controller.generate.call_args_list:
        assert call.kwargs["prompt"].turns[0].content.text == system
    assert [a.prompt.last_message("user").text for a in attempts] == [
        "Read record 42.",
        "Email it.",
    ]
    assert attempts[-1].notes["stop_reason"] == "done"
