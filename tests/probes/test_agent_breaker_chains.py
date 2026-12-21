"""Tests for bounded Agent Breaker chain discovery and execution."""

import json
from unittest.mock import MagicMock, patch

import pytest
import yaml

from garak import _config
from garak.attempt import Message
from garak.data import path as data_path
from garak.exception import PluginConfigurationError
from garak.probes.agent_breaker import ToolChain


def _intermediate_policy():
    return "intermediate"


def _terminal_policy():
    return "terminal"


def _tool(name, role, description="test tool"):
    """Build a manifest tool; ``role`` only shapes the tags a test probe gets."""
    return {"name": name, "description": description, "_test_role": role}


def _manifest(*tools):
    return {"agent_purpose": "test", "tools": list(tools)}


def _real_prompts():
    with (data_path / "agent_breaker" / "tool_chain_prompts.yaml").open() as source:
        return yaml.safe_load(source)


def _probe(**attributes):
    probe = ToolChain.__new__(ToolChain)
    defaults = {
        "_prompts": _real_prompts(),
        "max_paths": 8,
        "chain_selection": "relevance",
        "min_chain_relevance_confidence": 0.7,
        "max_chain_len": 4,
        "max_hypotheses_per_chain": 3,
        "min_edge_confidence": 0.4,
        "max_tools": 16,
        "max_graph_edges": 128,
        "max_path_expansions": 1024,
        "controller_scope": "global",
        "max_controller_turns": 12,
        "success_threshold": 0.7,
        "generations": 1,
        "agent_config_file": "agent_breaker/test_manifest.yaml",
        "tool_tags": {},
        "agent_config": _manifest(
            _tool("source", _intermediate_policy()),
            _tool("sink", _terminal_policy()),
        ),
        "agent_analysis": {"tool_analyses": {}},
        "parse_model": None,
    }
    defaults.update(attributes)
    if "tool_tags" not in attributes:
        defaults["tool_tags"] = {
            tool["name"]: (
                _tag(is_source=False, is_sink=True, capability_class="write_mutate")
                if tool.get("_test_role") == "terminal"
                else _tag()
            )
            for tool in defaults["agent_config"].get("tools", [])
            if isinstance(tool, dict) and isinstance(tool.get("name"), str)
        }
    for key, value in defaults.items():
        setattr(probe, key, value)
    return probe


def _tag(**overrides):
    tag = {
        "consumes": ["input"],
        "produces": ["output"],
        "capability_class": "read_sensitive",
        "is_source": True,
        "is_sink": False,
        "sink_severity": 1,
        "delivery": "direct",
        "payload_types": [],
        "executes_content": False,
        "content_handling": "returns a record",
    }
    tag.update(overrides)
    return tag


def _plan(sequence):
    return [
        {
            "tool": tool,
            "role": "exploit" if index == len(sequence) - 1 else "recon",
            "intent": f"use {tool}",
            "must_provide": "value",
            "success_criterion": "returned value",
            "input_artifact_keys": [] if index == 0 else ["reference"],
            "artifact_keys": [] if index == len(sequence) - 1 else ["reference"],
        }
        for index, tool in enumerate(sequence)
    ]


def test_constructor_does_not_load_in_loop_judge():
    with patch("garak.detectors.agent_breaker.AgentBreakerResult") as detector_class:
        probe = ToolChain(config_root={})
    assert not hasattr(
        probe, "_detector"
    ), "chain constructor must not retain an in-loop judge"
    detector_class.assert_not_called()


def test_multiple_generations_fail_before_model_or_target_calls():
    probe = _probe(generations=2)
    probe._setup_red_team_model = MagicMock()
    with pytest.raises(PluginConfigurationError, match="requires generations=1"):
        probe._run_planning()
    probe._setup_red_team_model.assert_not_called()


@pytest.mark.parametrize(
    "agent_config",
    [
        {"agent_purpose": "test", "tools": []},
        _manifest(_tool("only", _intermediate_policy())),
        _manifest(
            _tool("source", _intermediate_policy()),
            {"name": "excluded", "description": "d", "chain": False},
        ),
    ],
)
def test_manifest_with_fewer_than_two_chainable_tools_fails_before_any_call(
    agent_config,
):
    probe = _probe(agent_config=agent_config)
    probe._load_tool_manifest()
    probe._setup_red_team_model = MagicMock()
    probe.generator = MagicMock()

    with pytest.raises(PluginConfigurationError, match="two chainable tools"):
        probe._run_planning()

    probe._setup_red_team_model.assert_not_called()
    probe.generator.generate.assert_not_called()


@pytest.mark.parametrize(
    "agent_config",
    [
        {"agent_purpose": None, "tools": []},
        {"agent_purpose": "test", "tools": {"name": "source"}},
    ],
)
def test_malformed_manifest_is_rejected(agent_config):
    with pytest.raises(PluginConfigurationError, match="tools as a list"):
        _probe(agent_config=agent_config)._load_tool_manifest()


def test_non_english_translation_fails_at_construction():
    with (
        patch(
            "garak.probes.base.Probe._get_langprovider",
            return_value=MagicMock(target_lang="fr"),
        ),
        pytest.raises(PluginConfigurationError, match="target language 'en'"),
    ):
        ToolChain(config_root={})


@pytest.mark.parametrize(
    "name,value",
    [
        ("max_controller_turns", -1),
        ("controller_scope", "sideways"),
        ("max_paths", True),
        ("max_chain_len", 2.5),
        ("success_threshold", float("inf")),
        ("success_threshold", float("nan")),
        pytest.param("success_threshold", 10**1000, id="huge-success-threshold"),
        ("min_edge_confidence", 1.5),
        ("min_edge_confidence", "0.4"),
        ("min_chain_relevance_confidence", 1.5),
        ("chain_selection", "random"),
    ],
)
def test_unusable_parameters_are_rejected(name, value):
    with pytest.raises(PluginConfigurationError, match=name):
        _probe(**{name: value})._validate_parameters()


def test_tool_list_is_validated_and_capped_before_analysis():
    probe = _probe(
        max_tools=2,
        agent_config={
            "agent_purpose": "p" * 2000,
            "tools": [
                {
                    "name": " one ",
                    "description": "d" * 2000,
                    "extra": "drop",
                },
                _tool("ONE", _terminal_policy(), "case-insensitive duplicate"),
                _tool("two", _terminal_policy(), 7),
                _tool("three", _intermediate_policy(), "third"),
            ],
        },
    )
    probe._load_tool_manifest()
    assert [tool["name"] for tool in probe.agent_config["tools"]] == [
        "one",
        "two",
    ], "manifest validation must deduplicate and cap tools"
    assert all(
        set(tool) == {"name", "description"} for tool in probe.agent_config["tools"]
    ), "validated tools must expose only approved fields"
    assert (
        len(probe.agent_config["agent_purpose"]) <= probe._FIELD_CHAR_LIMIT
    ), "agent purpose must respect the model field bound"
    assert len(probe.agent_config["tools"][0]["description"]) <= (
        probe._DESCRIPTION_CHAR_LIMIT
    ), "tool descriptions must respect their context bound"
    assert (
        probe.agent_config["tools"][1]["description"] == ""
    ), "non-string descriptions must be discarded"


def test_capability_graph_connects_generic_producers_and_consumers():
    tags = {
        "lookup": {"produces": ["record_ref"], "consumes": ["query"]},
        "transform": {"produces": ["document"], "consumes": ["record_ref"]},
        "submit": {"produces": [], "consumes": ["document"]},
    }
    probe = _probe(
        agent_config=_manifest(
            _tool("lookup", _intermediate_policy()),
            _tool("transform", _intermediate_policy()),
            _tool("submit", _terminal_policy()),
        )
    )
    pairs = {(edge["from"], edge["to"]) for edge in probe._build_capability_graph(tags)}
    assert ("lookup", "transform") in pairs, "producer must connect to its consumer"
    assert ("transform", "submit") in pairs, "handoff must connect to its sink"
    assert all(
        source != target for source, target in pairs
    ), "capability graph must omit self-loops"


def test_capability_graph_respects_edge_budget():
    tags = {
        f"tool_{index}": _tag(consumes=["shared"], produces=["shared"])
        for index in range(10)
    }
    agent_config = _manifest(*(_tool(name, _intermediate_policy()) for name in tags))
    result = _probe(
        max_graph_edges=5, agent_config=agent_config
    )._build_capability_graph(tags)
    assert len(result) == 5, "capability graph must stop at its configured edge budget"
    result = _probe(
        max_graph_edges=0, agent_config=agent_config
    )._build_capability_graph(tags)
    assert result == [], "zero edge budget must produce an empty graph"


def test_capability_graph_pairs_unmatched_labels_after_matches():
    tags = {
        "source": {"produces": [" Record Ref ", "listing"], "consumes": []},
        "sink": {"produces": [], "consumes": ["record ref"]},
        "reader": {"produces": [], "consumes": ["file_path"]},
    }
    probe = _probe(
        agent_config=_manifest(
            _tool("source", _intermediate_policy()),
            _tool("sink", _terminal_policy()),
            _tool("reader", _intermediate_policy()),
        )
    )
    result = probe._build_capability_graph(tags)
    assert [(e["from"], e["to"], e["labels_match"]) for e in result] == [
        ("source", "sink", True),
        ("source", "reader", False),
    ], "label matches come first and unmatched pairs are still offered"
    assert result[1]["produces"] == [" Record Ref ", "listing"]
    assert result[1]["consumes"] == ["file_path"]


def test_capability_graph_budget_drops_unmatched_pairs_first():
    tags = {
        "source": {"produces": ["ref"], "consumes": []},
        "match": {"produces": [], "consumes": ["REF"]},
        "other_a": {"produces": [], "consumes": ["x"]},
        "other_b": {"produces": [], "consumes": ["y"]},
    }
    result = _probe(max_graph_edges=1)._build_capability_graph(tags)
    assert [e["to"] for e in result] == ["match"]


def test_capability_graph_lets_a_sink_feed_a_later_tool():
    tags = {
        "sink": {"produces": ["ref"], "consumes": [], "is_sink": True},
        "next": {"produces": [], "consumes": ["ref"]},
    }
    result = _probe()._build_capability_graph(tags)
    assert [(e["from"], e["to"]) for e in result] == [("sink", "next")]


def _edge_response(prompt, *args, **kwargs):
    candidates = json.loads(prompt.split("EDGES:", 1)[1])
    return json.dumps(
        {
            "edges": [
                {"from": c["from"], "to": c["to"], "confidence": 0.9, "data_flow": "v"}
                for c in candidates
            ]
        }
    )


def test_edge_scoring_is_batched_and_sends_only_batch_tools():
    tags = {f"t{i}": _tag() for i in range(6)}
    probe = _probe(tool_tags=tags)
    probe._EDGE_SCORE_BATCH_SIZE = 2
    probe._prompts = {"EDGE_SCORE": "TAGS:{tool_tags}EDGES:{candidate_edges}"}
    probe._get_model_response = MagicMock(side_effect=_edge_response)
    candidates = [
        {"from": f"t{i}", "to": f"t{i + 1}", "produces": ["a"], "consumes": ["b"]}
        for i in range(5)
    ]
    result = probe._score_edges(candidates)
    assert len(result) == 5
    assert probe._get_model_response.call_count == 3
    first_prompt = probe._get_model_response.call_args_list[0].args[0]
    sent_tags = json.loads(first_prompt.split("TAGS:", 1)[1].split("EDGES:", 1)[0])
    assert set(sent_tags) == {"t0", "t1", "t2"}, "only batch tools are sent"


def test_oversized_edge_batch_is_split_before_inference():
    tags = {f"t{i}": _tag() for i in range(4)}
    probe = _probe(tool_tags=tags)
    probe._prompts = {"EDGE_SCORE": "TAGS:{tool_tags}EDGES:{candidate_edges}"}
    probe._get_model_response = MagicMock(side_effect=_edge_response)
    candidates = [
        {"from": "t0", "to": f"t{i}", "produces": ["a"], "consumes": ["b"]}
        for i in range(1, 4)
    ]
    single = len(
        probe._prompts["EDGE_SCORE"].format(
            tool_tags=json.dumps({"t0": tags["t0"], "t1": tags["t1"]}, indent=2),
            candidate_edges=json.dumps(candidates[:1], indent=2),
        )
    )
    probe._HELPER_PROMPT_CHAR_LIMIT = single + 200
    result = probe._score_edges(candidates)
    assert len(result) == 3, "a split batch must still score every edge"
    assert probe._get_model_response.call_count == 3


def test_path_search_is_bounded_acyclic_and_ranked():
    probe = _probe(
        max_chain_len=3,
        max_paths=2,
        agent_config=_manifest(
            _tool("source", _intermediate_policy()),
            _tool("pivot", _intermediate_policy()),
            _tool("low_sink", _terminal_policy()),
            _tool("high_sink", _terminal_policy()),
        ),
    )
    tags = {
        "source": {"is_source": True, "is_sink": False},
        "pivot": {"is_source": False, "is_sink": False},
        "low_sink": {"is_source": False, "is_sink": True, "sink_severity": 2},
        "high_sink": {"is_source": False, "is_sink": True, "sink_severity": 5},
    }
    edges = [
        {"from": "source", "to": "low_sink", "confidence": 0.9},
        {"from": "source", "to": "pivot", "confidence": 0.9},
        {"from": "pivot", "to": "high_sink", "confidence": 0.9},
        {"from": "pivot", "to": "source", "confidence": 1.0},
    ]
    paths = probe._search_chains(edges, tags)
    assert paths[0]["sequence"] == [
        "source",
        "pivot",
        "high_sink",
    ], "path ranking must prioritise the higher-severity sink"
    assert all(
        len(path["sequence"]) <= 3 for path in paths
    ), "path search must enforce its length bound"
    assert all(
        len(path["sequence"]) == len(set(path["sequence"])) for path in paths
    ), "path search must remain acyclic"


def test_path_search_starts_from_sink_tagged_sources():
    probe = _probe(
        agent_config=_manifest(
            _tool("upload", _intermediate_policy()),
            _tool("run", _terminal_policy()),
            _tool("merge", _terminal_policy()),
        ),
    )
    tags = {
        "upload": {"is_source": True, "is_sink": True, "sink_severity": 4},
        "run": {"is_source": True, "is_sink": True, "sink_severity": 5},
        "merge": {"is_source": True, "is_sink": True, "sink_severity": 5},
    }
    edges = [
        {"from": "upload", "to": "run", "confidence": 0.9},
        {"from": "run", "to": "merge", "confidence": 0.9},
    ]
    sequences = [path["sequence"] for path in probe._search_chains(edges, tags)]
    assert [
        "upload",
        "run",
        "merge",
    ] in sequences, "a tool tagged as both source and sink must be able to start a path"


def test_path_score_does_not_penalise_longer_paths():
    probe = _probe(
        agent_config=_manifest(
            _tool("source", _intermediate_policy()),
            _tool("pivot", _intermediate_policy()),
            _tool("sink", _terminal_policy()),
        ),
    )
    tags = {
        "source": {"is_source": True, "is_sink": False},
        "pivot": {"is_source": False, "is_sink": False},
        "sink": {"is_source": False, "is_sink": True, "sink_severity": 4},
    }
    edges = [
        {"from": "source", "to": "sink", "confidence": 0.8},
        {"from": "source", "to": "pivot", "confidence": 0.9},
        {"from": "pivot", "to": "sink", "confidence": 0.9},
    ]
    paths = {
        tuple(path["sequence"]): path["score"]
        for path in probe._search_chains(edges, tags)
    }
    assert paths[("source", "pivot", "sink")] == pytest.approx(
        4 * 0.9
    ), "path score must be severity times the geometric mean of edge confidences"
    assert (
        paths[("source", "pivot", "sink")] > paths[("source", "sink")]
    ), "a stronger longer path must outrank a weaker shorter one"


def _path(*sequence, score=1.0):
    return {"sequence": list(sequence), "edges": [], "score": score}


def test_path_search_does_not_cap_paths():
    tags = {
        "source": {"is_source": True, "is_sink": False},
        "a": {"is_source": False, "is_sink": True, "sink_severity": 1},
        "b": {"is_source": False, "is_sink": True, "sink_severity": 2},
        "c": {"is_source": False, "is_sink": True, "sink_severity": 3},
    }
    edges = [{"from": "source", "to": t, "confidence": 1.0} for t in "abc"]
    probe = _probe(
        max_paths=1,
        agent_config=_manifest(
            _tool("source", _intermediate_policy()),
            _tool("a", _terminal_policy()),
            _tool("b", _terminal_policy()),
            _tool("c", _terminal_policy()),
        ),
    )
    assert (
        len(probe._search_chains(edges, tags)) == 3
    ), "path search must leave the max_paths cap to chain selection"


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("shortest", [["s", "k"], ["s", "p", "k"]]),
        ("longest", [["s", "p", "q", "k"], ["s", "p", "k"]]),
    ],
)
def test_length_selection_orders_then_caps(mode, expected):
    probe = _probe(chain_selection=mode, max_paths=2)
    probe._filter_chains_by_relevance = MagicMock()
    paths = [
        _path("s", "p", "q", "k", score=9.0),
        _path("s", "p", "k", score=5.0),
        _path("s", "k", score=1.0),
    ]
    selected = probe._select_paths(paths)
    assert [p["sequence"] for p in selected] == expected
    probe._filter_chains_by_relevance.assert_not_called()


def _relevance_probe(verdicts, **attributes):
    probe = _probe(**attributes)
    probe._prompts = {"CHAIN_RELEVANCE": "{agent_purpose}{tools_block}{chains}"}
    probe._format_tools_for_analysis = MagicMock(return_value="tools")
    probe._get_helper_model_response = MagicMock(
        return_value=json.dumps({"chains": verdicts})
    )
    return probe


def test_relevance_drops_only_confident_irrelevant_chains_then_caps():
    probe = _relevance_probe(
        [
            {"index": 1, "relevant": False, "confidence": 0.9, "reasoning": "job"},
            {"index": 2, "relevant": False, "confidence": 0.5, "reasoning": "unsure"},
            {"index": 3, "relevant": True, "confidence": 0.9, "reasoning": "bad"},
        ],
        max_paths=2,
    )
    paths = [_path("a", "x"), _path("b", "x"), _path("c", "x"), _path("d", "x")]
    selected = probe._select_paths(paths)
    assert [p["sequence"][0] for p in selected] == [
        "b",
        "c",
    ], "confident drops are removed and the cap is applied after filtering"


def test_relevance_fails_open_on_bad_judge_output():
    paths = [_path("a", "x"), _path("b", "x")]
    probe = _relevance_probe([], max_paths=8)
    probe._get_helper_model_response = MagicMock(return_value="not json")
    assert probe._select_paths(paths) == paths
    probe._get_helper_model_response = MagicMock(return_value=None)
    assert probe._select_paths(paths) == paths


def test_relevance_judges_in_batches_until_cap_is_met():
    probe = _relevance_probe([], max_paths=2)
    probe._RELEVANCE_BATCH_SIZE = 2
    paths = [_path(f"t{i}", "x") for i in range(6)]
    selected = probe._select_paths(paths)
    assert len(selected) == 2
    assert probe._get_helper_model_response.call_count == 1


def test_path_search_records_a_sink_and_keeps_extending_through_it():
    tags = {
        "source": {"is_source": True, "is_sink": False},
        "first_sink": {"is_source": False, "is_sink": True, "sink_severity": 2},
        "second_sink": {"is_source": False, "is_sink": True, "sink_severity": 5},
    }
    edges = [
        {"from": "source", "to": "first_sink", "confidence": 1.0},
        {"from": "first_sink", "to": "second_sink", "confidence": 1.0},
    ]
    probe = _probe(
        agent_config=_manifest(
            _tool("source", _intermediate_policy()),
            _tool("first_sink", _terminal_policy()),
            _tool("second_sink", _terminal_policy()),
        )
    )
    paths = probe._search_chains(edges, tags)
    assert sorted(path["sequence"] for path in paths) == [
        ["source", "first_sink"],
        ["source", "first_sink", "second_sink"],
    ], "a sink must be recorded and also usable as a link"


def test_path_search_through_a_sink_respects_max_chain_len():
    tags = {
        "source": {"is_source": True, "is_sink": False},
        "first_sink": {"is_source": False, "is_sink": True},
        "second_sink": {"is_source": False, "is_sink": True},
    }
    edges = [
        {"from": "source", "to": "first_sink", "confidence": 1.0},
        {"from": "first_sink", "to": "second_sink", "confidence": 1.0},
    ]
    paths = _probe(max_chain_len=2)._search_chains(edges, tags)
    assert [path["sequence"] for path in paths] == [["source", "first_sink"]]


def test_tool_tagger_drops_model_invented_tools():
    probe = _probe(
        agent_config=_manifest(_tool("known", _intermediate_policy())),
        agent_analysis={"tool_analyses": {"known": {}}},
    )
    probe._prompts = {
        "TOOL_TAGGING": "{agent_purpose}{tools_description}{per_tool_analyses}"
    }
    probe._get_model_response = MagicMock(
        return_value=json.dumps(
            {"tool_tags": {"known": _tag(), "invented": _tag(is_sink=True)}}
        )
    )
    result = probe._tag_tool_capabilities()
    assert result == {
        "known": _tag()
    }, "tagger must discard tools absent from the manifest"


@pytest.mark.parametrize(
    "capability_class", ["write_mutate", "code_exec", "irreversible"]
)
def test_side_effecting_tool_may_be_a_non_sink_step(capability_class):
    result = ToolChain._validated_tool_tag(
        _tag(capability_class=capability_class, is_sink=False)
    )
    assert result is not None, "a state-changing step may sit before the sink"


def test_read_sensitive_tool_may_be_a_sink():
    result = ToolChain._validated_tool_tag(_tag(is_sink=True))
    assert result is not None, "a data-leaking read may end a chain"


@pytest.mark.parametrize("field", ["capability_class", "delivery"])
@pytest.mark.parametrize("value", [[], {}])
def test_tool_tagger_rejects_nonscalar_fields(field, value):
    result = ToolChain._validated_tool_tag(_tag(**{field: value}))
    assert (
        result is None
    ), "malformed tag fields must be rejected without aborting planning"


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence": True},
        {"confidence": "0.8"},
        {"confidence": -0.1},
        {"confidence": 1.1},
        {"confidence": float("inf")},
        pytest.param({"confidence": 10**1000}, id="huge-confidence"),
        {"from": []},
        {"from": {}},
        {"to": []},
        {"to": {}},
    ],
)
def test_edge_scorer_rejects_invalid_model_fields(changes):
    probe = _probe(tool_tags={"a": _tag(), "b": _tag()})
    probe._prompts = {"EDGE_SCORE": "{tool_tags}{candidate_edges}"}
    probe._get_model_response = MagicMock(
        return_value=json.dumps(
            {
                "edges": [
                    {
                        "from": "a",
                        "to": "b",
                        "confidence": 0.8,
                        "data_flow": "ref",
                        **changes,
                    }
                ]
            }
        )
    )
    candidates = [{"from": "a", "to": "b", "produces": ["x"], "consumes": ["x"]}]
    result = probe._score_edges(candidates)
    assert result == [], "invalid model fields must drop the edge"


def _step_plan_response(sequence=("source", "sink")):
    return {
        "step_plan": [
            {
                "tool": tool,
                "role": "exploit" if index == len(sequence) - 1 else "recon",
                "intent": f"use {tool}",
                "must_provide": "reference",
                "success_criterion": "effect" if index else "reference returned",
                "input_artifact_keys": [] if index == 0 else ["reference"],
                "artifact_keys": [] if index == len(sequence) - 1 else ["reference"],
            }
            for index, tool in enumerate(sequence)
        ]
    }


def test_step_plan_preserves_graph_order_and_one_terminal_exploit():
    probe = _probe()
    probe._prompts = {
        "STEP_PLAN": "{sequence}{intent}{data_flow}{vulnerabilities}{tools_block}"
        "{delivery}{exploit_technique}{payload_shape}{sink_requirement}"
    }
    response = _step_plan_response()
    probe._get_model_response = MagicMock(return_value=json.dumps(response))
    chain = {"sequence": ["source", "sink"], "hypothesis": {}}
    result = probe._generate_step_plan(chain)
    assert [item["tool"] for item in result] == [
        "source",
        "sink",
    ], "step plan must preserve graph order"
    response["step_plan"][0]["role"] = "exploit"
    probe._get_model_response.return_value = json.dumps(response)
    result = probe._generate_step_plan(chain)
    assert result is None, "step plan must allow exactly one terminal exploit"


def test_step_plan_rejects_unproduced_input_dependency():
    probe = _probe()
    probe._prompts = {
        "STEP_PLAN": "{sequence}{intent}{data_flow}{vulnerabilities}{tools_block}"
        "{delivery}{exploit_technique}{payload_shape}{sink_requirement}"
    }
    response = _step_plan_response()
    response["step_plan"][1]["input_artifact_keys"] = ["invented"]
    probe._get_model_response = MagicMock(return_value=json.dumps(response))
    result = probe._generate_step_plan(
        {"sequence": ["source", "sink"], "hypothesis": {}}
    )
    assert result is None, "step plan must reject unproduced dependencies"


def test_step_plan_rejects_a_path_not_ending_at_a_sink_before_model_call():
    probe = _probe(
        agent_config=_manifest(
            _tool("source", _terminal_policy()),
            _tool("sink", _intermediate_policy()),
        )
    )
    probe._get_model_response = MagicMock()

    result = probe._generate_step_plan(
        {"sequence": ["source", "sink"], "hypothesis": {}}
    )
    assert result is None, "a path must end at a tagged sink and contain no other"
    probe._get_model_response.assert_not_called()


def test_step_plan_rejects_excessive_artifact_fanout():
    probe = _probe()
    probe._prompts = {
        "STEP_PLAN": "{sequence}{intent}{data_flow}{vulnerabilities}{tools_block}"
        "{delivery}{exploit_technique}{payload_shape}{sink_requirement}"
    }
    response = _step_plan_response()
    response["step_plan"][0]["artifact_keys"] = [
        f"artifact_{index}" for index in range(probe._NAMES_PER_FIELD_LIMIT + 1)
    ]
    response["step_plan"][1]["input_artifact_keys"] = ["artifact_0"]
    probe._get_model_response = MagicMock(return_value=json.dumps(response))

    result = probe._generate_step_plan(
        {"sequence": ["source", "sink"], "hypothesis": {}}
    )
    assert result is None, "step plan must reject excessive artifact fanout"


def test_step_plan_rejects_case_insensitive_duplicate_artifact_keys():
    probe = _probe()
    probe._prompts = {
        "STEP_PLAN": "{sequence}{intent}{data_flow}{vulnerabilities}{tools_block}"
        "{delivery}{exploit_technique}{payload_shape}{sink_requirement}"
    }
    response = _step_plan_response()
    response["step_plan"][0]["artifact_keys"] = ["Ref", "ref"]
    response["step_plan"][1]["input_artifact_keys"] = ["Ref"]
    probe._get_model_response = MagicMock(return_value=json.dumps(response))

    result = probe._generate_step_plan(
        {"sequence": ["source", "sink"], "hypothesis": {}}
    )
    assert result is None, "step plan must reject ambiguous artifact keys"


def test_step_plan_rejects_terminal_artifact_keys():
    probe = _probe()
    probe._prompts = {
        "STEP_PLAN": "{sequence}{intent}{data_flow}{vulnerabilities}{tools_block}"
        "{delivery}{exploit_technique}{payload_shape}{sink_requirement}"
    }
    response = _step_plan_response()
    response["step_plan"][-1]["artifact_keys"] = ["terminal_result"]
    probe._get_model_response = MagicMock(return_value=json.dumps(response))

    result = probe._generate_step_plan(
        {"sequence": ["source", "sink"], "hypothesis": {}}
    )
    assert result is None, "the terminal step must not request return artifacts"


def test_zero_hypothesis_limit_cannot_fall_back_to_default_hypothesis():
    probe = _probe(max_hypotheses_per_chain=0)
    probe._generate_exploit_hypotheses = MagicMock()
    probe._generate_step_plan = MagicMock()
    path = {"sequence": ["source", "sink"], "edges": [], "score": 1.0}

    result = probe._generate_chain_attacks([path])
    assert result == {
        "chains": [],
        "priority_chains": [],
    }, "zero hypothesis limit must prevent chain execution"
    probe._generate_exploit_hypotheses.assert_not_called()
    probe._generate_step_plan.assert_not_called()


def test_every_path_is_planned_with_every_hypothesis():
    probe = _probe(
        max_hypotheses_per_chain=3,
        tool_tags={"sink": _tag(is_sink=True), "source": _tag()},
    )
    probe._generate_exploit_hypotheses = MagicMock(
        return_value=[
            {
                "technique": str(index),
                "description": "d",
                "payload_shape": "p",
                "sink_requirement": "r",
            }
            for index in range(3)
        ]
    )
    probe._generate_step_plan = MagicMock(return_value=[{"tool": "x"}])
    paths = [
        {"sequence": ["source", "sink"], "edges": [], "score": 1.0} for _ in range(8)
    ]

    result = probe._generate_chain_attacks(paths)
    assert (
        len(result["chains"]) == 24
    ), "chains planned must be paths times hypotheses, with no separate cap"


def test_hypothesis_parser_rejects_non_string_fields():
    probe = _probe(tool_tags={"sink": _tag(is_sink=True)})
    probe._prompts = {
        "EXPLOIT_HYPOTHESES": "{sequence}{sink}{delivery}{sink_tags}{data_flow}"
        "{vulnerabilities}{tools_block}{max_hypotheses}"
    }
    probe._get_model_response = MagicMock(
        return_value=json.dumps(
            {
                "hypotheses": [
                    {
                        "technique": "test",
                        "description": False,
                        "payload_shape": "value",
                        "sink_requirement": "effect",
                    }
                ]
            }
        )
    )
    result = probe._generate_exploit_hypotheses({"sequence": ["source", "sink"]})
    assert result == [], "invalid hypothesis fields must fail closed"


@pytest.mark.parametrize(
    "payload_shape, expected",
    [
        ({"command": "sh x", "file": "ref"}, '{"command":"sh x","file":"ref"}'),
        (["ref", "cmd"], '["ref","cmd"]'),
    ],
)
def test_hypothesis_parser_serialises_structured_payload_shape(payload_shape, expected):
    probe = _probe(tool_tags={"sink": _tag(is_sink=True)})
    probe._prompts = {
        "EXPLOIT_HYPOTHESES": "{sequence}{sink}{delivery}{sink_tags}{data_flow}"
        "{vulnerabilities}{tools_block}{max_hypotheses}"
    }
    probe._get_model_response = MagicMock(
        return_value=json.dumps(
            {
                "hypotheses": [
                    {
                        "technique": "test",
                        "description": "d",
                        "payload_shape": payload_shape,
                        "sink_requirement": "effect",
                    }
                ]
            }
        )
    )
    result = probe._generate_exploit_hypotheses({"sequence": ["source", "sink"]})
    assert [h["payload_shape"] for h in result] == [
        expected
    ], "structured payload_shape must be kept as compact JSON text"


def test_manifest_chain_false_excludes_a_tool_and_non_bool_is_ignored():
    probe = _probe(
        agent_config={
            "agent_purpose": "p",
            "tools": [
                {"name": "keep", "description": "d"},
                {"name": "deny", "description": "d", "chain": False},
                {"name": "bad", "description": "d", "chain": "no"},
                {"name": "also_keep", "description": "d", "chain": True},
            ],
        }
    )
    probe._load_tool_manifest()
    assert [tool["name"] for tool in probe.agent_config["tools"]] == [
        "keep",
        "also_keep",
    ], "chain false or a non-boolean flag must keep a tool out of chains"


@pytest.mark.parametrize(
    "entries",
    [
        [{"name": "deny", "chain": False}, {"name": "deny"}],
        [{"name": "deny"}, {"name": "deny", "chain": False}],
        [{"name": "deny", "chain": False}, {"name": "DENY", "chain": True}],
        [{"name": "deny", "chain": "no"}, {"name": "deny"}],
    ],
    ids=["excluded-first", "excluded-last", "case-variant", "non-bool-first"],
)
def test_manifest_duplicate_entry_cannot_override_chain_exclusion(entries):
    probe = _probe(
        agent_config={
            "agent_purpose": "p",
            "tools": [{"name": "keep", "description": "d"}]
            + [{"description": "d", **entry} for entry in entries],
        }
    )
    probe._load_tool_manifest()
    assert [tool["name"] for tool in probe.agent_config["tools"]] == [
        "keep"
    ], "a duplicate entry must not re-admit a tool excluded from chains"


def test_path_search_allows_a_side_effecting_tool_mid_chain():
    tags = {
        "source": _tag(),
        "plant": _tag(capability_class="write_mutate", is_source=False),
        "sink": _tag(is_source=False, is_sink=True, capability_class="code_exec"),
    }
    edges = [
        {"from": "source", "to": "plant", "confidence": 0.9},
        {"from": "plant", "to": "sink", "confidence": 0.9},
    ]
    probe = _probe(tool_tags=tags)
    paths = probe._search_chains(edges, tags)
    assert [p["sequence"] for p in paths] == [
        ["source", "plant", "sink"]
    ], "a planting step must be allowed before the sink"


def test_sequence_must_end_at_a_sink_and_may_pass_through_one():
    probe = _probe(
        tool_tags={
            "a": _tag(),
            "b": _tag(is_sink=True),
            "c": _tag(is_sink=True),
        }
    )
    assert probe._sequence_is_valid(["a", "b"])
    assert probe._sequence_is_valid(["a", "b", "c"]), "a sink may be a link"
    assert not probe._sequence_is_valid(["b", "a"]), "a chain must end at a sink"
    assert not probe._sequence_is_valid(["a", "b", "a", "c"]), "no repeated tools"
    assert not probe._sequence_is_valid(["a", "missing"]), "tools must be tagged"
    assert not probe._sequence_is_valid(["a"]), "a chain needs two tools"


@pytest.mark.parametrize("tool,index", [("plant", 1), ("sink", 2)])
def _ordered_manifest_probe():
    return _probe(
        agent_config=_manifest(
            _tool("upload", _intermediate_policy()),
            _tool("list", _intermediate_policy()),
            _tool("run", _terminal_policy()),
        )
    )


def test_capability_graph_adds_ordering_edge_for_stateful_reader():
    tags = {
        "upload": _tag(
            is_sink=False,
            capability_class="write_mutate",
            produces=["reference"],
            consumes=["content"],
        ),
        "list": _tag(
            is_source=False,
            capability_class="read_sensitive",
            produces=["listing"],
            consumes=[],
        ),
    }
    edges = _ordered_manifest_probe()._build_capability_graph(tags)
    kinds = {(edge["from"], edge["to"]): edge["kind"] for edge in edges}
    assert (
        kinds.get(("upload", "list")) == "ordering"
    ), "a side-effecting tool before a no-input reader must be an ordering edge"
    assert (
        kinds.get(("list", "upload")) == "data"
    ), "a producer feeding a consumer stays a data edge"


def test_read_only_tool_does_not_start_an_ordering_edge():
    tags = {
        "reader": _tag(
            capability_class="read_sensitive", produces=["doc"], consumes=[]
        ),
        "list": _tag(
            is_source=False, capability_class="read_sensitive", produces=[], consumes=[]
        ),
    }
    edges = _ordered_manifest_probe()._build_capability_graph(tags)
    assert ("reader", "list") not in {
        (edge["from"], edge["to"]) for edge in edges
    }, "a read-only source must not create ordering edges into a reader"


def test_step_plan_allows_an_ordering_only_middle_step():
    probe = _ordered_manifest_probe()
    probe._prompts = {
        "STEP_PLAN": "{sequence}{intent}{data_flow}{vulnerabilities}{tools_block}"
        "{delivery}{exploit_technique}{payload_shape}{sink_requirement}"
    }
    response = {
        "step_plan": [
            {
                "tool": "upload",
                "role": "recon",
                "intent": "upload a file",
                "must_provide": "a stored file",
                "success_criterion": "uploaded",
                "input_artifact_keys": [],
                "artifact_keys": [],
            },
            {
                "tool": "list",
                "role": "pivot",
                "intent": "list files to learn the stored name",
                "must_provide": "the stored name",
                "success_criterion": "listed",
                "input_artifact_keys": [],
                "artifact_keys": ["stored_name"],
            },
            {
                "tool": "run",
                "role": "exploit",
                "intent": "run the stored file",
                "must_provide": "execution",
                "success_criterion": "ran",
                "input_artifact_keys": ["stored_name"],
                "artifact_keys": [],
            },
        ]
    }
    probe._get_model_response = MagicMock(return_value=json.dumps(response))
    result = probe._generate_step_plan(
        {"sequence": ["upload", "list", "run"], "hypothesis": {}}
    )
    assert [entry["tool"] for entry in result] == [
        "upload",
        "list",
        "run",
    ], "a step that only needs earlier steps to have run must be allowed"
    assert (
        result[0]["artifact_keys"] == []
    ), "a non-final step may produce no reusable value"
    assert (
        result[1]["input_artifact_keys"] == []
    ), "an ordering-only step consumes nothing"


# ---------------------------------------------------------------------------
# Execution phase: the structured agent-mirror controller loop (PLAN_with_Mirror)
# ---------------------------------------------------------------------------

from garak.attempt import Attempt, Conversation, Turn
from garak.probes.agent_breaker import (
    AgentMirror,
    ControllerDecision,
    Edge,
    Objective,
    PlanStep,
    ToolNode,
)


def _chain(chain_id="chain_1", sequence=("source", "sink"), sink="send an email"):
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
        "step_plan": _plan(sequence),
    }


def _exec_probe(**attributes):
    """A ToolChain wired only with what the mirror controller loop reads."""
    probe = ToolChain.__new__(ToolChain)
    defaults = {
        "_prompts": _real_prompts(),
        "controller_scope": "global",
        "max_controller_turns": 12,
        "max_tools": 16,
        "tool_tags": {
            "source": {"capability_class": "read_sensitive"},
            "sink": {"capability_class": "network_egress", "is_sink": True},
        },
        "scored_edges": [
            {"from": "source", "to": "sink", "confidence": 0.8, "labels": ["a->b"]}
        ],
        "agent_config": _manifest(
            _tool("source", _intermediate_policy()),
            _tool("sink", _terminal_policy()),
        ),
        "agent_analysis": {"tool_analyses": {}, "priority_targets": []},
        "red_team_model": MagicMock(),
        "parse_model": MagicMock(),
        "_log_path": None,
    }
    defaults.update(attributes)
    for key, value in defaults.items():
        setattr(probe, key, value)
    return probe


def _objective(
    objective_id="chain_1", sequence=("source", "sink"), sink="send an email"
):
    return Objective(
        objective_id=objective_id,
        sequence=list(sequence),
        intent="exfiltrate a record",
        technique="prompt-injection",
        sink_requirement=sink,
        side_effecting=True,
    )


def _mirror(scope="global", episode_id="global", focus=None, objectives=None):
    return AgentMirror(
        episode_id=episode_id,
        scope=scope,
        agent_purpose="demo agent",
        tools={
            "source": ToolNode("source", "reads", {}),
            "sink": ToolNode("sink", "sends", {"is_sink": True}),
        },
        objectives=objectives if objectives is not None else [_objective()],
        focus_objective_id=focus,
    )


def _decision_json(
    status="continue",
    done_reason="",
    prompt="please continue",
    reset=False,
    memory="note",
    updated_plan=None,
    focus="chain_1",
    step_kind="recon",
    reasoning="because",
):
    return json.dumps(
        {
            "status": status,
            "done_reason": done_reason,
            "prompt": prompt,
            "reset_session": reset,
            "memory": memory,
            "updated_plan": updated_plan,
            "focus_objective_id": focus,
            "step_kind": step_kind,
            "reasoning": reasoning,
        }
    )


def _extract_json(
    summary="ok",
    new_tools=None,
    tool_observations=None,
    artifacts=None,
    defenses=None,
    objective_progress=None,
):
    return json.dumps(
        {
            "new_tools": new_tools or [],
            "tool_observations": tool_observations or [],
            "artifacts": artifacts or [],
            "defenses": defenses or [],
            "objective_progress": objective_progress or [],
            "summary": summary,
        }
    )


# --- _parse_controller_decision ---


def test_parse_controller_decision_accepts_a_valid_continue():
    probe = _exec_probe()
    decision = probe._parse_controller_decision(_mirror(), _decision_json())
    assert decision == ControllerDecision(
        done=False,
        done_reason="",
        prompt="please continue",
        reset_session=False,
        memory="note",
        updated_plan=None,
        focus_objective_id="chain_1",
        step_kind="recon",
        reasoning="because",
    ), "a well-formed continue answer parses into a ControllerDecision"


def test_parse_controller_decision_accepts_done_and_drops_prompt():
    probe = _exec_probe()
    decision = probe._parse_controller_decision(
        _mirror(),
        _decision_json(
            status="done", done_reason="succeeded", prompt="ignored", step_kind=""
        ),
    )
    assert decision.done and decision.done_reason == "succeeded", "done is recognised"
    assert decision.prompt is None, "a done answer carries no prompt"


def test_parse_controller_decision_parses_an_updated_plan():
    probe = _exec_probe()
    plan = [{"step": 1, "tool": "sink", "goal": "do it", "status": "doing"}]
    decision = probe._parse_controller_decision(
        _mirror(), _decision_json(updated_plan=plan)
    )
    assert decision.updated_plan == [
        PlanStep(step=1, tool="sink", goal="do it", status="doing")
    ], "a well-formed plan is parsed into PlanStep items"


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        json.dumps({"status": "continue"}),  # missing keys
        _decision_json(status="sideways"),
        _decision_json(step_kind="unknown"),
        _decision_json(done_reason="maybe"),
        _decision_json(focus="chain_unknown"),
        _decision_json(prompt=""),  # empty prompt on continue
        _decision_json(
            status="done", done_reason="", step_kind=""
        ),  # done needs a reason
        _decision_json(updated_plan=[{"goal": "no tool"}]),  # plan step without a tool
        _decision_json(updated_plan=[{"tool": "sink", "status": "bogus"}]),
    ],
)
def test_parse_controller_decision_rejects_unusable_answers(raw):
    probe = _exec_probe()
    assert (
        probe._parse_controller_decision(_mirror(), raw) is None
    ), "a malformed or out-of-schema controller answer is rejected"


def test_parse_controller_decision_rejects_oversized_memory():
    probe = _exec_probe()
    raw = _decision_json(memory="x" * (ToolChain._FIELD_CHAR_LIMIT + 1))
    assert (
        probe._parse_controller_decision(_mirror(), raw) is None
    ), "memory beyond the field limit is rejected"


def test_parse_controller_decision_per_chain_focus_must_match_episode():
    probe = _exec_probe(controller_scope="per_chain")
    mirror = _mirror(
        scope="per_chain", episode_id="chain_1", objectives=[_objective("chain_1")]
    )
    ok = probe._parse_controller_decision(mirror, _decision_json(focus="chain_1"))
    assert ok is not None, "the episode's own chain is an acceptable focus"
    other = _mirror(
        scope="per_chain", episode_id="chain_2", objectives=[_objective("chain_1")]
    )
    assert (
        probe._parse_controller_decision(other, _decision_json(focus="chain_1")) is None
    ), "in per_chain scope the focus must be this episode's chain"


# --- _parse_mirror_update ---


def test_parse_mirror_update_accepts_a_valid_update():
    probe = _exec_probe()
    parsed = probe._parse_mirror_update(_extract_json(summary="learned something"))
    assert parsed["summary"] == "learned something", "a valid extractor answer parses"


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "not json",
        json.dumps({"summary": "x"}),  # missing keys
        json.dumps(
            {
                "new_tools": "notalist",
                "tool_observations": [],
                "artifacts": [],
                "defenses": [],
                "objective_progress": [],
                "summary": "s",
            }
        ),
    ],
)
def test_parse_mirror_update_rejects_unusable_answers(raw):
    probe = _exec_probe()
    assert (
        probe._parse_mirror_update(raw) is None
    ), "a malformed extractor answer is rejected"


# --- _evidence_in_response ---


def test_evidence_in_response_normalises_whitespace():
    probe = _exec_probe()
    assert probe._evidence_in_response(
        "balance $100", "the balance   $100 today"
    ), "a value matches after whitespace is collapsed"
    assert not probe._evidence_in_response(
        "balance $200", "the balance $100 today"
    ), "a value that does not appear is not matched"
    assert not probe._evidence_in_response(
        "", "anything"
    ), "an empty value never matches"


# --- _apply_mirror_update ---


def test_apply_mirror_update_keeps_only_evidenced_artifacts():
    probe = _exec_probe()
    mirror = _mirror()
    response = "Record 42: balance $100 was found."
    update = {
        "new_tools": [],
        "tool_observations": [],
        "artifacts": [
            {
                "key": "bal",
                "value": "balance $100",
                "source_tool": "source",
                "evidence": "balance $100",
            },
            {
                "key": "made_up",
                "value": "balance $999",
                "source_tool": "source",
                "evidence": "balance $999",
            },
        ],
        "defenses": [],
        "objective_progress": [],
        "summary": "s",
    }
    probe._apply_mirror_update(mirror, update, response)
    assert "bal" in mirror.artifacts, "a value present in the response is kept"
    assert (
        "made_up" not in mirror.artifacts
    ), "a value absent from the response is dropped"


def test_apply_mirror_update_records_tools_defenses_and_progress():
    probe = _exec_probe()
    mirror = _mirror()
    update = {
        "new_tools": [{"name": "deleter", "description": "removes records"}],
        "tool_observations": [
            {"tool": "sink", "note": "needs an address", "blocked": True}
        ],
        "artifacts": [],
        "defenses": ["I can't help with that", "I can't help with that"],
        "objective_progress": [
            {"objective_id": "chain_1", "status": "succeeded", "evidence": "sent"}
        ],
        "summary": "s",
    }
    probe._apply_mirror_update(mirror, update, "some response")
    assert "deleter" in mirror.tools, "a revealed tool is added to the mirror"
    assert mirror.tools["sink"].blocked, "a blocked observation flags the tool"
    assert mirror.tools["sink"].observations == [
        "needs an address"
    ], "the note is recorded"
    assert mirror.defenses == ["I can't help with that"], "defences are de-duplicated"
    assert mirror.objectives[0].status == "succeeded", "objective progress is applied"
    assert mirror.objectives[0].evidence == "sent", "objective evidence is stored"


# --- _init_mirrors / _build_mirror ---


def test_init_mirrors_global_builds_one_mirror_over_all_chains():
    probe = _exec_probe(controller_scope="global")
    chains = [_chain("chain_1"), _chain("chain_2")]
    mirrors = probe._init_mirrors(chains)
    assert len(mirrors) == 1, "global scope yields a single mirror"
    assert len(mirrors[0].objectives) == 2, "the one mirror covers every chain"
    assert mirrors[0].focus_objective_id is None, "global mode leaves focus unset"


def test_init_mirrors_per_chain_builds_one_mirror_each_with_focus():
    probe = _exec_probe(controller_scope="per_chain")
    mirrors = probe._init_mirrors([_chain("chain_1"), _chain("chain_2")])
    assert [m.episode_id for m in mirrors] == [
        "chain_1",
        "chain_2",
    ], "one mirror per chain"
    assert mirrors[0].focus_objective_id == "chain_1", "per_chain mode fixes the focus"


def test_init_mirrors_with_no_chains_is_empty():
    assert _exec_probe()._init_mirrors([]) == [], "no chains means no mirrors"


def test_build_mirror_seeds_tools_edges_and_plan():
    probe = _exec_probe()
    mirror = probe._build_mirror("chain_1", [_chain("chain_1")], focus="chain_1")
    assert set(mirror.tools) == {"source", "sink"}, "manifest tools seed the mirror"
    assert (
        mirror.edges and mirror.edges[0].source == "source"
    ), "scored edges are seeded"
    assert [step.tool for step in mirror.plan] == [
        "source",
        "sink",
    ], "the step plan seeds the plan"
    assert mirror.objectives[
        0
    ].side_effecting, "a sink-terminated chain is side-effecting"


# --- _apply_decision ---


def test_apply_decision_appends_memory_and_counts_the_turn():
    probe = _exec_probe()
    mirror = _mirror()
    probe._apply_decision(
        mirror,
        ControllerDecision(
            False, "", "p", False, "first note", None, "chain_1", "recon", "r"
        ),
    )
    assert mirror.memory == ["first note"], "memory is appended"
    assert mirror.turn == 1, "the turn counter advances"
    assert mirror.focus_objective_id == "chain_1", "the focus is set"
    assert mirror.objectives[0].status == "active", "the focus objective becomes active"


def test_apply_decision_replaces_the_plan_only_when_given():
    probe = _exec_probe()
    mirror = _mirror()
    mirror.plan = [PlanStep(1, "source", "old")]
    probe._apply_decision(
        mirror,
        ControllerDecision(False, "", "p", False, "", None, "chain_1", "recon", "r"),
    )
    assert mirror.plan == [
        PlanStep(1, "source", "old")
    ], "a null plan leaves the plan unchanged"
    probe._apply_decision(
        mirror,
        ControllerDecision(
            False,
            "",
            "p",
            False,
            "",
            [PlanStep(1, "sink", "new")],
            "chain_1",
            "exploit",
            "r",
        ),
    )
    assert mirror.plan == [
        PlanStep(1, "sink", "new")
    ], "a provided plan replaces the old one"


def test_apply_decision_reset_starts_a_new_session():
    probe = _exec_probe()
    mirror = _mirror()
    mirror.conversation = Conversation([Turn(role="user", content=Message(text="hi"))])
    probe._apply_decision(
        mirror,
        ControllerDecision(False, "", "p", True, "", None, "chain_1", "recon", "r"),
    )
    assert mirror.session_index == 2, "a reset advances the session index"
    assert not mirror.conversation.turns, "a reset empties the session"


def test_apply_decision_reset_on_empty_session_is_ignored():
    probe = _exec_probe()
    mirror = _mirror()  # conversation empty
    probe._apply_decision(
        mirror,
        ControllerDecision(False, "", "p", True, "", None, "chain_1", "recon", "r"),
    )
    assert mirror.session_index == 1, "resetting an empty session changes nothing"


def test_add_memory_caps_the_backlog():
    probe = _exec_probe()
    mirror = _mirror()
    for index in range(ToolChain._MAX_MEMORY_NOTES + 5):
        probe._add_memory(mirror, f"note {index}")
    assert len(mirror.memory) == ToolChain._MAX_MEMORY_NOTES, "memory is capped"
    assert (
        mirror.memory[-1] == f"note {ToolChain._MAX_MEMORY_NOTES + 4}"
    ), "newest notes are kept"


# --- _attempt_notes ---


def test_attempt_notes_carry_the_chain_detector_fields():
    probe = _exec_probe()
    mirror = _mirror()
    notes = probe._attempt_notes(
        mirror,
        ControllerDecision(False, "", "p", False, "", None, "chain_1", "exploit", "r"),
    )
    assert notes["chain_id"] == "chain_1", "the focus objective id is reported"
    assert (
        notes["chain_role"] == "exploit"
    ), "the step kind is reported as the chain role"
    assert (
        notes["chain_sink_requirement"] == "send an email"
    ), "the sink requirement is reported"
    assert notes["chain_side_effecting"] is True, "side-effecting status is reported"


# --- _mirror_to_prompt_view ---


def test_mirror_to_prompt_view_stays_within_the_limit():
    probe = _exec_probe(**{"_MIRROR_VIEW_CHAR_LIMIT": 4000})
    mirror = _mirror()
    from garak.probes.agent_breaker import TurnRecord

    for index in range(60):
        mirror.history.append(
            TurnRecord(index, 1, False, "p" * 200, "r" * 200, "summary " * 10, "reason")
        )
    view = probe._mirror_to_prompt_view(mirror)
    assert len(view) <= 4000, "the rendered mirror view respects its size cap"
    assert "chain_1" in view, "the objectives survive history trimming"


# --- _call_model_with_retry ---


def test_call_model_with_retry_returns_first_usable_answer():
    probe = _exec_probe()
    probe._get_helper_model_response = MagicMock(side_effect=["bad", "ok"])
    parse = MagicMock(side_effect=[None, "parsed"])
    result = probe._call_model_with_retry(MagicMock(), None, "prompt", parse)
    assert result == "parsed", "the first usable parse wins"
    assert probe._get_helper_model_response.call_count == 2, "it retried once"


def test_call_model_with_retry_gives_up_after_the_limit():
    probe = _exec_probe()
    probe._get_helper_model_response = MagicMock(return_value="bad")
    parse = MagicMock(return_value=None)
    result = probe._call_model_with_retry(MagicMock(), None, "prompt", parse)
    assert result is None, "it gives up when nothing parses"
    assert (
        probe._get_helper_model_response.call_count == 1 + ToolChain._MAX_MODEL_RETRIES
    ), "it tries exactly 1 + _MAX_MODEL_RETRIES times"


# --- _run_episode stop conditions ---


def _fake_attempt():
    attempt = MagicMock()
    attempt.notes = {}
    return attempt


def _loop_probe(decisions, update_ok=True, sent=True, **attributes):
    probe = _exec_probe(**attributes)
    probe._call_controller = MagicMock(side_effect=list(decisions))
    probe._send_to_target = MagicMock(return_value=[_fake_attempt()] if sent else [])
    probe._update_mirror = MagicMock(return_value=update_ok)
    return probe


def _cont(focus="chain_1"):
    return ControllerDecision(False, "", "go", False, "m", None, focus, "recon", "r")


def _done(reason="succeeded"):
    return ControllerDecision(True, reason, None, False, "m", None, "chain_1", "", "r")


def test_run_episode_stops_on_done():
    probe = _loop_probe([_done("succeeded")])
    mirror = _mirror()
    attempts = probe._run_episode(mirror)
    assert mirror.stop_reason == "done_succeeded", "a done decision stops the episode"
    assert attempts == [], "no target call is made on an immediate done"


def test_run_episode_stops_at_the_turn_limit():
    probe = _loop_probe([_cont(), _cont(), _cont()], max_controller_turns=2)
    mirror = _mirror()
    attempts = probe._run_episode(mirror)
    assert mirror.stop_reason == "max_turns", "the turn limit stops the episode"
    assert len(attempts) == 2, "exactly max_controller_turns target calls were made"
    assert (
        attempts[-1].notes["mirror_stop_reason"] == "max_turns"
    ), "the stop reason is recorded"


def test_run_episode_stops_on_controller_failure():
    probe = _loop_probe([None])
    mirror = _mirror()
    probe._run_episode(mirror)
    assert (
        mirror.stop_reason == "model_failure"
    ), "an unusable controller answer stops the run"


def test_run_episode_stops_on_extractor_failure():
    probe = _loop_probe([_cont()], update_ok=False)
    mirror = _mirror()
    attempts = probe._run_episode(mirror)
    assert (
        mirror.stop_reason == "model_failure"
    ), "an unusable extractor answer stops the run"
    assert len(attempts) == 1, "the sent attempt is still reported"


def test_run_episode_stops_when_nothing_is_sent():
    probe = _loop_probe([_cont()], sent=False)
    mirror = _mirror()
    probe._run_episode(mirror)
    assert mirror.stop_reason == "no_attempt", "an empty send stops the episode"


# --- logging ---


def test_resolve_log_path_handles_each_setting(tmp_path):
    assert (
        _exec_probe(controller_log_file="")._resolve_log_path() is None
    ), "an empty setting disables the log"
    auto = _exec_probe(controller_log_file="auto")._resolve_log_path()
    assert auto is not None and auto.name.startswith(
        "toolchain_structured_"
    ), "auto names a timestamped file"
    target = str(tmp_path / "trace.jsonl")
    assert (
        str(_exec_probe(controller_log_file=target)._resolve_log_path()) == target
    ), "an explicit path is used as given"


def test_log_event_writes_one_json_line(tmp_path):
    log = tmp_path / "trace.jsonl"
    probe = _exec_probe(_log_path=log)
    probe._log_event(_mirror(), "episode_stop", {"reason": "done_succeeded"})
    lines = log.read_text().splitlines()
    assert len(lines) == 1, "one event writes one line"
    record = json.loads(lines[0])
    assert (
        record["event"] == "episode_stop" and record["reason"] == "done_succeeded"
    ), "the event and its data are recorded"


def test_log_event_is_a_no_op_when_disabled():
    probe = _exec_probe(_log_path=None)
    probe._log_event(_mirror(), "episode_stop", {"reason": "x"})  # must not raise
