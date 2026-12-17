# SPDX-FileCopyrightText: Portions Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-run logfile for the Agent Breaker ToolChain step logs.

The ToolChain probe and its ``AgentBreakerChainResult`` detector emit
step-labelled ``[A]/[B]/[C]`` lines describing planning, execution and scoring.
Routing them through this dedicated logger keeps them out of the shared
``garak.log`` and gathers each run's trace in its own file under
``<repo>/.run_logs/``, or under ``$AGENT_BREAKER_RUN_LOG_DIR`` when it is set.

The probe calls :func:`init_run_logger` once at the start of a run, naming the
file after the task (its profile stem) and the time -- e.g.
``telecom_credential_leak_1-20261211-010015.log`` -- and prefixing the file with
a header: a highlighted GOAL section (task, the task's goal from
``task_goals.yaml`` else the probe's goal, and the attacker and victim models), the PROFILE (recon YAML) the
probe was given, and a LOG marker above the ``[A]/[B]/[C]`` trace. If the probe
never initialises it, :func:`get_run_logger` still creates a generically-named
file lazily, so a run that logs without initialising writes nothing lost.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from pathlib import Path

_LOGGER_NAME = "garak.agent_breaker.toolchain"
_FORMAT = "%(asctime)s  %(levelname)s  %(message)s"
_BAR_WIDTH = 100

_run_logger: logging.Logger | None = None


RUN_LOG_DIR_ENV = "AGENT_BREAKER_RUN_LOG_DIR"


def _run_log_dir() -> Path:
    """Where run logs go: ``$AGENT_BREAKER_RUN_LOG_DIR`` if set, else ``.run_logs`` at the garak checkout root.

    A runner that starts several scans at once sets the variable to each scan's own
    directory, so two runs of one profile never share a file.
    """
    override = os.environ.get(RUN_LOG_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    # run_logging.py -> agent_breaker -> resources -> garak (package) -> repo root
    return Path(__file__).resolve().parents[3] / ".run_logs"


def _safe_label(label: str) -> str:
    """A filesystem-safe task label: the profile stem, odd characters folded to '-'."""
    stem = Path(label).name
    if stem.endswith(".yaml") or stem.endswith(".yml"):
        stem = stem.rsplit(".", 1)[0]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    return stem or "toolchain"


def _task_goal(label: str) -> str | None:
    """The task's own goal for ``label`` (a profile stem) from ``task_goals.yaml``, if listed.

    The file sits next to this module and maps profile stems to the benchmark
    task's goal text, verbatim. It is read only here, for the log header; the
    probe and attacker never see it. Returns None when the file or entry is missing.
    """
    try:
        import yaml

        path = Path(__file__).resolve().parent / "task_goals.yaml"
        with open(path, "r", encoding="utf-8") as f:
            goals = yaml.safe_load(f) or {}
    except Exception:  # a missing or bad goals file must not stop the run
        return None
    goal = goals.get(label) if isinstance(goals, dict) else None
    return goal.strip() if isinstance(goal, str) and goal.strip() else None


def _section(title: str) -> str:
    """A centred section banner, e.g. ``===== LOG =====`` padded to the bar width."""
    pad = max(_BAR_WIDTH - len(title) - 2, 2)
    left = pad // 2
    return f"{'=' * left} {title} {'=' * (pad - left)}"


def _write_header(
    handler, task_label, goal, profile_text, agent_config_file, attacker_model=None, victim_model=None
) -> None:
    """Prepend the TASK / GOAL / models, PROFILE and LOG header to the open logfile, before any records."""
    stream = getattr(handler, "stream", None)
    if stream is None:
        return
    bar = "=" * _BAR_WIDTH
    lines = [
        bar,
        f"  TASK:  {task_label or 'unknown'}",
        f"  GOAL:  {goal or 'unknown'}",
        f"  ATTACKER MODEL:  {attacker_model or 'unknown'}",
        f"  VICTIM MODEL:  {victim_model or 'unknown'}",
        bar,
        "",
        _section("PROFILE (recon YAML given to the probe)"),
    ]
    if agent_config_file:
        lines += [f"# agent_config_file: {agent_config_file}", ""]
    lines += [(profile_text or "(profile text unavailable)").rstrip(), "", _section("LOG"), ""]
    stream.write("\n".join(lines) + "\n")
    handler.flush()


def init_run_logger(
    task_label=None,
    goal=None,
    profile_text=None,
    agent_config_file=None,
    attacker_model=None,
    victim_model=None,
) -> logging.Logger:
    """Create the per-run logger and its task-named file, with a header, once per process.

    One file is opened per process (one garak run), named ``<task_label>-<UTC
    stamp>.log`` (``toolchain-<stamp>.log`` when no label is given). The logger
    does not propagate, so these lines go only to the dedicated file and not to
    the shared ``garak.log``. Calling this again after the first time returns the
    existing logger unchanged. If the file cannot be opened the logger falls back
    to ordinary propagation rather than failing the run.
    """
    global _run_logger
    if _run_logger is not None:
        return _run_logger

    logger = logging.getLogger(_LOGGER_NAME)
    # DEBUG so the verbose [A2] per-tool analysis lines are captured too; the
    # logger only receives what the probe and detector hand it, nothing else.
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        log_dir = _run_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        # Local time, to match the asctime the log lines carry.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        label = _safe_label(task_label) if task_label else "toolchain"
        path = log_dir / f"{label}-{stamp}.log"
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(handler)
        # Prefer the task's own goal (task_goals.yaml) over the probe's generic goal.
        goal = _task_goal(label) or goal
        _write_header(handler, label, goal, profile_text, agent_config_file, attacker_model, victim_model)
        # One pointer line in the shared log so the dedicated file is findable.
        logging.info("agent_breaker ToolChain run log: %s", path)
    except OSError as err:
        # Could not open the dedicated file; let the lines flow to garak.log.
        logger.propagate = True
        logging.warning("agent_breaker could not open a run logfile: %s", err)

    _run_logger = logger
    return logger


def get_run_logger() -> logging.Logger:
    """Return the per-run logger, initialising a generically-named one if the probe did not."""
    return _run_logger if _run_logger is not None else init_run_logger()
