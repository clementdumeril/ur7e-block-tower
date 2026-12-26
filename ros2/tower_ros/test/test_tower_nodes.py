"""The two nodes from main() to the last command, on the fake cell of fake_ros.py: the tower gets built, every
documented stop stops the arm, a dry run sends nothing, and config/tower.yaml matches the declared parameters."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fake_ros import FakeCell, load_node

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
WRENCH = "/force_torque_sensor_broadcaster/wrench"

needs_policy = pytest.mark.skipif(not (REPO / "runs/tower_v6/policy.npz").exists(), reason="no exported policy here")


def documented(section):
    """The parameters of one node in tower.yaml: the values set, and the commented defaults."""
    text = (PACKAGE / "config/tower.yaml").read_text().split(f"\n{section}:\n")[1]
    set_, default = {}, {}
    for line in text.split("\n\n")[0].splitlines():
        m = re.match(r"    (# )?(\w+): (.+?)(\s+#.*)?$", line)
        if m:
            value = {"true": True, "false": False, ".nan": float("nan")}.get(m[3], m[3])
            try:
                value = ast.literal_eval(m[3])
            except (SyntaxError, ValueError):
                pass
            (default if m[1] else set_)[m[2]] = value
    return set_, default


@pytest.fixture
def run(monkeypatch, tmp_path):
    """run(node, fault=None, answers=(), **params) runs main() with tower.yaml and returns the cell. `fault` is
    called with the cell at every tick; `answers` are the operator's, then Enter in step mode and q after a stop."""

    def run(name, fault=None, answers=(), **params):
        section = {"tower_node": "tower", "policy_node": "tower_policy"}[name]
        paths = {"gripper_state_file": str(tmp_path / "gripper"), "repo": str(REPO)}
        cell = FakeCell({**documented(section)[0], **paths, **params})
        answers = list(answers)
        cell.prompts = []

        def answer(prompt):
            cell.prompts.append(prompt)
            return answers.pop(0) if answers else ("q" if "[stopped]" in prompt else "")

        monkeypatch.setattr("builtins.input", answer)
        node = load_node(monkeypatch, cell, name)
        if name == "tower_node":
            monkeypatch.setattr(node.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=0))
        if fault:
            advance = cell.advance
            cell.advance = lambda dt: (advance(dt), fault(cell))
        node.main()
        return cell

    return run


def tower_built(cell):
    green, black, red = (cell.blocks[c] for c in ("green", "black", "red"))
    return (not cell.closed and np.hypot(black[0] - green[0], black[1] - green[1]) < 0.008
            and np.hypot(red[0] - black[0], red[1] - black[1]) < 0.008
            and black[2] == pytest.approx(green[2] + green[3]) and red[2] == pytest.approx(black[2] + black[3]))


def carrying(cell, color="black"):
    return cell.held == color and cell.tip[2] > cell.table + 0.045


@pytest.mark.parametrize("name", ["tower_node", pytest.param("policy_node", marks=needs_policy)])
def test_builds_the_tower(run, name):
    cell = run(name)
    assert cell.lines[-1] == "Tower done"
    assert tower_built(cell)
    planned = sum(command[0] == "goal" for command in cell.log)
    assert len(cell.prompts) >= (planned if name == "policy_node" else planned + 4)  # step mode asks before each


@pytest.mark.parametrize("name", ["tower_node", pytest.param("policy_node", marks=needs_policy)])
def test_dry_run_sends_nothing(run, name):
    cell = run(name, dry_run=True)
    assert cell.lines[-1] == "Tower done"
    assert cell.log == [] and not cell.closed


@needs_policy
@pytest.mark.parametrize("fault, message", [
    (dict(extra_force=20.0), "over guard_force"),
    (dict(frozen=True), "not following"),
    (dict(program=False), "robot program stopped"),
    (dict(silent={WRENCH}), "wrench topic stopped"),
    (dict(silent={"/joint_states"}), "/joint_states stopped"),
])
def test_policy_loop_stops_and_holds(run, fault, message):
    def break_it(cell):
        if carrying(cell):
            cell.__dict__.update(fault)

    cell = run("policy_node", break_it, stages=1)
    assert message in cell.lines[-1]
    kind, points = cell.log[-1]  # the last command holds the arm at the last measured position
    assert kind == "stream" and points[0][0] == pytest.approx(0.1)
    if "silent" not in fault:
        assert np.linalg.norm(points[0][1][:3] - cell.q[:3]) < 0.02
    assert cell.closed


@needs_policy
def test_policy_step_limit(run):
    cell = run("policy_node", stages=1, step_limit=10)
    assert "did not finish in 10 steps" in cell.lines[-1]
    assert cell.log[-1][0] == "stream" and cell.log[-1][1][0][0] == pytest.approx(0.1)


@pytest.mark.parametrize("fault, message", [
    (dict(extra_force=20.0), "more than 15 N on the wrist"),
    (dict(silent={WRENCH}), "wrench topic stopped during a move"),
])
def test_script_stops_and_waits_for_the_operator(run, fault, message):
    def break_it(cell):
        if carrying(cell):
            cell.__dict__.update(fault)

    cell = run("tower_node", break_it)
    assert message in cell.lines[-1]
    assert cell.log[-1] == ("cancel",)
    assert "[stopped]" in cell.prompts[-1]


def test_script_resumes_with_the_next_block(run):
    """Stopped with the red block in the gripper: after Enter it opens, skips the black block and finishes."""
    bumps = []

    def bump(cell):
        if carrying(cell, "red") and not bumps:
            bumps.append(cell.t)
            cell.extra_force = 20.0
        elif cell.log[-1:] == [("cancel",)]:
            cell.extra_force = 0.0

    cell = run("tower_node", bump, step=False, answers=[""])
    assert any("already on the green block" in line for line in cell.lines)
    assert cell.lines[-1] == "Tower done" and tower_built(cell)


@pytest.mark.parametrize("name, section", [("tower_node", "tower"), ("policy_node", "tower_policy"),
                                           ("perception_node", "tower_perception")])
def test_every_parameter_is_in_tower_yaml(monkeypatch, name, section):
    if name == "policy_node" and not (REPO / "runs/tower_v6/policy.npz").exists():
        pytest.skip("no exported policy here")
    cell = FakeCell({"repo": str(REPO)})
    node = load_node(monkeypatch, cell, name)
    {"tower_node": lambda: node.TowerRobot(), "policy_node": lambda: node.TowerPolicy(),
     "perception_node": lambda: node.TowerPerception()}[name]()
    values, defaults = documented(section)
    assert set(values) | set(defaults) == set(cell.declared)
    for key, value in defaults.items():
        np.testing.assert_equal(value, cell.declared[key], err_msg=key)


def test_fast_profile_only_changes_known_parameters():
    fast = re.findall(r"^    (\w+): ", (PACKAGE / "config/tower_fast.yaml").read_text(), re.M)
    values, defaults = documented("tower")
    assert fast and set(fast) <= set(values) | set(defaults)
    assert not {"slow_speed", "contact_force", "approach_force", "guard_force"} & set(fast)
