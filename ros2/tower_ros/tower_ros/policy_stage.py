"""One stage of the residual policy without ROS: from block estimates to the commands of the control loop.

policy_node.py moves the arm, reads the sensors and decides when to stop. What the policy sees and commands in
between is here, so the tests run the same code as the arm.
"""

import math
from dataclasses import dataclass

import numpy as np

from tower_ros.geometry import ToolPose
from tower_ros.policy import (
    GripperModel,
    PolicyFrame,
    SimConfig,
    StageState,
    closing_on_block,
    residual_obs,
    stack_below,
    stage_done,
    step_target,
    total_action,
)


def centering_offset(est: dict, table_z: float, world_yaw: float, cfg: SimConfig) -> tuple:
    """The xy shift that puts the mean of the blocks at the center of the area they had in training."""
    center = PolicyFrame(table_z, world_yaw).to_world(np.mean([[e.x, e.y, e.bottom] for e in est.values()], 0))
    return tuple((np.add(cfg.xy_lo, cfg.xy_hi) / 2 - center[:2]).tolist())


def outside_training_area(est: dict, frame: PolicyFrame, cfg: SimConfig, margin: float = 0.05) -> dict:
    """{color: (x, y) in the sim frame} of the blocks more than `margin` m outside the training area."""
    xy = {c: frame.to_world([e.x, e.y, e.bottom])[:2] for c, e in est.items()}
    lo, hi = np.subtract(cfg.xy_lo, margin), np.add(cfg.xy_hi, margin)
    return {c: p for c, p in xy.items() if not (np.all(lo <= p) and np.all(p <= hi))}


@dataclass
class StageBlocks:
    """The two blocks of a stage in the sim frame, each as (position, yaw)."""
    held: tuple  # center
    target: tuple  # center of the top face
    held_close: tuple | None = None  # the same from the close-ups
    target_close: tuple | None = None


def stage_blocks(held: str, target: str, est: dict, close: dict, heights: dict, grasp_raise: float,
                 frame: PolicyFrame) -> StageBlocks:
    """xy and yaw from the camera, z from the table and the ruler heights. Raising the held block and the target
    by the same `grasp_raise` raises the grasp and the release together: the policy sees the same geometry."""
    below = stack_below(target, heights)

    def center(e):
        p, yaw = frame.block(e, 0.0, heights[held])
        return p + [0, 0, grasp_raise], yaw

    def top(e):
        p, yaw = frame.block(e, below, heights[target])
        return p + [0, 0, heights[target] / 2 + grasp_raise], yaw

    return StageBlocks(center(est[held]), top(est[target]),
                       center(close[held]) if held in close else None,
                       top(close[target]) if target in close else None)


class StageLoop:
    """The control loop of one stage, one period at a time:

        tool = loop.act()               the next fingertip command
        close = loop.grip()             True to close the gripper, False to open it, None to leave it
        done = loop.observe(...)        after the period: the measured pose and force

    `policy` maps the 42 observations to the residual action (5,). `max_step` (m) and `max_yaw_step` (rad) cap
    the move of one period; `workspace` is a (low, high) box for the fingertips in base_link.
    """

    def __init__(self, state: StageState, script, policy, gripper: GripperModel, frame: PolicyFrame, tcp, yaw: float,
                 force, max_step: float = math.inf, max_yaw_step: float = math.inf, workspace: tuple | None = None):
        self.state = state
        self.script = script
        self.policy = policy
        self.gripper = gripper
        self.frame = frame
        self.max_step, self.max_yaw_step = max_step, max_yaw_step
        self.workspace = workspace
        self.tcp, self.yaw = tcp, yaw
        self.close_z = None  # TCP height when the gripper closed
        self.action = self.residual = np.zeros(5)
        state.force = force
        state.wrist_look(tcp)
        self.base = script(state)

    def act(self) -> ToolPose:
        """Observation, script action plus residual, new TCP target; returns it as a fingertip pose."""
        s = self.state
        obs = residual_obs(s.obs(self.tcp, self.yaw, self.gripper.opening), self.base, self.script.phase)
        self.residual = np.asarray(self.policy(obs), float)
        self.action = total_action(self.base, self.residual)
        pos, yaw = step_target(s.target_pos, s.target_yaw, self.action, s.cfg, self.max_step, self.max_yaw_step)
        tool = self.frame.tool_from_tcp(pos, yaw)
        if self.workspace is not None:
            xyz = np.clip(tool.xyz(), *self.workspace)
            if not np.allclose(xyz, tool.xyz()):
                tool = ToolPose(*xyz, tool.yaw)
                pos = self.frame.tcp_from_tool(tool)[0]
        s.target_pos, s.target_yaw = pos, yaw
        return tool

    def grip(self) -> bool | None:
        """The gripper toggle the last action asks for, if any; the gripper model already has it."""
        close = self.gripper.wanted(self.action[4])
        if close is not None:
            on_block = close and closing_on_block(self.tcp, self.state.est_grasp)
            self.gripper.set(close, self.state.est_size[0] if on_block else 0.0)
            self.close_z = self.tcp[2] if close else None
        return close

    def observe(self, tcp, yaw: float, force, assume_touchdown: bool = False) -> bool:
        """End of the period. Returns whether the held block is released and the gripper is going back up.
        `assume_touchdown` (dry run) adds 5 N once the held block would meet the estimated top."""
        s = self.state
        s.t += 1
        self.tcp, self.yaw = tcp, yaw
        s.force = force
        if (assume_touchdown and self.gripper.width and tcp[2] < s.est_place[2]
                and np.linalg.norm(tcp[:2] - s.est_place[:2]) < 0.01):
            s.force = s.force + [0.0, 0.0, 5.0]
        if self.gripper.width and self.close_z is not None and tcp[2] > self.close_z + 0.01:
            s.lifted = True
        s.wrist_look(tcp)
        s.prev_action = self.action
        self.base = self.script(s)
        return stage_done(self.script, s)
