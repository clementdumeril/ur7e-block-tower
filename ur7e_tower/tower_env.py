"""Stack the lab blocks into a tower with a UR arm and a Hand-E gripper.

One episode places one block: the middle block on the base (stage 0) or the top block on the middle one (stage 1).
next_stage() chains the two without resetting the physics, as on the real arm. Block poses are camera estimates,
drawn once per stage and replaced by a closer wrist-camera estimate once the TCP is above the block.
"""

import gymnasium as gym
import mujoco
import numpy as np

from ur7e_tower.config import TowerConfig
from ur7e_tower.ik import Q_SEED, DiffIK, down_rotation, quat_z
from ur7e_tower.scene import (
    BASE_HEIGHT,
    FINGER_LEN,
    GRIP_SPEED,
    HANDE_BODY,
    MAX_OPEN,
    TCP_Z,
    build_model,
    solver_failed,
    stiffen_arm,
)

BLOCKS = ("green", "black", "red")  # bottom to top, as in the lab
STAGES = (("black", "green"), ("red", "black"))  # (held, target) per stage
BLOCK_RGBA = {"green": "0.2 0.75 0.3 1", "black": "0.06 0.06 0.06 1", "red": "0.85 0.1 0.08 1"}
BLOCK_HALF = 0.03  # half size the boxes are compiled with; every reset sets the real one

GRIP = 4  # index of the gripper in the action
TIP_BELOW_TCP = HANDE_BODY + FINGER_LEN - TCP_Z
OBS_CENTER = np.array([0.5, 0.0, 0.1])
JAW_MARGIN = 0.006  # the held blocks are at least this much narrower than the open gripper

SUCCESS_BONUS = 10.0
FAILURE_PENALTY = 3.0  # protective stop, dropped, toppled or knocked block
HIT_PENALTY = 0.2  # per step with the gripper touching the table or another block
ACTION_PENALTY = 0.01  # times the squared norm of the action

LIFTED = 0.01  # m above its start height: the held block has left the table
KNOCKED = 0.01  # m from its start position: another block was pushed
ON_TOP = 0.003  # m between the bottom of the held block and the top of the target, at most, once placed
KNOCK_SPEED = 2.0  # m/s of another block: a protective stop
DIVERGED_SPEED = 10.0  # m/s of any block: no contact does that, the solver diverged
COS_UPRIGHT = np.cos(np.deg2rad(5.0))
COS_TOPPLED = np.cos(np.deg2rad(15.0))

SETTLE_STEPS = 150  # simulation steps after a reset, for the blocks to come to rest

WORLD_XML = f"""
<worldbody>
  <light name="sun" pos="0.5 0 1.6" dir="0 0 -1" directional="true" diffuse="0.6 0.6 0.6"/>
  <geom name="table" type="plane" size="1.5 1.5 0.05" material="table" conaffinity="3"/>
  <geom name="pedestal" type="cylinder" size="0.08 {BASE_HEIGHT / 2}" pos="0 0 {BASE_HEIGHT / 2}"
        rgba="0.3 0.3 0.32 1"/>
  {"".join(f'''
  <body name="{b}" pos="0.5 {0.1 * k} {BLOCK_HALF}">
    <freejoint name="{b}_free"/>
    <geom name="{b}" type="box" size="{BLOCK_HALF} {BLOCK_HALF} {BLOCK_HALF}" mass="0.03" conaffinity="3"
          rgba="{BLOCK_RGBA[b]}" friction="0.6 0.005 0.0001" condim="4" solref="0.004 1"
          solimp="0.95 0.99 0.0005"/>
  </body>''' for k, b in enumerate(BLOCKS))}
</worldbody>
"""


def wrap_quarter(angle: float) -> float:
    """Angle difference for a square block held by a gripper: symmetric under a quarter turn."""
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


def finger_above_bottom(cfg: TowerConfig, height: float) -> float:
    """Fingertips over the held block's bottom: cfg.finger_above_bottom, or higher so the palm clears the top."""
    if cfg.palm_above_top is None:
        return cfg.finger_above_bottom
    return max(cfg.finger_above_bottom, height - FINGER_LEN + cfg.palm_above_top)


def carry_latch(carried: bool, closed: bool, tcp: np.ndarray, est_grasp: np.ndarray, tol: float = 0.015) -> bool:
    """Whether the block was taken this stage, from what the real arm knows too: set when the gripper closes with
    the TCP within tol of the grasp estimate on every axis, cleared when it opens there again (a grasp given up).
    Opening anywhere else, as over the tower, keeps it."""
    if np.all(np.abs(np.asarray(tcp, float) - est_grasp) < tol):
        return bool(closed)
    return carried


def outcome(info: dict) -> str:
    """How an episode ended: success, toppled, knocked, dropped, stop (protective), unstable or timeout."""
    if info["is_success"]:
        return "success"
    return info["failure"] or ("stop" if info["stopped"] else "unstable" if info.get("unstable") else "timeout")


class TowerEnv(gym.Env):
    """Pick one block and place it on the tower, at 20 Hz.

    Action, 5 values in [-1, 1]. In a share of the episodes (latency_prob) it is applied one step late.

        0-2   displacement of the TCP target along x, y, z     x max_dpos (15 mm)
        3     rotation of the TCP target about the vertical    x max_dyaw (0.15 rad)
        4     finger speed, -1 close, +1 open                  x GRIP_SPEED (0.1 m/s)

    Observation, 29 values. Positions are in the world frame (z = 0 on the table), m; angles in rad.

        0-2    TCP position minus OBS_CENTER
        3-4    cos, sin of the TCP yaw
        5      finger opening, 0 closed to 1 open
        6-8    grasp position (estimate) minus TCP position
        9      yaw from the TCP to the held block (estimate), modulo a quarter turn
        10-12  release position (estimate) minus TCP position
        13     yaw from the TCP to the target block (estimate), modulo a quarter turn
        14-15  width and height of the held block (estimate), dm
        16     width of the target block (estimate), dm
        17-18  1 once the wrist camera has seen the held block, the target block
        19-21  wrist force in the TCP frame, zeroed at the start of the stage, N / 10
        22-26  previous action
        27     1 once the gripper has closed on the block (carry_latch); older configs: elapsed time, or 0
        28     stage, 0 or 1

    Reward: the change of a potential that grows from reaching to a released placement (_potential), minus small
    costs for touching obstacles and for large actions, plus SUCCESS_BONUS or minus FAILURE_PENALTY at the end.

    The episode ends on a success (placed, released and cleared, see TowerConfig), a failure (block toppled, knocked
    or dropped) or a protective stop, and is truncated after episode_steps or when the solver diverges.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: TowerConfig | None = None, render_mode: str | None = None):
        self.cfg = cfg or TowerConfig()
        self.render_mode = render_mode
        self.model = build_model(WORLD_XML)
        self.model.opt.timestep = self.cfg.sim_dt
        self.model.opt.noslip_iterations = self.cfg.noslip_iterations
        self.data = mujoco.MjData(self.model)
        self.n_sub = int(round(self.cfg.control_dt / self.cfg.sim_dt))
        self.ik = DiffIK(self.model)

        m = self.model
        self.finger_qadr = [m.jnt_qposadr[m.joint(n).id] for n in ("finger_left", "finger_right")]
        # More armature, as for a geared drive: with the stiff coupling between the fingers, a closed gripper would
        # chatter in place and never reopen. The stiffer limits keep the stroke at 25 mm.
        for n in ("finger_left", "finger_right"):
            m.dof_armature[m.jnt_dofadr[m.joint(n).id]] = 0.1
            m.jnt_solref[m.joint(n).id] = (0.005, 1.0)
        self.qadr = {b: m.jnt_qposadr[m.joint(f"{b}_free").id] for b in BLOCKS}
        self.dadr = {b: m.jnt_dofadr[m.joint(f"{b}_free").id] for b in BLOCKS}
        self.arm_act = stiffen_arm(m)
        self.grip_act = m.actuator("gripper").id
        self.tcp_sid = m.site("tcp").id
        self.ft_adr = m.sensor_adr[m.sensor("wrist_force").id]
        self.gid = {n: m.geom(n).id for n in ("pad_left", "pad_right", "hande_body", "camera_mount", "table", *BLOCKS)}
        self.bid = {b: m.body(b).id for b in BLOCKS}
        self.gripper_geoms = np.array([self.gid[n] for n in ("hande_body", "camera_mount", "pad_left", "pad_right")])
        self.pad_geoms = np.array([self.gid["pad_left"], self.gid["pad_right"]])

        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (29,), np.float32)
        self._renderer = None
        self._camera = None

    # ------------------------------------------------------------------ reset

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """options={"stage": 0 or 1} picks the stage; by default it is drawn from cfg.stage_probs."""
        super().reset(seed=seed)
        stage = (options or {}).get("stage")
        for _ in range(20):
            if self._randomize(self.np_random, stage) and self._settle():
                break
        else:
            raise RuntimeError("could not place stable blocks in 20 tries")
        self._start_stage(self.stage)
        return self._obs(), self._info(False)

    def next_stage(self) -> tuple[np.ndarray, dict]:
        """After the middle block is on the base: go on with the top block, from the current state."""
        if self.stage != 0:
            raise RuntimeError("next_stage() follows stage 0")
        self._start_stage(1)
        return self._obs(), self._info(False)

    def _randomize(self, rng: np.random.Generator, stage: int | None) -> bool:
        """A new scene. Returns False when it has to be drawn again."""
        if stage is None:
            p = np.asarray(self.cfg.stage_probs, float)
            stage = int(rng.choice(len(STAGES), p=p / p.sum()))
        self.stage = stage
        mujoco.mj_resetData(self.model, self.data)
        self._draw_physics(rng)
        poses = self._draw_block_poses(rng, stage)
        if poses is None:
            return False
        for b, (pos, yaw) in poses.items():
            qa = self.qadr[b]
            self.data.qpos[qa:qa + 3] = pos
            self.data.qpos[qa + 3:qa + 7] = quat_z(yaw)
        return self._place_arm(rng, stage, poses)

    def _draw_physics(self, rng: np.random.Generator):
        """Block sizes and masses, frictions and grip force."""
        cfg, m = self.cfg, self.model
        self.sizes = {}  # block -> (width, height)
        for b, (w, h) in zip(BLOCKS, (cfg.base_size, cfg.mid_size, cfg.top_size)):
            w += rng.uniform(-cfg.size_jitter, cfg.size_jitter)
            h += rng.uniform(-cfg.size_jitter, cfg.size_jitter)
            if b != "green":
                w = min(w, 2 * MAX_OPEN - JAW_MARGIN)
            half = (w / 2, w / 2, h / 2)
            g, bid = self.gid[b], self.bid[b]
            m.geom_size[g] = half
            m.geom_aabb[g] = (0, 0, 0, *half)
            m.geom_rbound[g] = np.linalg.norm(half)
            m.geom_friction[g, 0] = rng.uniform(*cfg.block_friction)
            mass = rng.uniform(*cfg.block_mass)
            m.body_mass[bid] = mass
            m.body_inertia[bid] = mass / 12 * np.array([w**2 + h**2, w**2 + h**2, 2 * w**2])
            m.body_ipos[bid] = 0
            m.body_iquat[bid] = (1, 0, 0, 0)
            self.sizes[b] = np.array([w, h])
        for pad in ("pad_left", "pad_right"):
            m.geom_friction[self.gid[pad], 0] = rng.uniform(*cfg.pad_friction)
        force = rng.uniform(*cfg.grip_force)
        m.actuator_forcerange[self.grip_act] = (-force, force)
        # MuJoCo derives the contact softness from the masses when it compiles the model. Without this update, a
        # block heavier than its compiled mass can make the solver diverge in the grasp.
        mujoco.mj_setConst(m, self.data)

    def _draw_block_poses(self, rng: np.random.Generator, stage: int) -> dict | None:
        """block -> (center, yaw), or None when the blocks do not fit min_gap apart."""
        cfg = self.cfg
        on_table = BLOCKS if stage == 0 else ("green", "red")
        spots = []
        for _ in range(200):
            p = rng.uniform(cfg.xy_lo, cfg.xy_hi)
            if all(np.linalg.norm(p - q) >= cfg.min_gap for q in spots):
                spots.append(p)
                if len(spots) == len(on_table):
                    break
        else:
            return None
        poses = {b: (np.array([*p, self.sizes[b][1] / 2]), rng.uniform(-np.pi, np.pi))
                 for b, p in zip(on_table, spots)}
        if stage == 1:  # the middle block is on the base already, a little off
            r, a = cfg.stack_offset * np.sqrt(rng.random()), rng.uniform(-np.pi, np.pi)
            base_pos, base_yaw = poses["green"]
            poses["black"] = (np.array([base_pos[0] + r * np.cos(a), base_pos[1] + r * np.sin(a),
                                        self.sizes["green"][1] + self.sizes["black"][1] / 2]),
                              base_yaw + rng.normal(0, cfg.stack_yaw))
        return poses

    def _place_arm(self, rng: np.random.Generator, stage: int, poses: dict) -> bool:
        """The open gripper over the held block or the target. Returns False when the IK misses the start pose."""
        cfg, m, d = self.cfg, self.model, self.data
        held, target = STAGES[stage]
        tallest = max(pos[2] + self.sizes[b][1] / 2 for b, (pos, _) in poses.items())
        if rng.random() < cfg.start_over_target:
            start = np.array([*poses[target][0][:2],
                              tallest + TIP_BELOW_TCP + rng.uniform(*cfg.start_over_target_above)])
        else:
            start = np.array([*(poses[held][0][:2] + rng.uniform(-cfg.start_xy_spread, cfg.start_xy_spread, 2)),
                              tallest + TIP_BELOW_TCP + rng.uniform(*cfg.start_above)])
        start = np.clip(start, cfg.target_lo, cfg.target_hi)
        yaw = rng.uniform(-np.pi, np.pi)
        q = self.ik.solve(Q_SEED, start, down_rotation(yaw), iters=200, tol=1e-7)
        if np.linalg.norm(self.ik.fk(q)[0] - start) > 2e-3:
            return False
        d.qpos[self.ik.qadr] = q
        d.ctrl[self.arm_act] = q
        d.qpos[self.finger_qadr] = MAX_OPEN
        d.ctrl[self.grip_act] = GRIP_SPEED
        mujoco.mj_forward(m, d)

        self.q_cmd = q
        self.target_pos = start
        self.target_yaw = yaw
        return True

    def _settle(self) -> bool:
        """Lets the scene come to rest. Returns False when a block moved or fell."""
        d = self.data
        before = {b: d.xpos[self.bid[b]].copy() for b in BLOCKS}
        for _ in range(SETTLE_STEPS):
            mujoco.mj_step(self.model, d)
        return all(np.linalg.norm(d.xpos[self.bid[b]] - before[b]) < 0.003 and self.upright(b) for b in BLOCKS)

    def _start_stage(self, stage: int):
        """First camera estimates and episode counters, from the current physical state."""
        cfg, rng, m = self.cfg, self.np_random, self.model
        self.stage = stage
        self.held, self.target = STAGES[stage]
        # Contacts between these two groups count for the protective stop (geom id -> bool).
        others = [self.gid[b] for b in BLOCKS if b != self.held]
        self._is_pressing = np.zeros(m.ngeom, bool)
        self._is_pressing[[*self.gripper_geoms, self.gid[self.held]]] = True
        self._is_obstacle = np.zeros(m.ngeom, bool)
        self._is_obstacle[[self.gid["table"], *others]] = True

        self._look_at_held(cfg.pos_noise, cfg.yaw_noise)
        self.est_size = self.sizes[self.held] + self._noise(cfg.size_noise, 2)
        self._look_at_target(cfg.pos_noise, cfg.yaw_noise)
        self.est_target_width = self.sizes[self.target][0] + self._noise(cfg.size_noise)
        self.wrist_held = self.wrist_target = False
        self.carried = False
        self._update_goals()

        self.start_pos = {b: self.data.xpos[self.bid[b]].copy() for b in BLOCKS if b != self.held}
        self.bottom0 = self.block_pose(self.held)[0][2] - self.sizes[self.held][1] / 2
        self.lifted = False
        self.phi_prev = None
        self.t = 0
        self.hold = 0
        self.prev_action = np.zeros(5)
        self.queued = np.zeros(5)
        self.latency = rng.random() < cfg.latency_prob
        self.ft_tare = self.data.sensordata[self.ft_adr:self.ft_adr + 3].copy()
        self._read_force()
        self._wrist_look()

    # ------------------------------------------------------------- perception

    def _noise(self, sigma: float, n: int | None = None):
        if not sigma:
            return np.zeros(n) if n else 0.0
        return self.np_random.normal(0, sigma, n)

    def _look_at_held(self, pos_noise: float, yaw_noise: float):
        pos, yaw = self.block_pose(self.held)
        self.est_held = pos + self._noise(pos_noise, 3)
        self.est_held_yaw = yaw + self._noise(yaw_noise)

    def _look_at_target(self, pos_noise: float, yaw_noise: float):
        pos, yaw = self.block_pose(self.target)
        self.est_top = pos + [0, 0, self.sizes[self.target][1] / 2] + self._noise(pos_noise, 3)
        self.est_target_yaw = yaw + self._noise(yaw_noise)

    def _update_goals(self):
        """TCP positions to grasp and to release at. The TCP holds the block grasp_z_off above its bottom, so it
        ends that far above the top of the target."""
        self.grasp_z_off = TIP_BELOW_TCP + finger_above_bottom(self.cfg, self.est_size[1])
        self.est_grasp = self.est_held + [0, 0, self.grasp_z_off - self.est_size[1] / 2]
        self.est_place = self.est_top + [0, 0, self.grasp_z_off]

    def _wrist_look(self):
        """A close-up from the wrist camera, once per block, when the TCP is above the block's first estimate.
        The held block only before it is lifted: in the hand it hides from the camera."""
        cfg = self.cfg
        if not cfg.wrist_camera:
            return
        tcp = self.data.site_xpos[self.tcp_sid]

        def above(est_top):
            h = tcp[2] - TIP_BELOW_TCP - est_top[2]
            return np.linalg.norm(tcp[:2] - est_top[:2]) < cfg.wrist_radius and -0.005 < h < cfg.wrist_max_height

        if not self.wrist_held and not self.lifted and above(self.est_held + [0, 0, self.est_size[1] / 2]):
            self._look_at_held(cfg.wrist_pos_noise, cfg.wrist_yaw_noise)
            self.wrist_held = True
        if not self.wrist_target and above(self.est_top):
            self._look_at_target(cfg.wrist_pos_noise, cfg.wrist_yaw_noise)
            self.wrist_target = True
        self._update_goals()

    def _read_force(self):
        f = self.data.sensordata[self.ft_adr:self.ft_adr + 3] - self.ft_tare
        if self.cfg.force_noise:
            f = f + self.np_random.normal(0, self.cfg.force_noise, 3)
        self.force = f

    # ------------------------------------------------------------------- step

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        applied = self.queued if self.latency else a
        self.queued = a

        self.target_pos = np.clip(self.target_pos + applied[:3] * cfg.max_dpos, cfg.target_lo, cfg.target_hi)
        self.target_yaw = (self.target_yaw + applied[3] * cfg.max_dyaw + np.pi) % (2 * np.pi) - np.pi
        stopped = self.servo(self.target_pos, down_rotation(self.target_yaw), applied[GRIP])
        self.t += 1
        self._read_force()

        if self._diverged():
            # The state means nothing any more; end the episode without a learning signal.
            info = self._info(False)
            info["unstable"] = True
            return self._obs(), 0.0, False, True, info

        reward, success, failure = self._reward(a)
        self._wrist_look()
        self.prev_action = a
        self.carried = carry_latch(self.carried, a[GRIP] < 0, self.data.site_xpos[self.tcp_sid], self.est_grasp)
        if stopped:
            reward -= FAILURE_PENALTY
            success = False  # a success on this very step keeps its bonus in the reward
        terminated = success or bool(failure) or stopped
        truncated = self.t >= cfg.episode_steps
        if truncated and not terminated:
            reward -= cfg.timeout_penalty
        info = self._info(success, failure)
        info["stopped"] = stopped
        return self._obs(), reward, terminated, truncated, info

    def servo(self, pos: np.ndarray, rot: np.ndarray, grip: float) -> bool:
        """One control period towards a TCP pose, like servoL. Returns True on a protective stop."""
        m, d = self.model, self.data
        q_new = self.ik.solve(self.q_cmd, pos, rot)
        d.ctrl[self.grip_act] = grip * GRIP_SPEED
        stopped = False
        for k in range(self.n_sub):
            d.ctrl[self.arm_act] = self.q_cmd + (k + 1) / self.n_sub * (q_new - self.q_cmd)
            mujoco.mj_step(m, d)
            if self._diverged():
                break
            if self._protective_stop():
                stopped = True
                break
        self.q_cmd = q_new
        return stopped

    def _block_velocity(self, b: str) -> np.ndarray:
        return self.data.qvel[self.dadr[b]:self.dadr[b] + 3]

    def _protective_stop(self) -> bool:
        """Like the UR protective stop: the gripper or the held block pressed hard against the table or another
        block, or another block knocked away. The held block counts only while a finger touches it, since the arm
        does not feel a released block falling onto the tower. Its speed does not count: the fingers closing on it
        push it fast for one simulation step, without harm."""
        d = self.data
        for b in BLOCKS:
            if b == self.held:
                continue
            v = self._block_velocity(b)
            if v @ v > KNOCK_SPEED**2:
                return True
        n = d.ncon
        if n == 0:
            return False
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        held = self.gid[self.held]
        pads = np.isin(g1, self.pad_geoms) & (g2 == held) | np.isin(g2, self.pad_geoms) & (g1 == held)
        self._is_pressing[held] = bool(pads.any())
        pressing = (self._is_pressing[g1] & self._is_obstacle[g2]) | (self._is_pressing[g2] & self._is_obstacle[g1])
        adr = d.contact.efc_address[:n][pressing]
        adr = adr[adr >= 0]
        # With elliptic cones the first constraint row of a contact is its normal force.
        return bool(adr.size and d.efc_force[adr].max() > self.cfg.stop_force)

    def _diverged(self) -> bool:
        """The solver diverged, by its own warnings or by the speed of a block: nothing the arm did."""
        return solver_failed(self.data) or any(
            self._block_velocity(b) @ self._block_velocity(b) > DIVERGED_SPEED**2 for b in BLOCKS)

    # ----------------------------------------------------------------- reward

    def _touching(self, x: str, y: str) -> bool:
        """Whether two geoms are in contact."""
        d, x, y = self.data, self.gid[x], self.gid[y]
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        return bool(np.any(((g1 == x) & (g2 == y)) | ((g1 == y) & (g2 == x))))

    def _gripper_hits(self) -> bool:
        """Whether the gripper touches the table or a block it should not hold."""
        d = self.data
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        return bool(np.any((np.isin(g1, self.gripper_geoms) & self._is_obstacle[g2])
                           | (np.isin(g2, self.gripper_geoms) & self._is_obstacle[g1])))

    def _reward(self, a: np.ndarray) -> tuple[float, bool, str]:
        """Reward of a step, whether it completes the placement, and the failure if there is one."""
        cfg = self.cfg
        left, right = self._touching(self.held, "pad_left"), self._touching(self.held, "pad_right")
        grasped = left and right

        tcp = self.data.site_xpos[self.tcp_sid]
        held_pos, held_yaw = self.block_pose(self.held)
        target_pos, target_yaw = self.block_pose(self.target)
        held_height = self.sizes[self.held][1]
        bottom = held_pos - [0, 0, held_height / 2]
        top = target_pos + [0, 0, self.sizes[self.target][1] / 2]
        self.place_err = float(np.linalg.norm(held_pos[:2] - target_pos[:2]))
        self.yaw_err = abs(wrap_quarter(held_yaw - target_yaw))
        on_target = (self._touching(self.held, self.target) and abs(bottom[2] - top[2]) < ON_TOP
                     and self.upright(self.held))
        placed = on_target and self.place_err < cfg.place_tol and self.yaw_err < cfg.place_yaw_tol
        released = placed and not (left or right)
        clear = tcp[2] - TIP_BELOW_TCP > held_pos[2] + held_height / 2 + cfg.clear_height
        if grasped and bottom[2] > self.bottom0 + LIFTED:
            self.lifted = True

        phi = self._potential(grasped, released, np.linalg.norm(tcp - (bottom + [0, 0, self.grasp_z_off])),
                              np.linalg.norm(bottom - top))
        if self.phi_prev is None:
            self.phi_prev = phi
        reward = cfg.shaping_gamma * phi - self.phi_prev
        self.phi_prev = phi
        reward -= HIT_PENALTY * self._gripper_hits()
        reward -= ACTION_PENALTY * float(a @ a)

        self.hold = self.hold + 1 if (released and clear) else 0
        success = self.hold >= cfg.hold_steps
        failure = self._failure(grasped)
        if success:
            reward += SUCCESS_BONUS
        if failure:
            reward -= FAILURE_PENALTY
        return float(reward), bool(success), failure

    def _potential(self, grasped: bool, released: bool, reach: float, carry: float) -> float:
        """Progress through the task: up to 1 for reaching the block, 0.5 for the grasp, up to 1 for carrying it to
        the target, then 3 to 3.5 for a released placement, more than anything reachable while holding.
        `reach` is the distance from the TCP to the grasp, `carry` from the held block to its place, m.

        The reward pays gamma * phi(s') - phi(s) (potential-based shaping, Ng et al. 1999). Paid at every step
        instead, holding the block over the tower earns more than letting go and ending the episode. The potential
        is not reset to zero at the end of an episode, so the shaping is not exactly neutral."""
        if released:
            return 3.0 + 0.5 * (1.0 - self.place_err / self.cfg.place_tol)
        return 1.0 - np.tanh(10.0 * reach) + 0.5 * grasped + 1.0 * (1.0 - np.tanh(10.0 * carry)) * grasped

    def _failure(self, grasped: bool) -> str:
        """toppled, knocked, dropped, or an empty string."""
        if any(not self.upright(b, COS_TOPPLED) for b in BLOCKS):
            return "toppled"
        if any(np.linalg.norm(self.data.xpos[self.bid[b]] - p) > KNOCKED for b, p in self.start_pos.items()):
            return "knocked"
        if self.lifted and not grasped and self._touching(self.held, "table"):
            return "dropped"
        return ""

    # ---------------------------------------------------------------- outputs

    def block_pose(self, b: str) -> tuple[np.ndarray, float]:
        """True center (3,) and yaw of a block."""
        x = self.data.xmat[self.bid[b]].reshape(3, 3)[:, 0]
        return self.data.xpos[self.bid[b]].copy(), float(np.arctan2(x[1], x[0]))

    def upright(self, b: str, cos_max: float = COS_UPRIGHT) -> bool:
        """Whether a block's axis is within an angle, given by its cosine, of the vertical."""
        return bool(self.data.xmat[self.bid[b]][8] > cos_max)

    def tcp_yaw(self) -> float:
        x = self.data.site_xmat[self.tcp_sid].reshape(3, 3)[:, 0]
        return float(np.arctan2(x[1], x[0]))

    def tower_height(self) -> float:
        """Height above the table of the highest block top."""
        return max(self.data.xpos[self.bid[b]][2] + self.sizes[b][1] / 2 for b in BLOCKS)

    def _obs(self) -> np.ndarray:
        """The 29 values listed in the class docstring."""
        d = self.data
        tcp = d.site_xpos[self.tcp_sid]
        yaw = self.tcp_yaw()
        opening = d.qpos[self.finger_qadr[0]] / MAX_OPEN
        obs = np.concatenate([
            tcp - OBS_CENTER,
            [np.cos(yaw), np.sin(yaw)],
            [opening],
            self.est_grasp - tcp,
            [wrap_quarter(self.est_held_yaw - yaw)],
            self.est_place - tcp,
            [wrap_quarter(self.est_target_yaw - yaw)],
            self.est_size * 10,
            [self.est_target_width * 10],
            [self.wrist_held, self.wrist_target],
            self.force / 10,
            self.prev_action,
            [self._progress_feature()],
            [self.stage],
        ])
        return obs.astype(np.float32)

    def _progress_feature(self) -> float:
        """obs[27], see TowerConfig.time_in_obs and carry_in_obs."""
        if self.cfg.carry_in_obs:
            return float(self.carried)
        return self.t / self.cfg.episode_steps if self.cfg.time_in_obs else 0.0

    def _info(self, success: bool, failure: str = "") -> dict:
        return {"is_success": success, "failure": failure, "dropped": failure == "dropped", "stopped": False,
                "stage": self.stage}

    def render(self) -> np.ndarray:
        """A (480, 640, 3) image of the blocks and the gripper."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._camera = mujoco.MjvCamera()
        cam = self._camera
        base = self.data.xpos[self.bid["green"]]
        cam.lookat[:] = (0.5 * (base[0] + 0.5), 0.5 * base[1], 0.07)
        cam.distance, cam.azimuth, cam.elevation = 0.75, 150, -20
        self._renderer.update_scene(self.data, cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
