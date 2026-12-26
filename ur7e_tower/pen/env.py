"""Grasp a pen resting horizontally on a support with a UR arm and a Hand-E gripper, then lift it.

The pen pose is a camera estimate drawn once per episode.
"""

import gymnasium as gym
import mujoco
import numpy as np

from ur7e_tower.config import EnvConfig
from ur7e_tower.ik import Q_SEED, DiffIK, down_rotation, quat_z
from ur7e_tower.scene import BASE_HEIGHT, GRIP_SPEED, MAX_OPEN, PAD, build_model, solver_failed, stiffen_arm

SUPPORT_BODIES = ("post", "bridge_a", "bridge_b", "bottle")
OBS_CENTER = np.array([0.5, 0.0, 0.1])
SETTLE_STEPS = 150  # simulation steps after a reset, for the pen to come to rest

SUCCESS_PER_STEP = 4.0  # upper bound of the shaped reward per step
FAILURE_PENALTY = 5.0  # protective stop or dropped pen
HIT_PENALTY = 0.2  # per step with the gripper touching the table or a support
ACTION_PENALTY = 0.01  # times the squared norm of the action

DROPPED = 0.03  # m below its start height, out of the grasp
KNOCK_SPEED = 2.0  # m/s of the pen: a protective stop
KNOCK_SPIN = 100.0  # rad/s

# (radius, half length) or half sizes that the geoms are compiled with; every reset sets the real ones.
PEN_MAX = (0.006, 0.08)
SUPPORT_RGBA = "0.12 0.12 0.12 1"
SUPPORT_MAX = {"post": "0.02 0.03 0.07", "bridge": "0.006 0.03 0.07", "bottle": "0.045 0.1"}

WORLD_XML = f"""
<worldbody>
  <light name="top" pos="0.5 0 1.6" dir="0 0 -1" directional="true" diffuse="0.6 0.6 0.6"/>
  <geom name="table" type="plane" size="1.5 1.5 0.05" material="table" conaffinity="3"/>
  <geom name="pedestal" type="cylinder" size="0.08 {BASE_HEIGHT / 2}" pos="0 0 {BASE_HEIGHT / 2}"
        rgba="0.3 0.3 0.32 1"/>
  <body name="post" pos="5 0 0">
    <geom name="post" type="box" conaffinity="3" size="{SUPPORT_MAX["post"]}" rgba="{SUPPORT_RGBA}"/>
  </body>
  <body name="bridge_a" pos="5 1 0">
    <geom name="bridge_a" type="box" conaffinity="3" size="{SUPPORT_MAX["bridge"]}" rgba="{SUPPORT_RGBA}"/>
  </body>
  <body name="bridge_b" pos="5 2 0">
    <geom name="bridge_b" type="box" conaffinity="3" size="{SUPPORT_MAX["bridge"]}" rgba="{SUPPORT_RGBA}"/>
  </body>
  <body name="bottle" pos="5 3 0">
    <geom name="bottle" type="capsule" conaffinity="3" size="{SUPPORT_MAX["bottle"]}" rgba="0.55 0.75 0.95 0.7"/>
  </body>
  <body name="pen" pos="0.5 0 0.2">
    <freejoint name="pen_free"/>
    <geom name="pen" type="capsule" size="{PEN_MAX[0]} {PEN_MAX[1]}" mass="0.012" rgba="0.1 0.25 0.75 1"
          friction="0.8 0.005 0.0001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.0005"/>
    <geom name="pen_tip" type="cylinder" size="0.0015 0.004" pos="0 0 {PEN_MAX[1] + 0.004}" mass="0"
          contype="0" conaffinity="0" rgba="0.9 0.9 0.9 1"/>
    <site name="pen_tip" pos="0 0 {PEN_MAX[1] + 0.008}" size="0.002"/>
  </body>
</worldbody>
"""


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Product of two quaternions (w, x, y, z)."""
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def wrap_pi(angle: float) -> float:
    """The angle in [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


class PenGraspEnv(gym.Env):
    """Grasp the pen and lift it with its tip away from the wrist camera, at 20 Hz.

    Action, 5 values in [-1, 1], as in TowerEnv: displacement of the TCP target along x, y, z (x max_dpos), its
    rotation about the vertical (x max_dyaw), finger speed (-1 close, +1 open).

    Observation, 21 values. Positions are in the world frame (z = 0 on the table), m; angles in rad.

        0-2    TCP position minus OBS_CENTER
        3-4    cos, sin of the TCP yaw
        5      finger opening, 0 closed to 1 open
        6-8    grasp position (estimate) minus TCP position
        9-10   cos, sin of the pen yaw (estimate)
        11-12  cos, sin of the TCP yaw relative to the wanted grasp yaw
        13-14  pen radius, cm, and length, dm (estimates)
        15-19  previous action
        20     elapsed fraction of the episode

    Reward: paid per step for the distance, the yaw, the grasp and the lift, see _reward. The episode ends on a
    success, a dropped pen or a protective stop, and is truncated after episode_steps or when the solver diverges.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: EnvConfig | None = None, render_mode: str | None = None):
        self.cfg = cfg or EnvConfig()
        self.render_mode = render_mode
        self.model = build_model(WORLD_XML)
        self.model.opt.timestep = self.cfg.sim_dt
        self.data = mujoco.MjData(self.model)
        self.n_sub = int(round(self.cfg.control_dt / self.cfg.sim_dt))
        self.ik = DiffIK(self.model)

        m = self.model
        self.finger_qadr = [m.jnt_qposadr[m.joint(n).id] for n in ("finger_left", "finger_right")]
        self.pen_qadr = m.jnt_qposadr[m.joint("pen_free").id]
        # A round pen on two flat supports rolls on its own in simulation; a little damping stops it.
        pen_dof = m.jnt_dofadr[m.joint("pen_free").id]
        m.dof_damping[pen_dof + 3:pen_dof + 6] = 2e-4
        self.pen_dof = pen_dof
        self.arm_act = stiffen_arm(m)
        self.grip_act = m.actuator("gripper").id
        self.tcp_sid = m.site("tcp").id
        self.tip_sid = m.site("pen_tip").id
        self.gid = {n: m.geom(n).id for n in
                    ("pen", "pen_tip", "pad_left", "pad_right", "hande_body", "camera_mount", "table", *SUPPORT_BODIES)}
        self.bid = {n: m.body(n).id for n in ("pen", *SUPPORT_BODIES)}
        self.gripper_geoms = np.array([self.gid[n] for n in ("hande_body", "camera_mount", "pad_left", "pad_right")])
        self.obstacle_geoms = np.array([self.gid[n] for n in ("table", *SUPPORT_BODIES)])
        self._is_pressing = np.zeros(m.ngeom, bool)
        self._is_pressing[np.append(self.gripper_geoms, self.gid["pen"])] = True
        self._is_obstacle = np.zeros(m.ngeom, bool)
        self._is_obstacle[self.obstacle_geoms] = True

        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (21,), np.float32)
        self._renderer = None
        self._camera = None
        self.view_center = None  # set: render() looks at the paper, centered there (x, y)
        self.ink = []  # (x, y) points drawn on the table, for render()

    def clear_supports(self):
        """Move the supports out of the way, to free the paper once the pen is lifted."""
        self._store_supports()
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ reset

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        for _ in range(20):
            if self._randomize(self.np_random) and self._settle():
                break
        else:
            raise RuntimeError("could not place a stable pen in 20 tries")
        self.t = 0
        self.hold = 0
        self.prev_action = np.zeros(5)
        self.queued = np.zeros(5)
        self.latency = self.np_random.random() < self.cfg.latency_prob
        return self._obs(), self._info(False, False)

    def _store_supports(self):
        for k, name in enumerate(SUPPORT_BODIES):
            self._place(name, (5.0, float(k), 0.0), (1, 0, 0, 0))

    def _set_box(self, name: str, half: tuple):
        g = self.gid[name]
        self.model.geom_size[g] = half
        self.model.geom_aabb[g] = (0, 0, 0, *half)
        self.model.geom_rbound[g] = np.linalg.norm(half)

    def _set_capsule(self, name: str, radius: float, half_len: float):
        g = self.gid[name]
        self.model.geom_size[g, :2] = (radius, half_len)
        self.model.geom_aabb[g] = (0, 0, 0, radius, radius, half_len + radius)
        self.model.geom_rbound[g] = half_len + radius

    def _place(self, name: str, pos, quat):
        self.model.body_pos[self.bid[name]] = pos
        self.model.body_quat[self.bid[name]] = quat

    def _randomize(self, rng: np.random.Generator) -> bool:
        """A new scene. Returns False when it has to be drawn again."""
        cfg, m, d = self.cfg, self.model, self.data
        kinds = list(cfg.support_probs)
        probs = np.array([cfg.support_probs[k] for k in kinds], dtype=float)
        kind = kinds[rng.choice(len(kinds), p=probs / probs.sum())]

        radius, length, mass = (rng.uniform(*r) for r in (cfg.pen_radius, cfg.pen_length, cfg.pen_mass))
        self._set_pen(radius, length, mass)
        xy = rng.uniform(cfg.pen_xy_lo, cfg.pen_xy_hi)
        theta = rng.uniform(-np.pi, np.pi)
        top, offset = self._set_support(rng, kind, xy, theta, radius, length)

        m.geom_friction[self.gid["pen"], 0] = rng.uniform(*cfg.pen_friction)
        for pad in ("pad_left", "pad_right"):
            m.geom_friction[self.gid[pad], 0] = rng.uniform(*cfg.pad_friction)
        force = rng.uniform(*cfg.grip_force)
        m.actuator_forcerange[self.grip_act] = (-force, force)

        mujoco.mj_resetData(m, d)
        center = np.array([*xy, top + radius])
        d.qpos[self.pen_qadr:self.pen_qadr + 3] = center
        d.qpos[self.pen_qadr + 3:self.pen_qadr + 7] = quat_mul(
            quat_z(theta), np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]))
        if not self._place_arm(rng, center):
            return False
        self.kind = kind
        self.grasp_offset = offset
        self._estimate_pen(rng, center, theta, np.array([radius, length]))
        return True

    def _set_pen(self, radius: float, length: float, mass: float):
        m, b, half = self.model, self.bid["pen"], length / 2
        # Capsule, not cylinder: MuJoCo's cylinder-box contacts misbehave when a pad pinches the rim.
        self._set_capsule("pen", radius, half - radius)
        m.geom_pos[self.gid["pen_tip"]] = (0, 0, half - 0.002)
        m.site_pos[self.tip_sid] = (0, 0, half)
        m.body_mass[b] = mass
        # Floors keep a few-gram pen numerically stable when squeezed; they slow its rolling slightly.
        i_axial = max(mass * radius**2 / 2, 1e-6)
        i_trans = max(mass * (3 * radius**2 + length**2) / 12, 1e-5)
        m.body_inertia[b] = (i_trans, i_trans, i_axial)
        m.body_ipos[b] = 0
        m.body_iquat[b] = (1, 0, 0, 0)

    def _set_support(self, rng: np.random.Generator, kind: str, xy: np.ndarray, theta: float, radius: float,
                     length: float) -> tuple[float, float]:
        """Puts the support under the pen. Returns the height of its top and how far from the middle of the pen,
        towards its end, the fingers have to grasp to clear it."""
        cfg, q_yaw = self.cfg, quat_z(theta)
        self._store_supports()
        if kind == "post":
            top, width, depth = (rng.uniform(*r) for r in (cfg.support_height, cfg.post_width, cfg.post_depth))
            self._set_box("post", (width / 2, depth / 2, top / 2))
            self._place("post", (*xy, top / 2), q_yaw)
            return top, width / 2 + PAD[1] + cfg.finger_clearance
        if kind == "bridge":
            top, depth = rng.uniform(*cfg.support_height), rng.uniform(*cfg.post_depth)
            span = min(rng.uniform(*cfg.bridge_half_span), length / 2 - 0.012)
            axis = np.array([np.cos(theta), np.sin(theta)])
            for sign, name in ((1, "bridge_a"), (-1, "bridge_b")):
                self._set_box(name, (0.006, depth / 2, top / 2))
                self._place(name, (*(xy + sign * span * axis), top / 2), q_yaw)
            return top, 0.0
        r_bottle = rng.uniform(*cfg.bottle_radius)
        self._set_capsule("bottle", r_bottle, 0.10)
        q_across = quat_mul(q_yaw, np.array([np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0, 0]))
        self._place("bottle", (*xy, r_bottle), q_across)
        # Fingertips reach 12 mm below the pen axis; slide out along the pen until the bottle has
        # dropped away by that much (plus 3 mm) under the inner edge of the finger.
        drop = 0.015 - radius
        return 2 * r_bottle, np.sqrt(max(2 * r_bottle * drop - drop**2, 0.0)) + PAD[1] + 0.002

    def _place_arm(self, rng: np.random.Generator, center: np.ndarray) -> bool:
        """The open gripper above the pen. Returns False when the IK misses the start pose."""
        cfg, m, d = self.cfg, self.model, self.data
        start = np.array([*(center[:2] + rng.uniform(-cfg.start_xy_spread, cfg.start_xy_spread, 2)),
                          center[2] + rng.uniform(*cfg.start_above)])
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

    def _estimate_pen(self, rng: np.random.Generator, center: np.ndarray, theta: float, size: np.ndarray):
        """The camera estimate: pen center, yaw, (radius, length), and the grasp point that follows from them."""
        cfg = self.cfg
        err_pos = rng.normal(0, cfg.pos_noise, 3) if cfg.pos_noise else np.zeros(3)
        self.est_theta = theta + (rng.normal(0, cfg.yaw_noise) if cfg.yaw_noise else 0.0)
        est_axis = np.array([np.cos(self.est_theta), np.sin(self.est_theta), 0.0])
        self.est_center = center + err_pos
        self.est_grasp = self.est_center - self.grasp_offset * est_axis
        self.est_size = size + (rng.normal(0, cfg.size_noise, 2) if cfg.size_noise else np.zeros(2))

    def _settle(self) -> bool:
        """Lets the pen come to rest. Returns False when it fell or tilted."""
        m, d = self.model, self.data
        z_start = d.qpos[self.pen_qadr + 2]
        for _ in range(SETTLE_STEPS):
            mujoco.mj_step(m, d)
        pen_axis = d.xmat[self.bid["pen"]].reshape(3, 3)[:, 2]
        ok = abs(d.qpos[self.pen_qadr + 2] - z_start) < 0.003 and abs(pen_axis[2]) < 0.05
        self.pen_z0 = d.qpos[self.pen_qadr + 2]
        return bool(ok)

    # ------------------------------------------------------------------- step

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        applied = self.queued if self.latency else a
        self.queued = a

        self.target_pos = np.clip(self.target_pos + applied[:3] * cfg.max_dpos, cfg.target_lo, cfg.target_hi)
        self.target_yaw = (self.target_yaw + applied[3] * cfg.max_dyaw + np.pi) % (2 * np.pi) - np.pi
        stopped = self.servo(self.target_pos, down_rotation(self.target_yaw), applied[4])
        self.t += 1

        if solver_failed(self.data):
            # MuJoCo has already reset the state; end the episode without a learning signal.
            info = self._info(False, False)
            info["unstable"] = True
            return self._obs(), 0.0, False, True, info

        reward, success, dropped = self._reward(a)
        self.prev_action = a
        if stopped:
            reward -= FAILURE_PENALTY
            success = False
        terminated = success or dropped or stopped
        truncated = self.t >= cfg.episode_steps
        info = self._info(success, dropped)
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
            if solver_failed(d):
                break
            if self._protective_stop():
                stopped = True
                break
        self.q_cmd = q_new
        return stopped

    def _protective_stop(self) -> bool:
        """Like the UR protective stop: the gripper or the pen pressed hard against the table or a
        support, or the pen knocked away. Without it the arm crushes the pen and the solver blows up."""
        d = self.data
        v = d.qvel[self.pen_dof:self.pen_dof + 3]
        w = d.qvel[self.pen_dof + 3:self.pen_dof + 6]
        if v @ v > KNOCK_SPEED**2 or w @ w > KNOCK_SPIN**2:
            return True
        n = d.ncon
        if n == 0:
            return False
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        pressing = (self._is_pressing[g1] & self._is_obstacle[g2]) | (self._is_pressing[g2] & self._is_obstacle[g1])
        adr = d.contact.efc_address[:n][pressing]
        adr = adr[adr >= 0]
        # With elliptic cones the first constraint row of a contact is its normal force.
        return bool(adr.size and d.efc_force[adr].max() > self.cfg.stop_force)

    def contacts(self) -> tuple[bool, bool, bool]:
        """Whether the left pad touches the pen, the right pad does, and the gripper hits an obstacle."""
        d = self.data
        g1 = d.contact.geom1[:d.ncon]
        g2 = d.contact.geom2[:d.ncon]
        pen = self.gid["pen"]

        def touching(a, b):
            return bool(np.any(((g1 == a) & (g2 == b)) | ((g1 == b) & (g2 == a))))

        left = touching(pen, self.gid["pad_left"])
        right = touching(pen, self.gid["pad_right"])
        hit = bool(np.any((np.isin(g1, self.gripper_geoms) & np.isin(g2, self.obstacle_geoms))
                          | (np.isin(g2, self.gripper_geoms) & np.isin(g1, self.obstacle_geoms))))
        return left, right, hit

    def pen_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """True center of the pen and its axis, towards the tip."""
        d = self.data
        return d.qpos[self.pen_qadr:self.pen_qadr + 3].copy(), d.xmat[self.bid["pen"]].reshape(3, 3)[:, 2].copy()

    def _reward(self, a: np.ndarray) -> tuple[float, bool, bool]:
        """Reward of a step, success, dropped. Per step: up to 1 for reaching the grasp point, 0.5 for the right yaw
        near it, 0.5 for the grasp and 2 for the lift, minus the costs of hits and large actions."""
        cfg, d = self.cfg, self.data
        tcp = d.site_xpos[self.tcp_sid]
        tool_y = d.site_xmat[self.tcp_sid].reshape(3, 3)[:, 1]
        pen_pos, pen_axis = self.pen_pose()
        grasp = pen_pos - self.grasp_offset * pen_axis
        dist = np.linalg.norm(tcp - grasp)
        left, right, hit = self.contacts()
        grasped = left and right
        lift = pen_pos[2] - self.pen_z0

        reward = 1.0 - np.tanh(10.0 * dist)
        # The tip on the side opposite the wrist camera (TCP -y), or the camera mount hits the paper when the pen
        # is turned tip-down to write.
        reward += 0.25 * (1.0 - tool_y @ pen_axis) * (dist < 0.06)
        reward += 0.5 * grasped
        reward += 2.0 * np.clip(lift / cfg.lift_height, 0.0, 1.0) * grasped
        reward -= HIT_PENALTY * hit
        reward -= ACTION_PENALTY * float(a @ a)

        tip_away = tool_y @ pen_axis < -0.5
        self.hold = self.hold + 1 if (grasped and tip_away and lift > cfg.lift_height) else 0
        success = self.hold >= cfg.hold_steps
        dropped = (not grasped) and lift < -DROPPED
        if success:
            # Pay the best per-step reward for every step left: ending the episode on a success must
            # never earn less than hovering next to the pen until the time limit.
            reward += SUCCESS_PER_STEP * (cfg.episode_steps - self.t + 1)
        if dropped:
            reward -= FAILURE_PENALTY
        return float(reward), bool(success), bool(dropped)

    # ---------------------------------------------------------------- outputs

    def tcp_yaw(self) -> float:
        x = self.data.site_xmat[self.tcp_sid].reshape(3, 3)[:, 0]
        return float(np.arctan2(x[1], x[0]))

    def _obs(self) -> np.ndarray:
        """The 21 values listed in the class docstring."""
        d = self.data
        tcp = d.site_xpos[self.tcp_sid]
        yaw = self.tcp_yaw()
        rel = yaw - (self.est_theta - np.pi / 2)
        opening = d.qpos[self.finger_qadr[0]] / MAX_OPEN
        obs = np.concatenate([
            tcp - OBS_CENTER,
            [np.cos(yaw), np.sin(yaw)],
            [opening],
            self.est_grasp - tcp,
            [np.cos(self.est_theta), np.sin(self.est_theta)],
            [np.cos(rel), np.sin(rel)],
            [self.est_size[0] * 100, self.est_size[1] * 10],
            self.prev_action,
            [self.t / self.cfg.episode_steps],
        ])
        return obs.astype(np.float32)

    def _info(self, success: bool, dropped: bool) -> dict:
        return {"is_success": success, "dropped": dropped, "support": self.kind}

    def render(self) -> np.ndarray:
        """A (480, 640, 3) image of the pen, or of the paper with the ink once view_center is set."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640, max_geom=20000)
            self._camera = mujoco.MjvCamera()
            self._camera.lookat[:] = (0.48, 0.0, 0.08)
        cam = self._camera
        if self.view_center is None:
            cam.lookat[:2], cam.lookat[2] = self.est_center[:2], 0.08
            cam.distance, cam.azimuth, cam.elevation = 0.8, 150, -22
        else:
            # From the side of the paper: the wrist is over the far edge, the base behind.
            cam.lookat[:2], cam.lookat[2] = self.view_center, 0.0
            cam.distance, cam.azimuth, cam.elevation = 0.5, 90, -62
        self._renderer.update_scene(self.data, cam)
        scene = self._renderer.scene
        for p in self.ink:
            if scene.ngeom >= scene.maxgeom:
                break
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
                                np.array([0.0013, 0.0002, 0.0]), np.array([p[0], p[1], 0.0002]),
                                np.eye(3).ravel(), np.array([0.05, 0.12, 0.45, 1.0], np.float32))
            scene.ngeom += 1
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
