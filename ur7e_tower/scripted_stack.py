"""Hand-written pick and place on the same estimates the policy sees: the baseline a learned policy has to beat,
the controller under the residual policy, and the source of the demonstrations.

It goes down to a block or to the tower only on the wrist-camera estimate, taken from above.
"""

import numpy as np

# The ROS 2 package replaces tower_env by a stub with these two names on a computer without MuJoCo.
from ur7e_tower.tower_env import TIP_BELOW_TCP, wrap_quarter

ABOVE_BLOCK, DOWN, CLOSE, LIFT, OVER_TOWER, TOUCH_DOWN, OPEN, BACK_UP = range(8)
N_PHASES = 8

GAIN = 0.5  # share of the error corrected per step: with 1, it oscillates when the arm answers one step late
POS_TOL = 2e-3  # m, target reached
YAW_TOL = 0.02  # rad
RETREAT = 0.08  # m, up after the release

# The touchdown, in m per step: 6 cm/s, then 1 cm/s over the last FINAL_HEIGHT m above the estimated top. Faster,
# the arm lags its command and lands hard. The force is read only in the slow part, since the wrist sensor also
# feels the gripper accelerate.
TOUCHDOWN_STEP = 0.003
FINAL_STEP = 0.0005
FINAL_HEIGHT = 0.012


class ScriptedStack:
    """script(env) -> action, one phase after the other:

    0 above the block, 1 down to the grasp, 2 close, 3 lift, 4 over the tower, 5 down until the wrist force says
    contact, 6 open, 7 back up.

    clearance: m, between the fingertips or the held block and anything they fly over. settle_steps: steps at the
    grasp before closing. contact_force: N, change of the wrist force at touchdown. search: m, how far below the
    estimated top the touchdown may go.
    """

    def __init__(self, clearance: float = 0.03, settle_steps: int = 4, close_steps: int = 8, open_steps: int = 6,
                 contact_force: float = 3.0, search: float = 0.004):
        self.clearance = clearance
        self.settle_steps = settle_steps
        self.close_steps = close_steps
        self.open_steps = open_steps
        self.contact_force = contact_force
        self.search = search
        self.reset()

    def reset(self):
        self.phase = ABOVE_BLOCK
        self.timer = 0
        self.hold_pos = None  # TCP target at the touchdown
        self.f_carry = None  # wrist force just before going down

    def __call__(self, env) -> np.ndarray:
        """The next action (5,), from the env's estimates, commanded TCP target and wrist force only."""
        e = env.unwrapped
        cfg = e.cfg
        # High enough for the fingertips to clear the tower and the block to pick.
        safe_z = max(e.est_top[2], e.est_held[2] + e.est_size[1] / 2) + TIP_BELOW_TCP + self.clearance
        carry_z = e.est_place[2] + self.clearance

        def move(target, grip, yaw_err=0.0):
            dp = np.clip(GAIN * (target - e.target_pos) / cfg.max_dpos, -1, 1)
            return np.array([*dp, np.clip(GAIN * yaw_err / cfg.max_dyaw, -1, 1), grip])

        def near(target, tol=POS_TOL):
            return np.linalg.norm(target - e.target_pos) < tol

        grasp_yaw_err = wrap_quarter(e.est_held_yaw - e.target_yaw)
        place_yaw_err = wrap_quarter(e.est_target_yaw - e.target_yaw)

        if self.phase == ABOVE_BLOCK:
            target = np.array([*e.est_grasp[:2], max(safe_z, e.est_grasp[2])])
            action = move(target, 1.0, grasp_yaw_err)
            if near(target) and abs(grasp_yaw_err) < YAW_TOL and (e.wrist_held or not cfg.wrist_camera):
                self.phase = DOWN
        elif self.phase == DOWN:
            action = move(e.est_grasp, 1.0, grasp_yaw_err)
            if near(e.est_grasp):
                self.timer += 1
                if self.timer >= self.settle_steps:
                    self.phase, self.timer = CLOSE, 0
        elif self.phase == CLOSE:
            action = move(e.est_grasp, -1.0)
            self.timer += 1
            if self.timer >= self.close_steps:
                self.phase, self.timer = LIFT, 0
        elif self.phase == LIFT:
            target = np.array([*e.target_pos[:2], carry_z])
            action = move(target, -1.0)
            if near(target, 5e-3):
                self.phase = OVER_TOWER
        elif self.phase == OVER_TOWER:
            target = np.array([*e.est_place[:2], max(carry_z, e.target_pos[2])])
            action = move(target, -1.0, place_yaw_err)
            if near(target) and abs(place_yaw_err) < YAW_TOL and (e.wrist_target or not cfg.wrist_camera):
                self.phase = TOUCH_DOWN
                self.f_carry = e.force.copy()
        elif self.phase == TOUCH_DOWN:
            target = e.est_place - [0, 0, self.search]
            action = move(target, -1.0, place_yaw_err)
            final = e.target_pos[2] - e.est_place[2] < FINAL_HEIGHT
            action[2] = max(action[2], -(FINAL_STEP if final else TOUCHDOWN_STEP) / cfg.max_dpos)
            touched = final and np.linalg.norm(e.force - self.f_carry) > self.contact_force
            if touched or near(target, 5e-4):
                self.phase, self.timer = OPEN, 0
                self.hold_pos = e.target_pos.copy()
                action = move(self.hold_pos, -1.0)
        elif self.phase == OPEN:
            action = move(self.hold_pos, 1.0)
            self.timer += 1
            if self.timer >= self.open_steps:
                self.phase = BACK_UP
        else:
            action = move(self.hold_pos + [0, 0, RETREAT], 1.0)
        return action
