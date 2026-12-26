"""The residual PPO tower policy on the real UR7e.

Per stage, before the loop (planned moves; step mode asks before each):
  start pose   coarse estimate of all blocks from /tower/blocks; the table height comes from the first one
  close-ups    wrist camera 0.30 m above the held block, then above the target
  sim start    TCP over the held block, 12 cm above the highest block, where a simulated stage starts

Then one step per control_dt * time_scale:
  policy_stage.StageLoop   script action + residual -> fingertip command, capped and clipped
  /compute_ik              seeded with the last command
  joint_trajectory         one point on the trajectory controller, reached at the end of the period
  _check                   stop on a dead topic, a stopped robot program, a tracking error or guard_force

Why the trajectory controller: MoveIt and tower_node already use it (no switch), it follows the pendant speed
slider, and if this node dies the arm stops at the last point; forward_velocity_controller would keep the last
velocity.

The wrist camera sits 13 cm off the gripper axis and sees nothing closer than about 0.28 m, so it cannot look at
a block from where the simulated wrist camera does (TCP within 1 cm of the block, less than 25 cm above). The
close-ups are taken before the loop and shown to the policy when the TCP gets there.

Parameters: config/tower.yaml. Safety: README.md.

  ros2 run tower_ros tower_policy --ros-args --params-file <config>/tower.yaml -p dry_run:=true
"""

import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, WrenchStamped
from moveit_msgs.srv import GetMotionPlan, GetPositionIK
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import MarkerArray

from tower_ros.geometry import (
    BLOCKS,
    STAGES,
    SampleWindow,
    ToolPose,
    quat_to_matrix,
    tool_for_camera_above,
    tool_from_wrist,
)
from tower_ros.messages import (
    UR_JOINTS,
    blocks_from_markers,
    fill_wrist_pose,
    ik_request,
    joint_state,
    joint_trajectory,
    joint_vector,
    plan_request,
    trajectory_controller_request,
    trajectory_time,
)
from tower_ros.policy import (
    GripperModel,
    PolicyFrame,
    SimConfig,
    StageState,
    load_policy,
    resolve_repo,
    scripted_stack_class,
    sensor_force,
    sim_start,
)
from tower_ros.policy_stage import StageLoop, centering_offset, outside_training_area, stage_blocks


class PolicyAbort(RuntimeError):
    """Stop where the arm is and leave it to the operator."""


def wait(future, timeout: float):
    """Result of a future the executor thread completes, or None after `timeout` s."""
    end = time.monotonic() + timeout
    while not future.done():
        if time.monotonic() > end:
            return None
        time.sleep(0.001)
    return future.result()


class TowerPolicy(Node):
    """The stages run in the main thread; an executor thread serves the callbacks."""

    def __init__(self):
        super().__init__("tower_policy")
        self._setup_parameters()
        self._setup_interfaces()

        self.lock = threading.Lock()  # forces and block_msgs, written by the callbacks
        self.joints = None
        self.joints_t = 0.0  # monotonic time of the last joint state
        self.start_joints = None  # the first joint state: the pose each stage starts and estimates from
        self.program_running = None
        self.forces = deque(maxlen=500)  # (monotonic time, force xyz in the wrench frame, N)
        self.wrench_frame = None
        self.block_msgs = deque(maxlen=200)  # (stamp ns, {color: BlockEstimate})
        self.active_goal = None
        self.streaming = False
        self.dry_q = None  # dry run: joints and fingertips after the last command
        self.dry_tool = None

        self.cfg = SimConfig.from_run(self.policy_path.parent)
        self.policy = load_policy(self.policy_path)
        self.ScriptedStack = scripted_stack_class(self.repo)
        self.gripper = GripperModel(self.gripper_threshold)  # /toggle_gripper only toggles: assumed open here
        self.frame = None  # PolicyFrame, set from the first coarse estimate

    def _setup_parameters(self):
        """Units and meaning: config/tower.yaml."""
        dp = self.declare_parameter
        # policy
        self.repo = resolve_repo(dp("repo", "").value)
        policy = Path(dp("policy", "runs/tower_v6/policy.npz").value).expanduser()
        self.policy_path = policy if policy.is_absolute() else self.repo / policy
        # operator
        self.dry_run = bool(dp("dry_run", False).value)
        self.step = bool(dp("step", True).value)
        self.stages = int(dp("stages", 2).value)
        # loop timing and command caps
        self.time_scale = float(dp("time_scale", 3.0).value)
        self.max_speed = float(dp("max_speed", 0.20).value)
        self.max_yaw_rate = float(dp("max_yaw_rate", 1.0).value)
        self.lookahead = float(dp("lookahead", 1.0).value)
        self.step_limit = int(dp("step_limit", 160).value)
        self.workspace_lo = np.array(dp("workspace_lo", [-0.9, -0.9, -1.0]).value, float)
        self.workspace_hi = np.array(dp("workspace_hi", [0.9, 0.9, 0.6]).value, float)
        # stops
        self.guard_force = float(dp("guard_force", 15.0).value)
        self.tracking_tol = float(dp("tracking_tol", 0.04).value)
        self.max_joint_step = float(dp("max_joint_step", 0.2).value)
        # wait for the arm: the simulated servo reaches its target every period, and a slowed controller then
        # only stretches time instead of letting the command run ahead of the arm
        self.arrive_tol = float(dp("arrive_tol", 0.003).value)
        self.arrive_timeout = float(dp("arrive_timeout", 3.0).value)
        # force
        self.wrench_topic = dp("wrench_topic", "/force_torque_sensor_broadcaster/wrench").value
        self.force_sign = float(dp("force_sign", -1.0).value)
        self.force_samples = int(dp("force_samples", 10).value)
        # gripper
        self.gripper_service = dp("gripper_service", "/toggle_gripper").value
        self.gripper_threshold = float(dp("gripper_threshold", 0.5).value)
        self.gripper_wait = float(dp("gripper_wait", 1.0).value)
        self.gripper_length = float(dp("gripper_length", 0.16).value)
        self.finger_axis_yaw = float(dp("finger_axis_yaw", 0.0).value)
        self.grasp_raise = float(dp("grasp_raise", 0.01).value)
        # block estimates
        self.sizes = {c: tuple(dp(f"{c}_size", list(s)).value) for c, s in
                      (("green", (0.05, 0.05)), ("black", (0.04, 0.08)), ("red", (0.035, 0.03)))}  # (w, h)
        self.closeup = bool(dp("closeup", True).value)
        self.closeup_height = float(dp("closeup_height", 0.30).value)
        self.camera_offset = tuple(dp("camera_offset", [-0.025, 0.13, 0.0]).value)
        self.settle = float(dp("settle", 1.0).value)
        self.estimate_frames = int(dp("estimate_frames", 5).value)
        self.estimate_timeout = float(dp("estimate_timeout", 6.0).value)
        # base_link to the simulation's frame
        self.world_yaw = float(dp("world_yaw", 0.0).value)
        self.auto_offset = bool(dp("auto_offset", True).value)
        self.world_offset = tuple(dp("world_offset", [0.0, 0.0]).value)
        self.table_z = float(dp("table_z", float("nan")).value)
        self.table_z_expected = float(dp("table_z_expected", -0.206).value)
        self.table_z_tolerance = float(dp("table_z_tolerance", 0.03).value)
        # MoveIt
        self.velocity_scaling = float(dp("velocity_scaling", 0.1).value)
        self.acceleration_scaling = float(dp("acceleration_scaling", 0.1).value)
        self.avoid_collisions = bool(dp("avoid_collisions", True).value)
        self.base_frame = dp("base_frame", "base_link").value
        self.wrist_frame = dp("wrist_frame", "wrist_3_link").value
        self.group = dp("group", "ur_manipulator").value

    def _setup_interfaces(self):
        cb = ReentrantCallbackGroup()
        self.create_subscription(JointState, "/joint_states", self.joint_cb, 10, callback_group=cb)
        self.create_subscription(WrenchStamped, self.wrench_topic, self.wrench_cb, 50, callback_group=cb)
        self.create_subscription(MarkerArray, "/tower/blocks", self.blocks_cb, 10, callback_group=cb)
        self.create_subscription(Bool, "/io_and_status_controller/robot_program_running", self.program_cb, 10,
                                 callback_group=cb)
        self.traj_pub = self.create_publisher(JointTrajectory, "/scaled_joint_trajectory_controller/joint_trajectory",
                                              1)
        self.target_pub = self.create_publisher(PoseStamped, "/tower/target", 1)
        self.ik_cli = self.create_client(GetPositionIK, "/compute_ik", callback_group=cb)
        self.plan_cli = self.create_client(GetMotionPlan, "/plan_kinematic_path", callback_group=cb)
        self.gripper_cli = self.create_client(Trigger, self.gripper_service, callback_group=cb)
        self.switch_cli = self.create_client(SwitchController, "/controller_manager/switch_controller",
                                             callback_group=cb)
        self.exec_ac = ActionClient(self, FollowJointTrajectory,
                                    "/scaled_joint_trajectory_controller/follow_joint_trajectory", callback_group=cb)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    # ------------------------------------------------------------ callbacks

    def joint_cb(self, msg: JointState):
        if not set(UR_JOINTS) <= set(msg.name):
            return
        self.joints, self.joints_t = msg, time.monotonic()
        if self.start_joints is None:
            self.start_joints = msg

    def wrench_cb(self, msg: WrenchStamped):
        f = msg.wrench.force
        with self.lock:
            self.wrench_frame = msg.header.frame_id
            self.forces.append((time.monotonic(), np.array([f.x, f.y, f.z])))

    def blocks_cb(self, msg: MarkerArray):
        stamp, ests = blocks_from_markers(msg)
        if stamp is not None:
            with self.lock:
                self.block_msgs.append((stamp, ests))

    def program_cb(self, msg: Bool):
        was, self.program_running = self.program_running, msg.data
        if was and not msg.data:
            self.get_logger().error("robot program stopped (e-stop, protective stop or pendant)")

    # ------------------------------------------------------------ setup

    def wait_ready(self):
        """Joint states, MoveIt, the wrench and the robot program are there, or PolicyAbort."""
        end = time.monotonic() + 10.0
        while self.start_joints is None:
            if time.monotonic() > end:
                raise PolicyAbort("no /joint_states")
            time.sleep(0.05)
        for cli, name in ((self.ik_cli, "/compute_ik"), (self.plan_cli, "/plan_kinematic_path")):
            if not cli.wait_for_service(timeout_sec=10.0):
                raise PolicyAbort(f"no {name}: is MoveIt up?")
        if self.dry_run:
            return
        time.sleep(0.5)
        if self._recent_forces() is None:
            raise PolicyAbort("no wrench on the wrench topic")
        if self.program_running is False:
            raise PolicyAbort("the robot program is not running: press play on the pendant")
        if self.switch_cli.wait_for_service(timeout_sec=5.0):
            res = wait(self.switch_cli.call_async(trajectory_controller_request()), 5.0)
            if res is None or not res.ok:
                self.get_logger().warn("Could not switch to scaled_joint_trajectory_controller")

    # ------------------------------------------------------------ the run

    def run(self):
        log = self.get_logger()
        start = joint_vector(self.start_joints)
        stages = STAGES[:max(1, min(self.stages, len(STAGES)))]
        for k, (held, target) in enumerate(stages):
            if k > 0:
                self.go_joints(start, "back to the start pose for the coarse estimate")
            est = self.estimate(BLOCKS, "coarse")
            for c in (held, target):
                if c not in est:
                    raise PolicyAbort(f"the {c} block is not in view: check /tower/block_points")
            if self.frame is None:
                self.frame = self._make_frame(est)
            close = self._closeups(held, target, est) if self.closeup else {}
            if not self.run_stage(k, held, target, est, close):
                raise PolicyAbort(f"stage {k} ({held} on {target}) did not finish in {self.step_limit} steps")
            log.info(f"stage {k}: {held} released on {target}")
        self.go_joints(start, "back to the start pose")
        for c, e in self.estimate(BLOCKS, "final").items():
            log.info(f"  {c}: ({e.x:.3f}, {e.y:.3f}) top {e.top:.3f}")

    def _closeups(self, held: str, target: str, est: dict) -> dict:
        """Second estimates with the camera above each block; in a dry run the coarse ones stand in."""
        if self.dry_run:
            return dict(est)
        close = {}
        for c in (held, target):
            look = tool_for_camera_above((est[c].x, est[c].y), est[c].top + self.closeup_height,
                                         self._tool().yaw, self.gripper_length, self.camera_offset)
            self.go_tool(look, f"camera above the {c} block")
            got = self.estimate((c,), "close-up")
            if c not in got:
                raise PolicyAbort(f"no close-up of the {c} block")
            close[c] = got[c]
            jump = math.hypot(close[c].x - est[c].x, close[c].y - est[c].y)
            self.get_logger().info(f"close-up moved the {c} block {jump * 1000:.1f} mm")
            if jump > 0.05:
                raise PolicyAbort(f"the {c} close-up is {jump * 1000:.0f} mm from the coarse estimate")
        return close

    def _make_frame(self, est: dict) -> PolicyFrame:
        """base_link to the simulation's frame: table at z = 0, blocks where they were in training."""
        log, cfg = self.get_logger(), self.cfg
        table_z = self.table_z
        if math.isnan(table_z):
            table_z = float(np.median([e.bottom for e in est.values()]))
            if abs(table_z - self.table_z_expected) > self.table_z_tolerance:
                raise PolicyAbort(f"table measured at z {table_z:.3f}, expected {self.table_z_expected:.3f}: "
                                  "set table_z if it really moved")
        offset = centering_offset(est, table_z, self.world_yaw, cfg) if self.auto_offset else self.world_offset
        frame = PolicyFrame(table_z, self.world_yaw, offset, self.finger_axis_yaw)
        log.info(f"table at z {table_z:.3f} in {self.base_frame}, "
                 f"policy frame offset ({offset[0]:.3f}, {offset[1]:.3f})")
        for c, (x, y) in outside_training_area(est, frame, cfg).items():
            log.warn(f"the {c} block is at ({x:.2f}, {y:.2f}) in the policy frame, "
                     f"trained on x {cfg.xy_lo[0]}..{cfg.xy_hi[0]}, "
                     f"y {cfg.xy_lo[1]}..{cfg.xy_hi[1]}: move it or set world_offset")
        return frame

    def run_stage(self, stage: int, held: str, target: str, est: dict, close: dict) -> bool:
        """Go to the start pose and run the control loop. Returns False after step_limit steps; whatever ends the
        loop, the arm is told to hold where it is."""
        log, cfg, fr = self.get_logger(), self.cfg, self.frame
        heights = {c: s[1] for c, s in self.sizes.items()}
        blocks = stage_blocks(held, target, est, close, heights, self.grasp_raise, fr)
        if blocks.target_close is not None:
            camera_top = fr.to_world([0, 0, close[target].top])[2]
            ruler_top = blocks.target_close[0][2] - self.grasp_raise
            if abs(camera_top - ruler_top) > 0.015:
                log.warn(f"the camera puts the {target} top at {camera_top:.3f}, the ruler heights at "
                         f"{ruler_top:.3f} above the table: is the tower where it should be?")

        tallest = max(fr.to_world([0, 0, e.top])[2] for e in est.values())
        start_tcp = sim_start(blocks.held[0], heights[held], tallest, cfg)
        _, yaw_now = fr.tcp_from_tool(self._tool())
        self.go_tool(fr.tool_from_tcp(start_tcp, yaw_now), "sim start over the held block")

        period = cfg.control_dt * self.time_scale
        self._confirm(f"stage {stage}: {held} on {target}, policy loop at {1 / period:.0f} Hz")
        tare = self._tare()
        tcp, yaw = fr.tcp_from_tool(self._tool())
        state = StageState(cfg, stage, blocks.held, blocks.target, self.sizes[held], self.sizes[target][0], tcp, yaw,
                           blocks.held_close, blocks.target_close)
        loop = StageLoop(state, self.ScriptedStack(), self.policy, self.gripper, fr, tcp, yaw,
                         self._policy_force(tare, yaw), self.max_speed * period, self.max_yaw_rate * period,
                         (self.workspace_lo, self.workspace_hi))
        q_cmd = self._q()
        self.streaming = not self.dry_run
        next_t = time.monotonic()
        try:
            while state.t < self.step_limit:
                tool = loop.act()
                q_cmd = self._stream(tool, q_cmd, period)
                self._log_step(loop)
                close_gripper = loop.grip()
                if close_gripper is not None:
                    self.toggle(f"{'close on' if close_gripper else 'open from'} the {held} block")
                    next_t = time.monotonic()

                next_t += period
                time.sleep(max(0.0, next_t - time.monotonic()))
                if self._arrive(tool, tare):
                    next_t = time.monotonic()
                tcp, yaw = fr.tcp_from_tool(self._tool())
                self._check(tool, tare)
                if loop.observe(tcp, yaw, self._policy_force(tare, yaw), assume_touchdown=self.dry_run):
                    log.info(f"stage {stage} done in {state.t} steps")
                    return True
            return False
        finally:
            self.hold()

    def _log_step(self, loop: StageLoop):
        s = loop.state
        self.get_logger().info(
            f"t {s.t:3d} phase {loop.script.phase} a {np.round(loop.action, 2)} res {np.round(loop.residual, 2)} "
            f"tcp {np.round(loop.tcp, 3)} f {np.round(s.force, 1)}"
            + (f" wrist {int(s.wrist_held)}{int(s.wrist_target)}" if s.t % 10 == 0 else ""))

    # ------------------------------------------------------------ motion

    def _stream(self, tool: ToolPose, q_cmd, period: float):
        """IK from the last command `q_cmd` and one point to the trajectory controller; returns the new command."""
        self._publish_target(tool)
        q = self._ik(tool, q_cmd, timeout=0.5 * period)
        if q is None:
            raise PolicyAbort(f"no IK for ({tool.x:.3f}, {tool.y:.3f}, {tool.z:.3f}) yaw {tool.yaw:.2f}")
        jump = float(np.max(np.abs(q - q_cmd)))
        if jump > self.max_joint_step:
            raise PolicyAbort(f"IK jumps {jump:.2f} rad in one period")
        if self.dry_run:
            self.dry_q, self.dry_tool = q, tool
            return q
        if self.program_running is False:
            raise PolicyAbort("the robot program stopped")
        self.traj_pub.publish(joint_trajectory([q], [self.lookahead * period]))
        return q

    def _arrive(self, tool: ToolPose, tare) -> bool:
        """Wait until the fingertips are at the command, at most arrive_timeout; True if it had to wait. Contact
        ends the wait (a held block on the tower never reaches a command below it); the stops are in _check."""
        if self.dry_run:
            return False
        end, waited = time.monotonic() + self.arrive_timeout, False
        while np.linalg.norm(self._tool().xyz() - tool.xyz()) > self.arrive_tol and time.monotonic() < end:
            forces = self._recent_forces()
            if self.program_running is False or forces is None or np.linalg.norm(forces.mean(0) - tare) > 3.0:
                return waited
            time.sleep(0.01)
            waited = True
        return waited

    def _check(self, tool: ToolPose, tare):
        """After each period: the topics are alive, the program runs, the arm follows, the force is low."""
        if self.dry_run:
            return
        if time.monotonic() - self.joints_t > 0.5:
            raise PolicyAbort("/joint_states stopped")
        if self.program_running is False:
            raise PolicyAbort("the robot program stopped (e-stop or protective stop)")
        err = float(np.linalg.norm(self._tool().xyz() - tool.xyz()))
        if err > self.tracking_tol:
            raise PolicyAbort(f"the fingertips are {err * 1000:.0f} mm from the command: the arm is not following")
        forces = self._recent_forces()
        if forces is None:
            raise PolicyAbort("the wrench topic stopped")
        f = float(np.linalg.norm(forces.mean(0) - tare))
        if f > self.guard_force:
            raise PolicyAbort(f"{f:.1f} N on the wrist, over guard_force {self.guard_force:.0f} N")

    def hold(self):
        """Stop streaming: one point at the measured joints, the controller holds there."""
        if not self.streaming:
            return
        self.streaming = False
        if self.joints is not None:
            self.traj_pub.publish(joint_trajectory([joint_vector(self.joints)], [0.1]))

    def go_tool(self, pose: ToolPose, label: str):
        """Planned move of the fingertips to `pose`."""
        q = self._ik(pose, self._q(), timeout=1.0)
        if q is None:
            raise PolicyAbort(f"no IK for {label}")
        self.go_joints(q, f"{label}: fingertips ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f})", pose)

    def go_joints(self, q, label: str, pose: ToolPose = None):
        """Planned move to the joints `q` (fingertips at `pose`), stopped past guard_force."""
        if pose is not None:
            self._publish_target(pose)
        if self.dry_run:
            self.get_logger().info(f"[dry run] {label}")
            self.dry_q, self.dry_tool = np.asarray(q, float), pose
            return
        traj = self._plan(q)
        self._confirm(f"{label} (planned, {trajectory_time(traj):.1f} s)")
        if not self.exec_ac.wait_for_server(timeout_sec=5.0):
            raise PolicyAbort("no trajectory controller action server")
        gh = wait(self.exec_ac.send_goal_async(FollowJointTrajectory.Goal(trajectory=traj)), 5.0)
        if gh is None or not gh.accepted:
            raise PolicyAbort("the trajectory controller rejected the goal")
        self.active_goal = gh
        result = gh.get_result_async()
        forces = self._recent_forces()
        if forces is None:
            self.stop_motion()
            raise PolicyAbort("the wrench topic stopped")
        tare = forces.mean(0)
        while not result.done():
            forces = self._recent_forces()
            if forces is None or np.linalg.norm(forces.mean(0) - tare) > self.guard_force:
                self.stop_motion()
                raise PolicyAbort("wrench lost or over guard_force during a planned move")
            time.sleep(0.005)
        self.active_goal = None
        res = result.result()
        if res.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise PolicyAbort(f"trajectory failed ({res.result.error_code}): {res.result.error_string}")

    def stop_motion(self):
        """Cancel a planned move, or hold if the loop was streaming."""
        gh, self.active_goal = self.active_goal, None
        if gh is not None:
            wait(gh.cancel_goal_async(), 2.0)
        self.hold()

    def toggle(self, label: str):
        """Toggle the Hand-E and wait for it: the loop pauses (about 1 s; the simulated fingers take 5 periods)."""
        if self.dry_run:
            self.get_logger().info(f"[dry run] toggle gripper: {label}")
            return
        self.get_logger().info(f"toggle gripper: {label}")
        if not self.gripper_cli.wait_for_service(timeout_sec=2.0):
            raise PolicyAbort("no /toggle_gripper service")
        res = wait(self.gripper_cli.call_async(Trigger.Request()), 5.0)
        if res is None:
            raise PolicyAbort("/toggle_gripper did not answer")
        if not res.success:
            self.get_logger().warn(f"/toggle_gripper: {res.message}")
        time.sleep(self.gripper_wait)

    # ------------------------------------------------------------ sensing

    def estimate(self, colors, kind: str) -> dict:
        """{color: BlockEstimate}, the median of estimate_frames frames taken after `settle` s at rest."""
        t0 = self.get_clock().now().nanoseconds + int(self.settle * 1e9)
        end = time.monotonic() + self.settle + self.estimate_timeout
        window = SampleWindow(colors, t0, self.estimate_frames)
        while time.monotonic() < end and not window.full():
            time.sleep(0.05)
            with self.lock:
                msgs = list(self.block_msgs)
            window.add(msgs)
        out = window.result()
        for c, e in out.items():
            self.get_logger().info(f"{kind} {c}: ({e.x:.3f}, {e.y:.3f}) top {e.top:.3f} bottom {e.bottom:.3f} "
                                   f"yaw {math.degrees(e.yaw):.1f} deg")
        return out

    def _q(self) -> np.ndarray:
        """Measured joints; in a dry run the last command."""
        if self.dry_run and self.dry_q is not None:
            return self.dry_q
        return joint_vector(self.joints)

    def _tool(self) -> ToolPose:
        """Fingertip pose from TF; in a dry run the last command, as if the arm tracked it exactly."""
        if self.dry_run and self.dry_tool is not None:
            return self.dry_tool
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.wrist_frame, Time())
        except TransformException as ex:
            raise PolicyAbort(f"no TF {self.base_frame} -> {self.wrist_frame}: {ex}") from ex
        t, q = tf.transform.translation, tf.transform.rotation
        return tool_from_wrist((t.x, t.y, t.z), (q.x, q.y, q.z, q.w), self.gripper_length)

    def _recent_forces(self, n=None):
        """The last `n` wrench samples (n, 3), or None when the topic has been silent for 0.2 s."""
        n = n or self.force_samples
        with self.lock:
            if not self.forces or time.monotonic() - self.forces[-1][0] > 0.2:
                return None
            return np.array([f for _, f in list(self.forces)[-n:]])

    def _tare(self):
        """The zero at stage start, as the sim tares its sensor in _start_stage."""
        time.sleep(0.3)
        forces = self._recent_forces(n=50)
        if forces is None:
            if self.dry_run:
                return np.zeros(3)
            raise PolicyAbort("no wrench to zero")
        return forces.mean(0)

    def _policy_force(self, tare, yaw_world: float) -> np.ndarray:
        """The wrist force in the sim's sensor axes; read in a dry run too, for the force_sign check."""
        forces = self._recent_forces()
        if forces is None:
            if self.dry_run:
                return np.zeros(3)
            raise PolicyAbort("the wrench topic stopped")
        f = forces.mean(0) - tare
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.wrench_frame, Time())
        except TransformException as ex:
            raise PolicyAbort(f"no TF {self.base_frame} -> {self.wrench_frame}: {ex}") from ex
        r = tf.transform.rotation
        f_base = quat_to_matrix((r.x, r.y, r.z, r.w)) @ f
        return sensor_force(f_base, yaw_world, self.frame, self.force_sign)

    # ------------------------------------------------------------ MoveIt

    def _ik(self, pose: ToolPose, seed, timeout: float):
        """Joint vector for a fingertip pose, or None."""
        req = ik_request(pose, joint_state(seed), self.gripper_length, self.base_frame, self.wrist_frame, self.group,
                         self.avoid_collisions, min(timeout, 1.0))
        res = wait(self.ik_cli.call_async(req), timeout + 0.05)
        if res is None or res.error_code.val != res.error_code.SUCCESS:
            return None
        return joint_vector(res.solution.joint_state)

    def _plan(self, q) -> JointTrajectory:
        req = plan_request(q, self.group, self.velocity_scaling, self.acceleration_scaling)
        res = wait(self.plan_cli.call_async(req), 15.0)
        if res is None or res.motion_plan_response.error_code.val != 1:
            raise PolicyAbort("MoveIt found no plan")
        return res.motion_plan_response.trajectory.joint_trajectory

    def _publish_target(self, pose: ToolPose):
        """The commanded wrist pose on /tower/target, for RViz."""
        msg = fill_wrist_pose(PoseStamped(), pose, self.gripper_length, self.base_frame)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.target_pub.publish(msg)

    def _confirm(self, desc: str):
        if not self.step or self.dry_run:
            self.get_logger().info(desc)
            return
        answer = input(f"\n[step] {desc}\n       Enter to run, q to stop: ")
        if answer.strip().lower().startswith("q"):
            raise PolicyAbort("stopped by the operator")


def main(args=None):
    # Ctrl-C raises KeyboardInterrupt here without shutting the context down, so the hold point still goes out.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = TowerPolicy()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    log = node.get_logger()
    try:
        node.wait_ready()
        log.info(f"Tower policy {node.policy_path} on the real arm, {'dry run' if node.dry_run else 'LIVE'}, "
                 f"time_scale {node.time_scale}, max_speed {node.max_speed} m/s. The gripper must be open now.")
        node.run()
        log.info("Tower done")
    except PolicyAbort as e:
        log.error(f"Stopped: {e}")
    except KeyboardInterrupt:
        log.warn("Interrupted")
    finally:
        try:
            node.stop_motion()
        except Exception as e:  # the context may already be down after Ctrl-C: the e-stop is the real stop
            log.error(f"Could not stop the arm: {e}")
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
