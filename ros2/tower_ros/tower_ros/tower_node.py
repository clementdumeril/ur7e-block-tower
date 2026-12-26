"""The scripted block tower (tower_ros.script) on the real UR7e.

TowerRobot implements script.Robot with the interfaces of the lab cell:

  big moves       /compute_ik, then /plan_kinematic_path
  straight moves  IK waypoints sent as one trajectory
  both run on     /scaled_joint_trajectory_controller/follow_joint_trajectory
  gripper         /toggle_gripper only toggles and reports no state, so the node tracks open/closed itself and
                  keeps it in gripper_state_file for the next run
  contact         /force_torque_sensor_broadcaster/wrench, zeroed at rest before the descent. The touchdown is a
                  trajectory at 1 cm/s, cancelled once the force is contact_force above the zero. Any other move
                  is cancelled and the run stops past guard_force.

After a stop the node waits for the operator, runs reset_command, opens the gripper if it was closed and starts
again; stages already stacked are skipped. Parameters: config/tower.yaml. Safety: README.md.

  ros2 run tower_ros tower --ros-args --params-file <config>/tower.yaml
"""

import math
import os
import shlex
import subprocess
import threading
import time
from collections import deque
from dataclasses import fields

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
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import MarkerArray

from tower_ros.geometry import (
    STAGES,
    SampleWindow,
    ToolPose,
    contact_detected,
    linear_waypoints,
    tool_from_wrist,
    waypoint_times,
)
from tower_ros.messages import (
    UR_JOINTS,
    blocks_from_markers,
    fill_wrist_pose,
    ik_request,
    joint_trajectory,
    joint_vector,
    plan_request,
    trajectory_controller_request,
    trajectory_time,
)
from tower_ros.script import Robot, TowerAbort, TowerParams, TowerScript


def wait(future, timeout: float):
    """Result of a future the executor thread completes, or None after `timeout` s."""
    end = time.monotonic() + timeout
    while not future.done():
        if time.monotonic() > end:
            return None
        time.sleep(0.005)
    return future.result()


class TowerRobot(Node, Robot):
    """script.Robot on the UR7e. The script runs in the main thread; an executor thread serves the callbacks."""

    def __init__(self):
        super().__init__("tower")
        self._setup_parameters()
        self._setup_interfaces()

        self.lock = threading.Lock()  # forces and block_msgs, written by the callbacks
        self.joints = None
        self.start_joints = None  # the first joint state: the pose each stage starts and estimates from
        self.forces = deque(maxlen=2000)  # (monotonic time, force xyz in N)
        self.block_msgs = deque(maxlen=200)  # (stamp ns, {color: BlockEstimate})
        self.zero = None  # force at rest, set by zero_wrench
        self.closed = self._read_gripper_state()
        self.active_goal = None
        self.dry_seed = None  # dry run: joints and fingertips after the last command
        self.dry_pose = None

    def _setup_parameters(self):
        """Units and meaning: config/tower.yaml."""
        dp = self.declare_parameter
        # operator
        self.step = bool(dp("step", True).value)
        self.dry_run = bool(dp("dry_run", False).value)
        self.stages = int(dp("stages", 2).value)
        self.retry = bool(dp("retry", True).value)
        self.reset_command = dp("reset_command", "ros2 run ur7e_utils reset_state").value
        # motion
        self.velocity_scaling = float(dp("velocity_scaling", 0.1).value)
        self.acceleration_scaling = float(dp("acceleration_scaling", 0.1).value)
        self.planner_id = dp("planner_id", "RRTConnectkConfigDefault").value
        self.avoid_collisions = bool(dp("avoid_collisions", True).value)
        self.linear_step = float(dp("linear_step", 0.005).value)
        self.touchdown_step = float(dp("touchdown_step", 0.001).value)
        self.max_joint_step = float(dp("max_joint_step", 0.15).value)
        # force
        self.guard_force = float(dp("guard_force", 15.0).value)
        self.force_samples = int(dp("force_samples", 10).value)
        self.wrench_topic = dp("wrench_topic", "/force_torque_sensor_broadcaster/wrench").value
        self.zero_service = dp("zero_service", "/io_and_status_controller/zero_ftsensor").value
        # block estimates
        self.settle = float(dp("settle", 1.0).value)
        self.estimate_frames = int(dp("estimate_frames", 5).value)
        self.estimate_timeout = float(dp("estimate_timeout", 6.0).value)
        # gripper
        self.gripper_service = dp("gripper_service", "/toggle_gripper").value
        self.gripper_wait = float(dp("gripper_wait", 1.5).value)
        self.gripper_state_file = os.path.expanduser(dp("gripper_state_file", "~/.ros/tower_gripper_state").value)
        # frames
        self.base_frame = dp("base_frame", "base_link").value
        self.wrist_frame = dp("wrist_frame", "wrist_3_link").value
        self.group = dp("group", "ur_manipulator").value

        # every TowerParams field is a parameter; block_heights is green_height, black_height and red_height
        defaults = TowerParams()
        values = {}
        for f in fields(TowerParams):
            if f.name == "block_heights":
                continue
            v = getattr(defaults, f.name)
            got = dp(f.name, list(v) if isinstance(v, tuple) else v).value
            values[f.name] = tuple(got) if isinstance(v, tuple) else type(v)(got)
        values["block_heights"] = {c: float(dp(f"{c}_height", h).value) for c, h in defaults.block_heights.items()}
        self.tower_params = TowerParams(**values)

    def _setup_interfaces(self):
        cb = ReentrantCallbackGroup()
        self.create_subscription(JointState, "/joint_states", self.joint_cb, 10, callback_group=cb)
        self.create_subscription(WrenchStamped, self.wrench_topic, self.wrench_cb, 50, callback_group=cb)
        self.create_subscription(MarkerArray, "/tower/blocks", self.blocks_cb, 10, callback_group=cb)
        self.target_pub = self.create_publisher(PoseStamped, "/tower/target", 1)
        self.ik_cli = self.create_client(GetPositionIK, "/compute_ik", callback_group=cb)
        self.plan_cli = self.create_client(GetMotionPlan, "/plan_kinematic_path", callback_group=cb)
        self.gripper_cli = self.create_client(Trigger, self.gripper_service, callback_group=cb)
        self.zero_cli = self.create_client(Trigger, self.zero_service, callback_group=cb)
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
        self.joints = msg
        if self.start_joints is None:
            self.start_joints = msg
            self.get_logger().info("Recorded the start pose, each stage starts and estimates from here")

    def wrench_cb(self, msg: WrenchStamped):
        f = msg.wrench.force
        with self.lock:
            self.forces.append((time.monotonic(), np.array([f.x, f.y, f.z])))

    def blocks_cb(self, msg: MarkerArray):
        stamp, ests = blocks_from_markers(msg)
        if stamp is not None:
            with self.lock:
                self.block_msgs.append((stamp, ests))

    # ------------------------------------------------------------ setup

    def wait_ready(self):
        """Joint states, MoveIt and the wrench are there, or TowerAbort."""
        end = time.monotonic() + 10.0
        while self.start_joints is None:
            if time.monotonic() > end:
                raise TowerAbort("no /joint_states")
            time.sleep(0.05)
        for cli, name in ((self.ik_cli, "/compute_ik"), (self.plan_cli, "/plan_kinematic_path")):
            if not cli.wait_for_service(timeout_sec=10.0):
                raise TowerAbort(f"no {name}: is MoveIt up?")
        if self.dry_run:
            return
        time.sleep(0.5)
        if self._recent_forces() is None:
            raise TowerAbort("no wrench on the wrench topic: the touchdown needs it")

    def switch_to_trajectory_controller(self):
        """After free drive the trajectory controller may be inactive."""
        if not self.switch_cli.wait_for_service(timeout_sec=5.0):
            self.get_logger().warn("No controller_manager, assuming scaled_joint_trajectory_controller is active")
            return
        res = wait(self.switch_cli.call_async(trajectory_controller_request()), 5.0)
        if res is None or not res.ok:
            self.get_logger().warn("Could not switch to scaled_joint_trajectory_controller")

    # ------------------------------------------------------------ Robot interface

    def go_start(self, label: str):
        if self.dry_run:
            self.get_logger().info(f"[dry run] {label}")
            self.dry_seed, self.dry_pose = self.start_joints, None
            return
        traj = self._plan(joint_vector(self.start_joints))
        self._confirm(f"{label} (planned, {trajectory_time(traj):.1f} s)")
        self._execute(traj, None)

    def estimate(self, colors, close: bool) -> dict:
        t0 = self.get_clock().now().nanoseconds + int(self.settle * 1e9)
        end = time.monotonic() + self.settle + self.estimate_timeout
        window = SampleWindow(colors, t0, self.estimate_frames)
        while time.monotonic() < end and not window.full():
            time.sleep(0.05)
            with self.lock:
                msgs = list(self.block_msgs)
            window.add(msgs)
        out = window.result()
        kind = "close-up" if close else "coarse"
        for c, samples in window.samples.items():
            if c in out:
                e = out[c]
                self.get_logger().info(f"{kind} {c}: ({e.x:.3f}, {e.y:.3f}) top {e.top:.3f} "
                                       f"height {e.height * 1000:.0f} mm yaw {math.degrees(e.yaw):.1f} deg "
                                       f"({len(samples)} frames)")
            else:
                self.get_logger().warn(f"{kind}: no {c} block ({len(samples)} frames)")
        return out

    def move(self, pose: ToolPose, label: str, speed=None, stop_force=None) -> bool:
        self._publish_target(pose)
        desc = (f"{label}: fingertips ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f}) yaw {math.degrees(pose.yaw):.1f} deg"
                + (" planned" if speed is None else f" straight at {speed * 100:.1f} cm/s")
                + (f", stop at {stop_force:.0f} N" if stop_force else ""))
        if speed is None:
            sol = self._ik(pose, self._seed())
            if sol is None:
                raise TowerAbort(f"no IK for {desc}")
            if self.dry_run:
                return self._dry(desc, pose, sol)
            traj = self._plan(joint_vector(sol))
            self._confirm(f"{desc} ({trajectory_time(traj):.1f} s)")
            return self._execute(traj, None)

        qs, times, sol = self._straight(pose, speed, self.touchdown_step if stop_force else self.linear_step, desc)
        if self.dry_run:
            return self._dry(f"{desc}, {len(qs)} waypoints, {times[-1]:.1f} s", pose, sol)
        if stop_force and self.zero is None:
            raise TowerAbort("contact move without a zeroed wrench")
        self._confirm(f"{desc} ({times[-1]:.1f} s)")
        return self._execute(joint_trajectory(qs, times), stop_force)

    def zero_wrench(self):
        if self.dry_run:
            self.get_logger().info("[dry run] zero the wrench")
            return
        if self.zero_cli.wait_for_service(timeout_sec=1.0):
            res = wait(self.zero_cli.call_async(Trigger.Request()), 3.0)
            if res is None or not res.success:
                self.get_logger().warn("zero_ftsensor failed, using the software zero only")
        time.sleep(0.5)
        forces = self._recent_forces(n=150)
        if forces is None:
            raise TowerAbort("no wrench to zero")
        self.zero = forces.mean(0)

    def gripper(self, close: bool, label: str):
        if close == self.closed:
            self.get_logger().warn(f"{label}: the gripper should already be {'closed' if close else 'open'}, skipping")
            return
        if self.dry_run:
            self.get_logger().info(f"[dry run] toggle gripper: {label}")
            self.closed = close
            return
        self._confirm(f"toggle gripper: {label}")
        if not self.gripper_cli.wait_for_service(timeout_sec=5.0):
            raise TowerAbort("no /toggle_gripper service")
        res = wait(self.gripper_cli.call_async(Trigger.Request()), 5.0)
        if res is None:
            raise TowerAbort("/toggle_gripper did not answer")
        if not res.success:
            self.get_logger().warn(f"/toggle_gripper: {res.message}")
        self.closed = close
        self._write_gripper_state()
        time.sleep(self.gripper_wait)

    # ------------------------------------------------------------ after a stop

    def _read_gripper_state(self) -> bool:
        """Whether the last run left the gripper closed; no file: open."""
        try:
            with open(self.gripper_state_file) as f:
                return f.read().strip() == "closed"
        except OSError:
            return False

    def _write_gripper_state(self):
        try:
            os.makedirs(os.path.dirname(self.gripper_state_file), exist_ok=True)
            with open(self.gripper_state_file, "w") as f:
                f.write("closed" if self.closed else "open")
        except OSError as e:
            self.get_logger().warn(f"Could not save the gripper state: {e}")

    def open_if_closed(self):
        if self.closed:
            self.get_logger().warn(f"The gripper was left closed ({self.gripper_state_file}): opening it. If it is "
                                   "already open, stop here and toggle it once by hand.")
            self.gripper(False, "open before starting")

    def recover(self) -> bool:
        """After a stop: wait for the operator, reset the arm, and say whether to start again."""
        answer = input("\n[stopped] Fix the cause, release the e-stop (turn it clockwise), then Enter to reset the "
                       "arm and resume (stacked stages are skipped), q to quit: ")
        if answer.strip().lower().startswith("q"):
            return False
        self.get_logger().info(f"Running: {self.reset_command}")
        try:
            res = subprocess.run(shlex.split(self.reset_command), timeout=60)
            if res.returncode != 0:
                self.get_logger().warn(f"{self.reset_command} exited with {res.returncode}")
        except (OSError, subprocess.TimeoutExpired) as e:
            self.get_logger().warn(f"{self.reset_command} failed ({e}): run it by hand")
            input("Enter once the arm is reset: ")
        time.sleep(2.0)
        self.switch_to_trajectory_controller()
        self.zero = None
        self.open_if_closed()
        return True

    # ------------------------------------------------------------ operator and dry run

    def _confirm(self, desc: str):
        if not self.step:
            self.get_logger().info(desc)
            return
        answer = input(f"\n[step] {desc}\n       Enter to run, q to stop: ")
        if answer.strip().lower().startswith("q"):
            raise TowerAbort("stopped by the operator")

    def _dry(self, desc: str, pose: ToolPose, sol: JointState) -> bool:
        """Log a move and pretend the arm made it, without contact."""
        self.get_logger().info(f"[dry run] {desc}")
        self.dry_seed, self.dry_pose = sol, pose
        return False

    def _seed(self) -> JointState:
        if self.dry_run and self.dry_seed is not None:
            return self.dry_seed
        return self.joints

    # ------------------------------------------------------------ sensing

    def _current_tool(self) -> ToolPose:
        """Fingertip pose from TF."""
        if self.dry_run and self.dry_pose is not None:
            return self.dry_pose
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.wrist_frame, Time())
        except TransformException as ex:
            raise TowerAbort(f"no TF {self.base_frame} -> {self.wrist_frame}: {ex}") from ex
        t, q = tf.transform.translation, tf.transform.rotation
        return tool_from_wrist((t.x, t.y, t.z), (q.x, q.y, q.z, q.w), self.tower_params.gripper_length)

    def _recent_forces(self, n=None):
        """The last `n` wrench samples (n, 3), or None when the topic has been silent for 0.2 s."""
        n = n or self.force_samples
        with self.lock:
            if not self.forces or time.monotonic() - self.forces[-1][0] > 0.2:
                return None
            return np.array([f for _, f in list(self.forces)[-n:]])

    # ------------------------------------------------------------ MoveIt and the trajectory controller

    def _publish_target(self, pose: ToolPose):
        """The commanded wrist pose on /tower/target, for RViz."""
        msg = fill_wrist_pose(PoseStamped(), pose, self.tower_params.gripper_length, self.base_frame)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.target_pub.publish(msg)

    def _ik(self, pose: ToolPose, seed: JointState):
        """Joint state for a fingertip pose, or None."""
        req = ik_request(pose, seed, self.tower_params.gripper_length, self.base_frame, self.wrist_frame, self.group,
                         self.avoid_collisions, timeout=1.0)
        res = wait(self.ik_cli.call_async(req), 5.0)
        if res is None or res.error_code.val != res.error_code.SUCCESS:
            return None
        return res.solution.joint_state

    def _straight(self, pose: ToolPose, speed: float, step: float, desc: str):
        """IK every `step` m on the line from here to `pose`: joint vectors, times (s), last joint state."""
        start, seed = self._current_tool(), self._seed()
        wps = linear_waypoints(start, pose, step)
        prev, qs = joint_vector(seed), []
        for wp in wps:
            seed = self._ik(wp, seed)
            if seed is None:
                raise TowerAbort(f"no IK at ({wp.x:.3f}, {wp.y:.3f}, {wp.z:.3f}) on the way: {desc}")
            q = joint_vector(seed)
            jump = np.max(np.abs(q - prev))
            if jump > self.max_joint_step:
                raise TowerAbort(f"IK jumps {jump:.2f} rad on the way: {desc}")
            qs.append(q)
            prev = q
        return qs, waypoint_times(start, wps, speed), seed

    def _plan(self, q) -> JointTrajectory:
        req = plan_request(q, self.group, self.velocity_scaling, self.acceleration_scaling, self.planner_id)
        res = wait(self.plan_cli.call_async(req), 15.0)
        if res is None or res.motion_plan_response.error_code.val != 1:
            raise TowerAbort("MoveIt found no plan")
        return res.motion_plan_response.trajectory.joint_trajectory

    def _execute(self, traj: JointTrajectory, stop_force) -> bool:
        """Run a trajectory and watch the wrist force. Past stop_force (above the last zero): cancel, return True.
        Past guard_force (above the force at the start of the move) or without a wrench: cancel, TowerAbort."""
        if not self.exec_ac.wait_for_server(timeout_sec=5.0):
            raise TowerAbort("no trajectory controller action server")
        forces = self._recent_forces()
        if forces is None:
            raise TowerAbort("the wrench topic stopped")
        guard_zero = forces.mean(0)
        gh = wait(self.exec_ac.send_goal_async(FollowJointTrajectory.Goal(trajectory=traj)), 5.0)
        if gh is None or not gh.accepted:
            raise TowerAbort("the trajectory controller rejected the goal")
        self.active_goal = gh
        result = gh.get_result_async()
        touched = False
        try:
            while not result.done():
                forces = self._recent_forces()
                if forces is None:
                    raise TowerAbort("the wrench topic stopped during a move")
                if stop_force and contact_detected(forces, self.zero, stop_force):
                    touched = True
                    break
                if contact_detected(forces, guard_zero, self.guard_force):
                    raise TowerAbort(f"more than {self.guard_force:.0f} N on the wrist")
                time.sleep(0.002)
        except TowerAbort:
            self.stop_motion()
            raise
        if touched:
            f = np.linalg.norm(forces.mean(0) - self.zero)
            self.stop_motion()
            wait(result, 5.0)
            time.sleep(0.3)
            z = self._current_tool().z
            self.get_logger().info(f"contact: {f:.1f} N, fingertips stopped at z {z:.4f}")
            return True
        self.active_goal = None
        res = result.result()
        if res.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise TowerAbort(f"trajectory failed ({res.result.error_code}): {res.result.error_string}")
        return False

    def stop_motion(self):
        """Cancel the running trajectory: the controller holds the arm where it is."""
        gh, self.active_goal = self.active_goal, None
        if gh is not None:
            wait(gh.cancel_goal_async(), 2.0)


def main(args=None):
    rclpy.init(args=args)
    node = TowerRobot()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    log = node.get_logger()
    try:
        node.wait_ready()
        mode = "dry run" if node.dry_run else ("step mode" if node.step else "CONTINUOUS")
        log.info(f"Tower on the real arm, {mode}, gripper_length {node.tower_params.gripper_length:.3f} m. "
                 "The gripper must be open now.")
        if not node.dry_run:
            node.switch_to_trajectory_controller()
            node.open_if_closed()
        stages = STAGES[:max(1, min(node.stages, len(STAGES)))]
        while True:
            try:
                TowerScript(node, node.tower_params, log=log.info).run(stages)
                log.info("Tower done")
                break
            except TowerAbort as e:
                node.stop_motion()
                log.error(f"Stopped: {e}")
                if str(e) == "stopped by the operator" or node.dry_run or not node.retry or not node.recover():
                    break
                log.info("Starting again from the start pose")
    except TowerAbort as e:
        log.error(f"Stopped: {e}")
    except KeyboardInterrupt:
        log.warn("Interrupted")
    finally:
        try:
            node.stop_motion()
        except Exception as e:  # the context may already be down after Ctrl-C: the e-stop is the real stop
            log.error(f"Could not cancel the trajectory: {e}")
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
