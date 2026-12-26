"""ROS messages to and from the arrays and poses of tower_ros.geometry. No node, no waiting, no state."""

import numpy as np
from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetMotionPlan, GetPositionIK
from rclpy.time import Time
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

from tower_ros.geometry import ToolPose, estimate_from_marker, wrist_from_tool

UR_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
             "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


def joint_vector(js: JointState) -> np.ndarray:
    """Joint positions (rad) in UR_JOINTS order; /joint_states lists them in another one."""
    idx = {n: i for i, n in enumerate(js.name)}
    return np.array([js.position[idx[n]] for n in UR_JOINTS])


def joint_state(q) -> JointState:
    return JointState(name=list(UR_JOINTS), position=[float(v) for v in q])


def duration(t: float) -> Duration:
    return Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))


def joint_trajectory(qs, times) -> JointTrajectory:
    """Joint vectors `qs` reached `times` seconds after the start."""
    return JointTrajectory(joint_names=list(UR_JOINTS), points=[
        JointTrajectoryPoint(positions=[float(v) for v in q], time_from_start=duration(t))
        for q, t in zip(qs, times)])


def trajectory_time(traj: JointTrajectory) -> float:
    if not traj.points:
        return 0.0
    d = traj.points[-1].time_from_start
    return d.sec + d.nanosec * 1e-9


def blocks_from_markers(msg: MarkerArray):
    """(stamp in ns, {color: BlockEstimate}) from /tower/blocks; the stamp is None when no block is seen."""
    ests, stamp = {}, None
    for m in msg.markers:
        if m.action != Marker.ADD:
            continue
        p, q = m.pose.position, m.pose.orientation
        n = int(m.text) if m.text.isdigit() else 0
        ests[m.ns] = estimate_from_marker((p.x, p.y, p.z), (q.x, q.y, q.z, q.w), m.scale.z, n)
        stamp = Time.from_msg(m.header.stamp).nanoseconds
    return stamp, ests


def fill_wrist_pose(msg: PoseStamped, pose: ToolPose, gripper_length: float, frame: str) -> PoseStamped:
    """The wrist_3_link pose that puts the fingertips at `pose`, which is given in `frame` (base_link)."""
    xyz, quat = wrist_from_tool(pose, gripper_length)
    msg.header.frame_id = frame
    p, o = msg.pose.position, msg.pose.orientation
    p.x, p.y, p.z = (float(v) for v in xyz)
    o.x, o.y, o.z, o.w = (float(v) for v in quat)
    return msg


def ik_request(pose: ToolPose, seed: JointState, gripper_length: float, base_frame: str, wrist_frame: str,
               group: str, avoid_collisions: bool, timeout: float) -> GetPositionIK.Request:
    """/compute_ik for the fingertip `pose`, starting from the joints `seed`."""
    req = GetPositionIK.Request()
    ik = req.ik_request
    ik.group_name = group
    ik.ik_link_name = wrist_frame
    ik.avoid_collisions = avoid_collisions
    ik.timeout = duration(timeout)
    ik.robot_state.joint_state = seed
    fill_wrist_pose(ik.pose_stamped, pose, gripper_length, base_frame)
    return req


def plan_request(q, group: str, velocity_scaling: float, acceleration_scaling: float,
                 planner_id: str = "") -> GetMotionPlan.Request:
    """/plan_kinematic_path from the current state to the joint vector `q`, within 0.01 rad per joint."""
    req = GetMotionPlan.Request()
    mpr = req.motion_plan_request
    mpr.group_name = group
    mpr.allowed_planning_time = 5.0
    mpr.num_planning_attempts = 3
    mpr.planner_id = planner_id  # empty: MoveIt's default
    mpr.max_velocity_scaling_factor = velocity_scaling
    mpr.max_acceleration_scaling_factor = acceleration_scaling
    goal = Constraints()
    for name, pos in zip(UR_JOINTS, q):
        goal.joint_constraints.append(JointConstraint(joint_name=name, position=float(pos), tolerance_above=0.01,
                                                      tolerance_below=0.01, weight=1.0))
    mpr.goal_constraints.append(goal)
    return req


def trajectory_controller_request() -> SwitchController.Request:
    """Activate the trajectory controller, which may be off after free drive."""
    req = SwitchController.Request()
    req.activate_controllers = ["scaled_joint_trajectory_controller"]
    req.deactivate_controllers = ["freedrive_mode_controller", "forward_position_controller",
                                  "forward_velocity_controller"]
    req.strictness = SwitchController.Request.BEST_EFFORT
    req.activate_asap = True
    return req
