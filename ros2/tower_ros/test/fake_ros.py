"""A stand-in for ROS and for the arm, so the two nodes run in the tests: no ROS, no threads, virtual time.

The fake joints are (x, y, z, yaw) of wrist_3_link, so IK, planning and TF are exact and the arm follows every
trajectory exactly. The camera sees the true block poses. A held block that is pushed into another one gives a
force proportional to the overlap. It checks the logic and the stops of the nodes, not real dynamics.
"""

import importlib
import math
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

STIFFNESS = 2000.0  # N/m, held block on the block below
MESSAGES = {
    "builtin_interfaces.msg": ["Duration"],
    "control_msgs.action": ["FollowJointTrajectory"],
    "controller_manager_msgs.srv": ["SwitchController"],
    "geometry_msgs.msg": ["PoseStamped", "WrenchStamped"],
    "moveit_msgs.msg": ["Constraints", "JointConstraint"],
    "moveit_msgs.srv": ["GetMotionPlan", "GetPositionIK"],
    "sensor_msgs.msg": ["JointState", "PointCloud2"],
    "std_msgs.msg": ["Bool", "Float32"],
    "std_srvs.srv": ["Trigger"],
    "trajectory_msgs.msg": ["JointTrajectory", "JointTrajectoryPoint"],
    "visualization_msgs.msg": ["Marker", "MarkerArray"],
}


class Msg:
    """A message or service with any field; unset fields appear on first use."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = [] if name in ("goal_constraints", "joint_constraints", "markers", "points") else Msg()
        setattr(self, name, value)
        return value


class Future:
    def __init__(self, result, ready=lambda: True):
        self.result, self.done = (lambda: result), ready


class Time:
    def __init__(self, nanoseconds=0):
        self.nanoseconds = nanoseconds

    def to_msg(self):
        return self

    from_msg = staticmethod(lambda stamp: stamp)


class FakeCell:
    """The arm, the gripper, the blocks and the clock. `log` keeps every command sent to the arm."""

    def __init__(self, params=None):
        self.params = params or {}
        self.t = 100.0
        self.q = np.array([0.45, 0.0, 0.40, 0.0, 0.0, 0.0])
        self.path = []  # (time, joints) still to go
        self.table = -0.206
        self.blocks = {"green": [0.45, -0.10, self.table, 0.05, 0.2],  # x, y, bottom, height, yaw
                       "black": [0.55, 0.12, self.table, 0.08, -0.3],
                       "red": [0.40, 0.08, self.table, 0.03, 0.5]}
        self.closed, self.held = False, None
        self.log = []
        self.lines = []  # node log
        self.subs, self.declared, self.names = {}, {}, set()
        # faults
        self.frozen = False  # the arm does not follow
        self.extra_force = 0.0  # N along the wrist axis
        self.silent = set()  # topics that stopped
        self.program = True  # robot program running

    # ---------------------------------------------------------------- arm

    @property
    def tip(self):
        return self.q[:3] - [0.0, 0.0, 0.16]

    def sleep(self, dt):
        end = self.t + max(dt, 1e-4)
        while self.t < end - 1e-9:
            self.advance(min(0.01, end - self.t))

    def advance(self, dt):
        t0, self.t = self.t, self.t + dt
        before = self.q.copy()
        while self.path and not self.frozen:
            t, q = self.path[0]
            if t <= self.t:
                self.q, t0 = q.copy(), t
                self.path.pop(0)
            else:
                self.q = self.q + (q - self.q) * (self.t - t0) / (t - t0)
                break
        if self.held:
            b = self.blocks[self.held]
            b[0], b[1], b[2], b[4] = b[0] + self.q[0] - before[0], b[1] + self.q[1] - before[1], \
                b[2] + self.q[2] - before[2], b[4] + self.q[3] - before[3]
        self.publish()

    def below(self, held):
        x, y = self.blocks[held][:2]
        return max([b[2] + b[3] for c, b in self.blocks.items()
                    if c != held and math.hypot(b[0] - x, b[1] - y) < 0.02] + [self.table])

    def force(self):
        overlap = max(0.0, self.below(self.held) - self.blocks[self.held][2]) if self.held else 0.0
        return -(STIFFNESS * overlap + self.extra_force)  # z of the wrist frame points down

    def toggle(self):
        self.closed = not self.closed
        self.log.append(("toggle", "close" if self.closed else "open"))
        if self.closed:
            on = [c for c, b in self.blocks.items() if math.hypot(b[0] - self.tip[0], b[1] - self.tip[1]) < 0.01
                  and b[2] < self.tip[2] < b[2] + b[3]]
            self.held = on[0] if on else None
        elif self.held:
            self.blocks[self.held][2] = self.below(self.held)
            self.held = None

    def follow(self, kind, trajectory):
        points = [(p.time_from_start.sec + p.time_from_start.nanosec * 1e-9, np.array(p.positions, float))
                  for p in trajectory.points]
        self.log.append((kind, points))
        self.path = [(self.t + t, q) for t, q in points]
        return self.t + points[-1][0]

    # ---------------------------------------------------------------- topics

    def send(self, topic, msg):
        if topic in self.subs and topic not in self.silent:
            self.subs[topic](msg)

    def publish(self):
        self.send("/joint_states", self.joint_state(self.q))
        self.send("/force_torque_sensor_broadcaster/wrench", Msg(
            header=Msg(frame_id="tool0"), wrench=Msg(force=Msg(x=0.0, y=0.0, z=self.force()))))
        self.send("/io_and_status_controller/robot_program_running", Msg(data=self.program))
        if int(self.t * 5) != int((self.t - 0.01) * 5):
            self.send("/tower/blocks", Msg(markers=[self.marker(c) for c in self.blocks if c != self.held]))

    def marker(self, color):
        x, y, bottom, height, yaw = self.blocks[color]
        tall = bottom + height - self.table  # the camera measures the top from the table
        return Msg(action=0, ns=color, text="500", header=Msg(stamp=Time(int(self.t * 1e9))), scale=Msg(z=tall),
                   pose=Msg(position=Msg(x=x, y=y, z=self.table + tall / 2),
                            orientation=Msg(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))

    def joint_state(self, q):
        return Msg(name=list(JOINTS), position=[float(v) for v in q])

    # ---------------------------------------------------------------- services

    def call(self, name, request):
        if name == "/compute_ik":
            p = request.ik_request.pose_stamped.pose
            seed = request.ik_request.robot_state.joint_state.position
            yaw = 2 * math.atan2(-p.orientation.x, p.orientation.y)
            yaw = seed[3] + (yaw - seed[3] + math.pi) % (2 * math.pi) - math.pi
            q = [p.position.x, p.position.y, p.position.z, yaw, 0.0, 0.0]
            return Msg(error_code=Msg(val=1, SUCCESS=1), solution=Msg(joint_state=self.joint_state(q)))
        self.log.append((name,))
        if name == "/plan_kinematic_path":
            goal = [c.position for c in request.motion_plan_request.goal_constraints[0].joint_constraints]
            last = Msg(positions=goal, time_from_start=Msg(sec=1, nanosec=0))
            return Msg(motion_plan_response=Msg(error_code=Msg(val=1), trajectory=Msg(
                joint_trajectory=Msg(joint_names=list(JOINTS), points=[last]))))
        if name == "/toggle_gripper":
            self.toggle()
        return Msg(success=True, ok=True, message="")


JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


def modules(cell: FakeCell) -> dict:
    """The ROS modules the nodes import, bound to `cell`."""

    class Client:
        def __init__(self, name):
            self.name = name

        def wait_for_service(self, timeout_sec):
            return True

        def call_async(self, request):
            return Future(cell.call(self.name, request))

    class ActionClient:
        def __init__(self, node, action, name, callback_group=None):
            cell.names.add(name)

        def wait_for_server(self, timeout_sec):
            return True

        def send_goal_async(self, goal):
            end = cell.follow("goal", goal.trajectory)
            result = Msg(result=Msg(error_code=0))

            def cancel():
                cell.log.append(("cancel",))
                cell.path = []
                return Future(None)

            return Future(Msg(accepted=True, cancel_goal_async=cancel,
                              get_result_async=lambda: Future(result, lambda: not cell.path or cell.t >= end)))

    class Node:
        def __init__(self, name):
            self.node_name = name

        def declare_parameter(self, name, default):
            cell.declared[name] = default
            return SimpleNamespace(value=cell.params.get(name, default))

        def create_subscription(self, msg_type, topic, callback, qos, callback_group=None):
            cell.names.add(topic)
            cell.subs[topic] = callback

        def create_publisher(self, msg_type, topic, qos):
            cell.names.add(topic)
            stream = topic.endswith("/joint_trajectory")
            return SimpleNamespace(publish=lambda m: cell.follow("stream", m) if stream else None)

        def create_client(self, srv_type, name, callback_group=None):
            cell.names.add(name)
            return Client(name)

        def get_logger(self):
            write = lambda text, **_: cell.lines.append(text)  # noqa: E731
            return SimpleNamespace(debug=write, info=write, warn=write, error=write)

        def get_clock(self):
            return SimpleNamespace(now=lambda: Time(int(cell.t * 1e9)))

        def destroy_node(self):
            pass

    class Buffer:
        def lookup_transform(self, target, source, time):
            x, y, z, yaw = cell.q[:4]
            return Msg(transform=Msg(translation=Msg(x=x, y=y, z=z), rotation=Msg(
                x=-math.sin(yaw / 2), y=math.cos(yaw / 2), z=0.0, w=0.0)))

    nothing = type("Nothing", (), {"__init__": lambda self, *a, **k: None, "add_node": lambda self, node: None,
                                   "spin": lambda self: None, "shutdown": lambda self: None, "NO": 0})
    content = {name: {c: type(c, (Msg,), {"Request": Msg, "Goal": Msg}) for c in classes}
               for name, classes in MESSAGES.items()}
    content["visualization_msgs.msg"]["Marker"].ADD = 0
    content["controller_manager_msgs.srv"]["SwitchController"].Request = type("Request", (Msg,), {"BEST_EFFORT": 1})
    content["control_msgs.action"]["FollowJointTrajectory"].Result = SimpleNamespace(SUCCESSFUL=0)
    content |= {
        "rclpy": {"init": lambda **_: None, "try_shutdown": lambda: None},
        "rclpy.action": {"ActionClient": ActionClient},
        "rclpy.callback_groups": {"ReentrantCallbackGroup": nothing},
        "rclpy.executors": {"MultiThreadedExecutor": nothing},
        "rclpy.node": {"Node": Node},
        "rclpy.signals": {"SignalHandlerOptions": nothing},
        "rclpy.time": {"Time": Time},
        "tf2_ros": {"Buffer": Buffer, "TransformException": RuntimeError, "TransformListener": nothing},
        "sensor_msgs_py": {},
        "sensor_msgs_py.point_cloud2": {},
    }
    for name in list(content):
        content.setdefault(name.split(".")[0], {})
    out = {}
    for name, attributes in content.items():
        out[name] = ModuleType(name)
        out[name].__dict__.update(attributes)
    for name in out:
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(out[parent], child, out[name])
    return out


def load_node(monkeypatch, cell: FakeCell, name: str):
    """Import tower_ros.<name> against the fake ROS, with its clock and sleeps on the cell's time."""
    for module, fake in modules(cell).items():
        monkeypatch.setitem(sys.modules, module, fake)
    bound = (f"tower_ros.{name}", "tower_ros.messages")  # imported anew for each cell
    for module in bound:
        sys.modules.pop(module, None)
    node = importlib.import_module(bound[0])
    for module in bound:
        sys.modules.pop(module, None)
    if hasattr(node, "time"):
        monkeypatch.setattr(node, "time", SimpleNamespace(monotonic=lambda: cell.t, sleep=cell.sleep))
    return node
