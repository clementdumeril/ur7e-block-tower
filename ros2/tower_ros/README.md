# tower_ros

ROS 2 package that builds the block tower on the real UR7e (Robotiq Hand-E, wrist RealSense, wrist force sensor):
black on green, then red on black.

| Node | |
|---|---|
| `perception` | block poses from the wrist camera cloud, by color and height above the table |
| `tower` | the scripted stack: a close-up before each descent, a touchdown that stops on the wrist force |
| `tower_policy` | the residual PPO policy (`runs/tower_v6`) on top of the simulation's script; experimental |

Use `tower` to build the tower. `tower_policy` does not beat the script in simulation ([results](../../docs/RESULTS.md)).

## What has run on the real arm

| | On record | Not on record |
|---|---|---|
| `tower` | black on green, in step mode; the touchdown stopped at 3.1 N | red on black, a full tower, continuous mode, `tower_fast.yaml`, restarting after a stop |
| `tower_policy` | reached the black block; one run stopped at 74 N, the block's top against the gripper palm; `grasp_raise` was added for this | a placement |

No success rate has been measured on the arm. The code was reorganized after those runs: this version has only run in
the tests, against a fake arm. Start again with `dry_run`, then step mode.

## Safety

The e-stop is the real stop: keep a hand on it. The nodes stop the arm as follows (defaults of
[`tower.yaml`](config/tower.yaml)):

| | `tower` | `tower_policy` |
|---|---|---|
| Asks for Enter (`step: true`) | before every motion and gripper toggle | before every planned move and once per stage; the loop then moves and toggles by itself |
| Speed | 1 to 3 cm/s in straight moves, planned moves at 10 % of the joint limits | up to 0.17 m/s in the loop (`time_scale: 3`), planned moves at 10 % |
| Force on the wrist | 15 N above the start of the move (`guard_force`); 3 N in the touchdown, 6 N in the approach to it | 15 N above the start of the stage or of the planned move |
| How often it is checked | every 2 ms | planned moves every 5 ms; in the loop once per period, 0.15 s, up to 26 mm of travel |
| Wrench topic silent | 0.2 s | 0.2 s |
| Joint states silent | not checked | 0.5 s, in the loop |
| Arm not following | left to the trajectory controller | fingertips 4 cm from the command (`tracking_tol`), in the loop |
| Robot program stopped | not checked | stops, in the loop |
| IK | no solution, or a jump of 0.15 rad between waypoints: the move does not start | no solution, or a jump of 0.2 rad in one period |
| Estimates | block not seen, or close-up 5 cm from the first estimate | the same, or table 3 cm from `table_z_expected` |
| Travel | touchdown at most 4 mm below the estimated top | 160 periods per stage |
| After a stop | cancels the trajectory, waits for the operator | holds the last measured position, exits |

What they do not do:

- The policy loop does not keep the force under 15 N: it checks once per period, and the run above read 74 N when it
  stopped.
- If `/joint_states` goes silent, `tower_policy` holds the last position it received, which the arm may have left.
- Ctrl+C in `tower` may not cancel the running trajectory, since ROS can shut down first. Use the e-stop.
- `/toggle_gripper` reports no state. `tower` keeps it in `~/.ros/tower_gripper_state` and opens the gripper at start
  if the file says closed: if it is in fact open, toggle it once by hand first. `tower_policy` neither reads nor writes
  that file and assumes the gripper is open.

Before the first run:

- Measure `gripper_length`, flange to fingertips (0.16 m on the lab Hand-E). Too short sends the fingers into the table.
- Measure the blocks, and compare their heights with `/tower/<color>/height`: the RealSense reads dark tops low. Set
  `<color>_top_offset`.
- For `tower_policy`, check `force_sign`: push the fingers up during a dry run, the logged `f` z must go positive.
- If IK fails near the table, check `obstacles.yaml` in the lab workspace: its gripper box reaches 18.5 cm below the
  flange.

## Build

In the lab workspace, which provides `/toggle_gripper` and `ur7e_utils`. The collision boxes and the camera TF of its
`planning` package are used if present.

```bash
ln -s ~/ur7e-block-tower/ros2/tower_ros ~/<workspace>/src/tower_ros
cd ~/<workspace> && colcon build --packages-select tower_ros && source install/setup.bash
CONFIG=$(ros2 pkg prefix tower_ros)/share/tower_ros/config
```

## Run the script

With the UR driver up, in two terminals:

```bash
ros2 launch tower_ros tower_bringup.launch.py                                          # camera, perception, MoveIt
ros2 run tower_ros tower --ros-args --params-file $CONFIG/tower.yaml -p dry_run:=true   # IK and log, nothing moves
ros2 run tower_ros tower --ros-args --params-file $CONFIG/tower.yaml                    # step mode
```

The arm's pose when the node starts is the start pose: each stage estimates from there, so all blocks must be in view.
`-p stages:=1` stops after black on green. In RViz: `/tower/blocks`, `/tower/block_points`, `/tower/target`.

After a stop, release the e-stop and press Enter: the node runs `reset_state`, opens the gripper if it was closed and
starts again from the start pose. A block already stacked is skipped.

Without step mode and faster:

```bash
ros2 run tower_ros tower --ros-args --params-file $CONFIG/tower.yaml --params-file $CONFIG/tower_fast.yaml
```

## Run the policy

The node needs numpy and this repository on the lab machine (`repo`; by default `~/ur7e-block-tower`, else
`~/ur-pen-signature`, its earlier name), not torch or MuJoCo. `runs/tower_v6/policy.npz` and `config.json` are committed;
for another residual run, export it first with `python scripts/export_policy.py <run>`.

```bash
ros2 run tower_ros tower_policy --ros-args --params-file $CONFIG/tower.yaml -p dry_run:=true
ros2 run tower_ros tower_policy --ros-args --params-file $CONFIG/tower.yaml
```

- The dry run calls IK at every step and assumes that the fingertips follow the command and land on the estimated top.
- Each stage takes a coarse estimate, two close-ups from 0.30 m, moves over the held block as in simulation, then runs
  the loop: script action plus the network's correction, one MoveIt IK point per period.
- To slow down, raise `time_scale`. `max_speed` and `max_yaw_rate` are backstops: a cap that binds changes the motion the
  policy sees.
- Keep the pendant slider at 100 %. When the arm lags, the node waits up to 3 s per period for it, then the tracking check
  stops it.
- The grasp is 25 mm above the block bottom (`grasp_raise`), against 15 mm in training. For a run trained with
  `palm_above_top`, the grasp already rises on tall blocks: check the sum of the two in a dry run.
- After an e-stop: `ros2 run ur7e_utils reset_state`, and start the node again.

## Code

| File | |
|---|---|
| [`config/tower.yaml`](config/tower.yaml) | every parameter of the three nodes, with its unit and meaning |
| [`geometry.py`](tower_ros/geometry.py) | tool and camera poses, block estimates from the cloud, contact test |
| [`script.py`](tower_ros/script.py) | the phases of the scripted stack, against a small `Robot` interface |
| [`policy.py`](tower_ros/policy.py) | simulation frame, observation, action, gripper model, the exported network |
| [`policy_stage.py`](tower_ros/policy_stage.py) | the control loop of one stage of the policy |
| [`messages.py`](tower_ros/messages.py) | ROS messages to and from the types above |
| `*_node.py` | parameters, topics, motion, stops |

Tests, without ROS:

```bash
python -m pytest ros2/tower_ros
```

They compare the policy's observation and action with the simulation step by step, and run both nodes on a fake arm
([`fake_ros.py`](test/fake_ros.py)) to check the full sequence, the stops and the dry run.
