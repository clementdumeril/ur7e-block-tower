# UR7e block tower

Reinforcement learning for stacking three blocks with a UR7e arm, in a MuJoCo replica of the lab cell and on the real arm.

![End-to-end SAC policy on six consecutive seeds with the measured lab blocks](media/tower_sac_measured.gif)

*End-to-end SAC policy, no script at run time, on six consecutive seeds (not picked): three towers built, one protective stop, two timeouts.*

The gripper places the black block on the green one, then the red block on the black one, from camera estimates with error and the wrist force. Three controllers share the environment:

- **Scripted stack**: pick, carry, and a slow touchdown that stops on the wrist force.
- **Residual PPO**: a learned correction added to the script's action.
- **End-to-end SAC**: one network from observation to arm and gripper commands. It learns from scripted episodes and a reverse curriculum, and runs without the script.

## Results

Full towers in simulation, 200 per cell, with camera error. Brackets: 95 % Wilson interval.

| | Measured lab blocks | Random block sizes | Model in this repository |
|---|---|---|---|
| Scripted stack | 100 % [98, 100] | 100 % [98, 100] | needs none |
| Residual PPO (`tower_v6`) | 97 % [94, 99] | not measured | yes, `runs/tower_v6` |
| End-to-end SAC (`tower_sac_41577803`) | 57.5 % [51, 64] | 68.5 % [62, 75] | no |

[docs/RESULTS.md](docs/RESULTS.md) has the protocol, the failures and the earlier numbers (83 % and 91.5 %, from an older simulator). [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) has what went wrong on the way.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/clementdumeril/ur7e-block-tower && cd ur7e-block-tower
pip install -e ".[dev,media]"
python scripts/fetch_assets.py   # UR5e model from MuJoCo Menagerie
python -m pytest
```

## Evaluate

```bash
python scripts/evaluate.py --policy runs/tower_v6 --episodes 200                   # 97 %
python scripts/evaluate.py --scripted --episodes 200                               # 100 %
python scripts/evaluate.py --policy runs/tower_v6 --episodes 3 --video runs/tower.mp4
```

A policy runs in the environment saved in its own `config.json`. `--blocks random` draws new block sizes for every tower.

## Train

```bash
# residual PPO: 500k steps on block sizes estimated from a photo, then 500k on the measured ones
python scripts/train_ppo.py --config configs/residual_photo.yaml --out runs/tower_v5
python scripts/train_ppo.py --config configs/residual_measured.yaml --out runs/tower_v6_new

# end-to-end SAC: 32 cores, about 4.5 h to the best checkpoint
python scripts/train_sac.py --config configs/sac.yaml --out runs/tower_sac
python scripts/evaluate.py --policy runs/tower_sac/best --episodes 200
```

The SAC weights are not in the repository, so its row needs this training run first. `tower_v5` and `tower_v6` were trained on an earlier version of the simulator, so a new run will not give the same weights or rates. On a Slurm cluster, use [`scripts/slurm/train.sbatch`](scripts/slurm/train.sbatch).

## Real robot

[`ros2/tower_ros`](ros2/tower_ros) has the block perception (wrist RealSense), the scripted stack and the residual policy for the UR7e, with MoveIt IK and stops on contact force and tracking error. The policy runs from its numpy export, without PyTorch on the robot computer. Read the [safety notes](ros2/tower_ros/README.md#safety) first.

## Code

| Path | |
|---|---|
| [`ur7e_tower/tower_env.py`](ur7e_tower/tower_env.py) | Gymnasium environment: observation, action, reward, protective stop |
| [`ur7e_tower/scripted_stack.py`](ur7e_tower/scripted_stack.py), [`residual.py`](ur7e_tower/residual.py) | the script, and the environment where PPO corrects it |
| [`ur7e_tower/demo_sac.py`](ur7e_tower/demo_sac.py), [`curriculum.py`](ur7e_tower/curriculum.py) | SAC with demonstrations, start-state curriculum |
| [`ur7e_tower/checkpoints.py`](ur7e_tower/checkpoints.py), [`evaluation.py`](ur7e_tower/evaluation.py) | loading a run with its environment, success metrics |
| [`scripts/`](scripts), [`configs/`](configs) | training, evaluation, export, GIFs; one config per published run |
| [`ros2/tower_ros/`](ros2/tower_ros) | ROS 2 package for the real arm |
| [`ur7e_tower/pen/`](ur7e_tower/pen), [`scripts/pen/`](scripts/pen) | the earlier task, grasping a pen and signing: [docs/REPRODUCING.md](docs/REPRODUCING.md) |

## Limitations

- The script builds every simulated tower, so neither policy improves on it.
- There is no real-arm success rate yet. The scripted stack has placed black on green, the residual policy has reached the black block, and the SAC policy has not run on the arm. The ROS package was reorganized after those runs and has since only run against a fake arm in the tests.
- The residual policy depends on a grasp height set after its training: with the original one it builds [43.5 %](docs/RESULTS.md#success-rates) of the towers.
- Each policy comes from one training seed. The intervals cover the evaluation episodes only.
- The simulated arm is a UR5e, which has the kinematics of the UR7e.

## Citation

```bibtex
@software{dumeril_ur7e_block_tower,
  author = {Dumeril, Cl{\'e}ment},
  title  = {ur7e-block-tower: reinforcement learning for block stacking on a UR7e},
  year   = {2026},
  url    = {https://github.com/clementdumeril/ur7e-block-tower}
}
```

MIT license. Built on [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (UR5e model, BSD-3), [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). The cell follows the UR7e cell of UC Berkeley's EECS 106A lab.
