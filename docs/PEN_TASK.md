# Pen task: grasp and signature

The first task of this repository, in the same cell. Back to the [README](../README.md).

![Pen task: random scene, scripted grasp plus PPO correction, signature](figures/overview.png)

*Rates and errors in the figure are from the first gripper model (fingertips 18 cm below the flange).*

## Environment and action

The environment randomizes the pen (12 to 16 cm long, 7 to 12 mm wide, 6 to 25 g, friction) and its support (a post, a two-post bridge or a lying bottle). The controller gets a pen pose estimate with camera-like error: 3 mm, 4°, 0.5 mm on the size, and a one-step lag in 30 % of episodes ([`config.py`](../ur7e_tower/config.py)).

The scripted grasp ([`scripted.py`](../ur7e_tower/pen/scripted.py)) approaches, descends, closes and lifts on that estimate. The residual policy ([`residual.py`](../ur7e_tower/residual.py)) sees a 30-dimensional observation and outputs a correction that is scaled by 0.5 and added to the scripted action; the gripper part of the correction is not scaled. The action is a TCP displacement (at most 15 mm and 0.15 rad per step) and a gripper command, turned into 6 joint targets by damped least-squares IK at 20 Hz, like `servoL` ([`ik.py`](../ur7e_tower/ik.py)). MuJoCo steps at 2 ms; an episode lasts at most 160 steps (8 s). A success is the pen lifted 8 cm with its tip on the side away from the wrist camera.

After a successful lift, [`draw.py`](../ur7e_tower/pen/draw.py) turns the pen tip-down and traces the strokes at 3 cm/s with an admittance loop on the pen force (1.5 N target), and writes the ink points to `results/pen/signature.json`.

## How I checked it

- The baseline gets the same pose estimate as the policy, and its P gain was halved after it oscillated under the one-step lag, so RL is compared with a working grasp ([notes](#what-the-simulation-taught-me)).
- A protective stop (25 N) ends the episode when the gripper or the pen presses on the table or a support, as on the real arm ([`config.py`](../ur7e_tower/config.py)).
- Unit tests ([`test_pen.py`](../tests/test_pen.py), [`test_ik.py`](../tests/test_ik.py)): IK reaches the workspace to 1 mm and 0.5°, the pen rests on its support, the step API, and the scripted grasp lifts at least 16 of 20 pens with the exact pose.
- Under camera error, the intervals of the script and the policy do not overlap overall and on the post. On the bottle and the bridge they do, so no gain is established there with these sample sizes.
- The two rows of the [success table](../results/pen/success_table.md) are not from the same gripper model: the policy was evaluated with fingertips 18 cm below the flange, the script again at 16 cm, as measured in the lab. At 18 cm the script had 74 % under camera error and 99 % with the exact pose (release [v0.1.0](https://github.com/clementdumeril/ur7e-block-tower/releases/tag/v0.1.0)).
- The published signature (0.11 mm mean error, [`signature.json`](../results/pen/signature.json)) is also from the 18 cm model.

![Three random scenes: two posts and a two-post bridge](../results/pen/preview.png)

![Grasp close-ups on the lying bottle and a post](../results/pen/stop_cases.png)

## Commands

```bash
python scripts/pen/evaluate.py --scripted --episodes 300 --out results/pen/scripted_noisy.json          # success 0.737
python scripts/pen/evaluate.py --scripted --episodes 200 --noiseless --out results/pen/scripted_noiseless.json
python scripts/train_ppo.py --task pen --residual --timesteps 4000000 --out runs/residual
python scripts/pen/evaluate.py --policy runs/residual --episodes 300 --out results/pen/residual_noisy.json
python scripts/pen/capture_signature.py --out examples/my_signature.json                           # sign with the mouse
python scripts/pen/draw_signature.py --policy runs/residual --video results/pen/signature.mp4
```

`draw_signature.py` uses `examples/signature_demo.json` by default. These commands overwrite the files in `results/pen/`; change `--out` to keep them. Training writes `config.json`, checkpoints and `vecnormalize.pkl` to `--out`.

| Output | Command |
|---|---|
| `results/pen/{scripted,residual}_{noisy,noiseless}.json` | the `pen/evaluate.py` lines above (seeds 10000 and up) |
| `results/pen/success_table.md` | `python scripts/success_table.py` |
| `results/pen/signature.json`, `results/pen/signature.png` | the `draw_signature.py` line above |
| `results/pen/preview.png`, `results/pen/signature_frames.png`, `results/pen/stop_cases.png` | MuJoCo renders; no script in the repository yet |

The trained policy is not in the repository. It is attached to release [v0.1.0](https://github.com/clementdumeril/ur7e-block-tower/releases/tag/v0.1.0).

## What the simulation taught me

The before/after rates below come from evaluation runs that are not in the repository.

- MuJoCo contacts are stiff in proportion to the object's mass: a 10 g pen squeezed at 40 N sinks millimeters into the pads. The grasp uses 8 to 20 N; the drawing phase squeezes at 40 N with noslip iterations, or the pen creeps about 0.8 mm per stroke.
- Without rolling and torsional friction on the pads, a pen grasped off its center of mass pivots in the fingers as it lifts. Soft pads resist that rotation; modeling it took the scripted grasp under camera error from 60 % to 74 %.
- A scripted P controller with full gain oscillates when the arm answers one period late, and never reaches its tolerance: halving the gain took the baseline from 36 % to 60 %. A fair baseline matters before claiming that RL beats it.
- My first reward paid +25 for a success that ended the episode, while hovering next to the pen earned about 1.5 per step until the time limit. PPO from scratch (8M steps) learned to hover with the gripper open, and a residual policy started at 47 % and unlearned the grasp down to 1 %. Paying the best per-step reward for every step left after a success fixed it (`SUCCESS_PER_STEP` in [`env.py`](../ur7e_tower/pen/env.py)).
- Cylinder-box contacts misbehave when a pad pinches the rim; the pen is a capsule.
- With the gripper pointing away from the base, the forearm hits the table while drawing; pointing it back at the base keeps every paper position reachable ([`draw.py`](../ur7e_tower/pen/draw.py)).
- The wrist camera sits on one side of the gripper: the pen must be grasped with its tip on the other side, or the mount reaches the paper before the pen.
