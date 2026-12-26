# Pen task: grasp and signature

The first task of this repository, in the same cell. Back to the [README](../README.md). Lessons from the simulation: [SIMULATION_NOTES.md](SIMULATION_NOTES.md).

## Environment and action

The environment randomizes the pen (12 to 16 cm long, 7 to 12 mm wide, 6 to 25 g, friction) and its support (a post, a two-post bridge or a lying bottle). The controller gets a pen pose estimate with camera-like error: 3 mm, 4°, 0.5 mm on the size, and a one-step lag in 30 % of episodes ([`config.py`](../ur7e_tower/config.py)).

The scripted grasp ([`scripted.py`](../ur7e_tower/pen/scripted.py)) approaches, descends, closes and lifts on that estimate. The residual policy ([`residual.py`](../ur7e_tower/residual.py)) sees a 30-dimensional observation and outputs a correction that is scaled by 0.5 and added to the scripted action; the gripper part of the correction is not scaled. The action is a TCP displacement (at most 15 mm and 0.15 rad per step) and a gripper command, turned into 6 joint targets by damped least-squares IK at 20 Hz, like `servoL` ([`ik.py`](../ur7e_tower/ik.py)). MuJoCo steps at 2 ms; an episode lasts at most 160 steps (8 s). A success is the pen lifted 8 cm with its tip on the side away from the wrist camera.

After a successful lift, [`draw.py`](../ur7e_tower/pen/draw.py) turns the pen tip-down and traces the strokes at 3 cm/s with an admittance loop on the pen force (1.5 N target), and writes the ink points to `results/signature.json`.

## How I checked it

- The baseline gets the same pose estimate as the policy, and its P gain was halved after it oscillated under the one-step lag, so RL is compared with a working grasp ([notes](SIMULATION_NOTES.md)).
- A protective stop (25 N) ends the episode when the gripper or the pen presses on the table or a support, as on the real arm ([`config.py`](../ur7e_tower/config.py)).
- Unit tests ([`test_pen.py`](../tests/test_pen.py), [`test_ik.py`](../tests/test_ik.py)): IK reaches the workspace to 1 mm and 0.5°, the pen rests on its support, the step API, and the scripted grasp lifts at least 16 of 20 pens with the exact pose.
- Under camera error, the intervals of the script and the policy do not overlap overall and on the post. On the bottle and the bridge they do, so no gain is established there with these sample sizes.
- The two rows of the [success table](../results/success_table.md) are not from the same gripper model: the policy was evaluated with fingertips 18 cm below the flange, the script again at 16 cm, as measured in the lab. At 18 cm the script had 74 % under camera error and 99 % with the exact pose (release [v0.1.0](https://github.com/clementdumeril/ur7e-block-tower/releases/tag/v0.1.0)).
- The published signature (0.11 mm mean error, [`signature.json`](../results/signature.json)) is also from the 18 cm model.

![Three random scenes: two posts and a two-post bridge](../results/preview.png)

![Grasp close-ups on the lying bottle and a post](../results/stop_cases.png)

## Commands

```bash
python scripts/pen/evaluate.py --scripted --episodes 300 --out results/scripted_noisy.json          # success 0.737
python scripts/pen/evaluate.py --scripted --episodes 200 --noiseless --out results/scripted_noiseless.json
python scripts/train_ppo.py --task pen --residual --timesteps 4000000 --out runs/residual
python scripts/pen/evaluate.py --policy runs/residual --episodes 300 --out results/residual_noisy.json
python scripts/pen/capture_signature.py --out examples/my_signature.json                           # sign with the mouse
python scripts/pen/draw_signature.py --policy runs/residual --video results/signature.mp4
```

`draw_signature.py` uses `examples/signature_demo.json` by default. These commands overwrite the files in `results/`; change `--out` to keep them. Training writes `config.json`, checkpoints and `vecnormalize.pkl` to `--out`.

| Output | Command |
|---|---|
| `results/{scripted,residual}_{noisy,noiseless}.json` | the `pen/evaluate.py` lines above (seeds 10000 and up) |
| `results/success_table.md` | `python scripts/success_table.py` |
| `results/signature.json`, `results/signature.png` | the `draw_signature.py` line above |
| `results/preview.png`, `results/signature_frames.png`, `results/stop_cases.png` | MuJoCo renders; no script in the repository yet |
| `docs/figures/overview.png` | hand-written `overview.svg` from crops of `results/` images, rendered at 2x with headless Chrome |

The trained policy is not in the repository. It is attached to release [v0.1.0](https://github.com/clementdumeril/ur7e-block-tower/releases/tag/v0.1.0).
