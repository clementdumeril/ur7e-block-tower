# Results

Back to the [README](../README.md). How the policies got there: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## Protocol

- Task: black block on the green one, then red on black, chained without resetting the physics. The green block is as wide as the 50 mm Hand-E stroke, so it stays in place as the base.
- A placement counts when the block is within 8 mm and 10 deg of the target, released, and the gripper has backed up. The second block is only tried after a first success. Both checks use the true poses.
- Half of the episodes start over the block to pick, half over the tower.
- The camera is simulated as noise, no image is rendered: each estimate is the true block pose plus a Gaussian error, 3 mm and 4 deg, then 1 mm and 1.5 deg once the gripper is above the block (the wrist close-up). The error is drawn once per block and placement. In 30 % of the episodes the action arrives one step late.
- An episode also ends on a protective stop (25 N), a block toppled, knocked or dropped, or after 160 steps (8 s) per block.
- 200 towers on seeds 10000 to 10199. Policies are deterministic. Brackets are 95 % Wilson intervals over these towers. Each policy comes from one training seed.
- The lab blocks (width x height, mm): green 50 x 50, black 40 x 80, red 35 x 30. The first estimates, from a photo: 50 x 50, 40 x 50, 35 x 40.

Observation, action and reward are documented in [`TowerEnv`](../ur7e_tower/tower_env.py).

## Success rates

Commit `a294ae3`, December 2026. `residual_random.json` was added on a later commit with the same simulator. One JSON file per row, in [`results/tower/`](../results/tower), written by the command.

| Policy | Blocks | Full tower | First block | Second block | Placement error, first / second |
|---|---|---|---|---|---|
| Scripted stack | measured | [100 %](../results/tower/script_measured.json) [98, 100] | 100 % | 100 % | 1.4 / 1.6 mm |
| Scripted stack | random | [100 %](../results/tower/script_random.json) [98, 100] | 100 % | 100 % | 1.5 / 1.6 mm |
| Residual PPO, `tower_v6` | measured | [97 %](../results/tower/residual_measured.json) [94, 99] | 99 % | 98.0 % | 1.8 / 2.4 mm |
| Residual PPO, `tower_v6` | random | [45 %](../results/tower/residual_random.json) [38, 52] | 66 % | 68.2 % | 1.7 / 2.2 mm |
| End-to-end SAC, `tower_sac` | measured | [57.5 %](../results/tower/sac_measured.json) [51, 64] | 60.5 % | 95.0 % | 3.1 / 2.2 mm |
| End-to-end SAC, `tower_sac` | random | [68.5 %](../results/tower/sac_random.json) [62, 75] | 76 % | 90.1 % | 2.7 / 2.7 mm |

```bash
python scripts/evaluate.py --scripted --blocks measured --episodes 200 --out script_measured.json
python scripts/evaluate.py --policy runs/tower_v6 --blocks measured --episodes 200 --out residual_measured.json
python scripts/evaluate.py --policy runs/tower_sac/best --blocks random --episodes 200 --out sac_random.json
```

- All 6 failures of the residual policy on the measured blocks are timeouts. On random sizes, which it was not trained on, 109 of its 110 failures are.
- 79 of the 85 failures of the SAC policy on the measured blocks are on the first block: 40 protective stops, 29 timeouts, 9 toppled, 1 knocked.
- `tower_v6` is evaluated with the observations it was trained on, but with today's higher grasp on the black block, which came after its training ([`checkpoints.py`](../ur7e_tower/checkpoints.py)). With the lower grasp it was trained on (add `"palm_above_top": null` to `env` in a copy of its `config.json`), it builds [43.5 %](../results/tower/residual_measured_low_grasp.json) [37, 50] in the current simulator: 99 timeouts and 14 stops, all on the first block. I have not found why.

### What the wrist close-up brings

Block sizes from the photo:

| Policy | Full tower | First block | Second block | Placement error, first / second |
|---|---|---|---|---|
| Scripted stack | [100 %](../results/tower/script_photo.json) [98, 100] | 100 % | 100 % | 1.5 / 1.5 mm |
| Scripted stack, first estimate only (`--no-wrist`) | [59.5 %](../results/tower/script_photo_nowrist.json) [53, 66] | 72.5 % | 82.1 % | 4.1 / 4.0 mm |
| Scripted stack, exact poses (`--noiseless`) | [100 %](../results/tower/script_photo_exact.json) [98, 100] | 100 % | 100 % | 0.2 / 0.2 mm |
| Residual PPO, `tower_v5` | [97 %](../results/tower/residual_photo.json) [94, 99] | 98.5 % | 98.5 % | 1.7 / 2.2 mm |

Without the close-up, the script fails on a camera error it cannot see.

### Which models are available

| Run | Training | In the repository |
|---|---|---|
| `tower_v5` | PPO residual, 500k steps, photo sizes, with fingers 2 cm longer than now ([config](../configs/residual_photo.yaml)) | no |
| `tower_v6` | `tower_v5`, then 500k steps on the measured blocks ([config](../configs/residual_measured.yaml)) | `runs/tower_v6/policy.npz` (numpy) and `config.json` |
| `tower_sac` (cluster job 41577803) | SAC, 32 cores, 13 h, 8.9M steps; best checkpoint at 3M steps, after 4.4 h ([config](../configs/sac.yaml)) | no |

## Earlier numbers

The rates published in November 2026 for the script and the residual policy (commit `bdaaa19`, files in [`results/2026-11/`](../results/2026-11)) are lower:

| | November | Now |
|---|---|---|
| Scripted stack, measured blocks | [91.5 %](../results/2026-11/tower_scripted_measured.json) | 100 % |
| Residual PPO `tower_v6`, measured blocks | [83 %](../results/2026-11/tower_residual_measured.json) | 97 % |
| Scripted stack, photo sizes | [93 %](../results/2026-11/tower_scripted_noisy.json) | 100 % |
| Residual PPO `tower_v5`, photo sizes | [78 %](../results/2026-11/tower_residual_noisy.json) | 97 % |
| Scripted stack, photo sizes, first estimate only | [52 %](../results/2026-11/tower_scripted_nowrist.json) | 59.5 % |
| Scripted stack, photo sizes, exact poses | [98.5 %](../results/2026-11/tower_scripted_noiseless.json) | 100 % |

The policies are the same; the simulator changed:

- Contact constants are recomputed after the block masses are drawn (`bcb4efc`). Before, heavy blocks could make a grasp diverge, and the jump in block speed counted as a protective stop. The speed of the held block no longer triggers it.
- Blocks taller than the fingers are grasped higher, so the palm clears their top (`5640c2a`). This only changes the 80 mm black block.
- Half the episodes start over the tower instead of over the block to pick (`a4e8b4a`).

I did not measure these three changes separately.

## End-to-end SAC

The residual policy needs the script at run time. This one does not: 29 observations (TCP pose, block estimates relative to the TCP, wrist force, gripper, previous action, which block is being placed, and a flag set once the gripper has closed on it), no script phase and no clock. The gripper command is open or closed, with hysteresis.

- SAC is off-policy, so 2000 scripted episodes are reused: they fill half of every batch (RLPD, Ball et al. 2023), with a cloning term on that half (TD3+BC, Fujimoto and Gu 2021). The actor starts as a copy of the script.
- Episodes start partway through the task, from states saved along scripted runs. The start moves one phase earlier when the deterministic policy succeeds from every start in use (Florensa et al. 2017).
- The entropy is left out of the critic's target (SAC-Lite, Yu et al. 2022).

Success drops late in training, so the run keeps the checkpoint with the most towers over three checks, on episodes separate from the evaluation. 100 towers each, the first 100 of the seeds above ([`tower_sac_lite_eval.json`](../results/2026-11/tower_sac_lite_eval.json)):

| `tower_sac` | Measured blocks | First block | Random blocks | First block |
|---|---|---|---|---|
| Best checkpoint, 3M steps | 60 % [50, 69] | 62 % | 71 % [61, 79] | 78 % |
| Final model, 8.9M steps | 10 % [6, 17] | 61 % | 30 % [22, 40] | 67 % |

Six consecutive seeds, not picked ([`render_gif.py`](../scripts/render_gif.py)): SAC on the measured blocks (3 of 6), the script on the same seeds (6 of 6), SAC on random sizes (4 of 6).

![SAC, measured blocks](../media/tower_sac_measured.gif)

![Scripted stack, measured blocks](../media/tower_script_measured.gif)

![SAC, random block sizes](../media/tower_sac_random.gif)

## Real arm

Run notes only; no success rate is measured yet.

- The scripted stack placed black on green on its first run in step mode, stopping at 3.1 N on contact.
- The first runs of the residual policy reached the black block. One stopped at 74 N, when the top of the 80 mm block met the palm of the gripper. The grasp is now 10 mm higher on the arm (`grasp_raise`).
