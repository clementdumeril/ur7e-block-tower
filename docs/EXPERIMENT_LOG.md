# Experiment log

Back to the [README](../README.md). Final numbers: [RESULTS.md](RESULTS.md). Rates here are from the simulator of the time, so they do not compare with each other or with the final table. Unless a file is linked, they come from run logs that are not in the repository.

## Residual PPO, 1 to 3 November 2026

| Change | Outcome |
|---|---|
| Script and PPO correction, first camera estimate only | Script 39 %, best of four PPO runs 19.5 %. Most failures came from a camera error the policy cannot see |
| Wrist close-up before each descent, slower touchdown | Script [93 %](../results/2026-11/tower_scripted_noisy.json), PPO (`tower_v5`) [78 %](../results/2026-11/tower_residual_noisy.json) on the photo sizes |
| Blocks measured in the lab, 500k more steps | Script [91.5 %](../results/2026-11/tower_scripted_measured.json), PPO (`tower_v6`) [83 %](../results/2026-11/tower_residual_measured.json) |

Lessons:

- Paid per step, holding the block was worth more than trying to place it. Paying progress as a potential difference stopped the drift.
- An initial exploration std of 0.3 took the script from 50 % to 20 % of placements. The tower starts at 0.1.
- A released block dropping 2 mm spiked the contact force past the protective stop. The held block now counts only while a finger touches it.
- At full speed the arm lagged the command by 9 mm and landed hard. The touchdown starts at 6 cm/s and ends at 1 cm/s.
- The 1 kg gripper accelerating shows on the wrist force as much as a block touching down. The touchdown check only runs over the last 12 mm, at constant speed.

## End-to-end PPO, 5 to 8 November 2026

From the plain reset, PPO never finds a placement, so it has no success to learn from. The start-state curriculum ([`curriculum.py`](../ur7e_tower/curriculum.py)) fixed that for the end of the task only. First run, 26M steps in 11 h, 50 episodes from each start phase:

| Start phase | 7 back up | 6 open | 5 touchdown | 4 over the tower | 3 lift | 0-2 grasp |
|---|---|---|---|---|---|---|
| Success | 90 % | 76 % | 74 % | 6 % | 0 % | 0 % |

- With a discount of 0.98 and a free timeout, hovering until the time limit paid as much as trying a grasp. The discount is now 0.995 and a timeout costs 3.
- With a graded finger speed, exploration gave weak grips that slipped, and PPO learned that closing fails. The gripper is now open or closed.
- With both changes, PPO learned the grasp phases to about 50 %, then lost them while its action std fell to 0.07. SAC keeps its entropy at a target, and its buffer keeps the grasp episodes.
- Replaying the script at every reset held 32 environments at 43 steps/s, against about 1300 with saved states.

Two simulator bugs were fixed on 8 November, after these runs. MuJoCo derives the contact softness from the masses at compile time, and it was not updated after the masses were drawn: 22 of 100 noisy grasps diverged. The protective stop also triggered on the speed of the held block, so those divergences counted as failures of the policy.

## End-to-end SAC, 8 to 20 November 2026

| Run | What happened | Change |
|---|---|---|
| SAC-1 | Demonstrations in the buffer only: from 1M to 2M steps, starts at the grasp went from 27/40 to 1/40 | Actor starts as a copy of the script; cloning term during training |
| SAC-2 | It closed the gripper on the clock, not on the block | No elapsed time in the observation |
| SAC-2 | It placed the first block 79 % of the time and the second 1 %, having only seen the second start on a tower built by the reset | The second block often follows the policy's own first one |
| SAC-3 | From the descent onto the tower, sampled actions placed 30/30 and the mean action 2/30: the mean kept the gripper closed | Gripper std capped, gripper left out of the cloning term |
| SAC-4 | Open over the tower looks the same before and after a placement: it closed on nothing, flew to the tower and hovered | Flag set once the gripper has closed on the block |
| SAC-5 | 0 to 7.5 % full towers: it had never started over the tower, where its own first placement ends | Half the episodes start there |
| SAC-6 | [50 % at 4M steps, 9 % at 7M](../results/2026-11/tower_sac_eval.json) on random blocks: the 3M replay buffer had wrapped and the critic loss doubled. On the measured blocks, the palm pressed the 80 mm block into the table | Buffer of 12M, best checkpoint kept, higher grasp on tall blocks |
| SAC-7 | Best checkpoint 36 % measured, 43 % random. The final model stopped on 100 and 97 of 100 first blocks: the entropy term cost 4 to 7 over the critic's horizon, more than the 3 of a protective stop, so stopping early looked cheap | No entropy in the critic's target |
| SAC-8 | [60 % measured, 71 % random](../results/2026-11/tower_sac_lite_eval.json) at 3M steps; 10 % and 30 % at the end | None: this is the published policy |

The late drop is still there. In the last run it came while the entropy coefficient rose from 0.005 to 0.018. The cause is open.

Tried and left off by default: cloning only where the critic prefers the script (`--q-filter`), and maximizing Q at the mean action as well (`--det`), which broke every phase within 60k steps.

## World model, not evaluated

[`world_model.py`](../scripts/world_model.py) plans with the cross-entropy method in a learned model instead of training a policy. It has only had short test runs, so there is no result to report.

## Pen task, 1 November 2026

[PEN_TASK.md](PEN_TASK.md#what-the-simulation-taught-me).
