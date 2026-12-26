import numpy as np

from ur7e_tower.ik import Q_SEED, DiffIK, down_rotation


def test_ik_reaches_the_workspace(env):
    """Within 1 mm and 0.5 deg."""
    ik = DiffIK(env.model)
    rng = np.random.default_rng(0)
    for _ in range(20):
        pos = rng.uniform((0.35, -0.2, 0.05), (0.65, 0.2, 0.35))
        yaw = rng.uniform(-np.pi, np.pi)
        q = ik.solve(Q_SEED, pos, down_rotation(yaw), iters=200, tol=1e-8)
        p, r = ik.fk(q)
        assert np.linalg.norm(p - pos) < 1e-3
        assert np.degrees(np.arccos(np.clip((np.trace(r.T @ down_rotation(yaw)) - 1) / 2, -1, 1))) < 0.5
