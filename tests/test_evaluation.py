import pytest

from ur7e_tower.evaluation import summarize, wilson


def test_wilson_interval():
    assert wilson(0.5, 100) == pytest.approx((0.404, 0.596), abs=1e-3)
    assert wilson(1.0, 200) == pytest.approx((0.981, 1.0), abs=1e-3)


def test_summary_counts_the_second_block_after_a_first_success():
    towers = [{"built": True, "outcomes": ["success", "success"], "place_err": [0.001, 0.002], "height": 0.16},
              {"built": False, "outcomes": ["success", "timeout"], "place_err": [0.003], "height": 0.13},
              {"built": False, "outcomes": ["stop"], "place_err": [], "height": 0.05},
              {"built": False, "outcomes": ["stop"], "place_err": [], "height": 0.05}]
    out = summarize(towers)
    assert (out["full_tower"], out["stage0_success"], out["stage1_success"]) == (0.25, 0.5, 0.5)
    assert out["place_err_mm"] == [2.0, 2.0]
    assert out["failures"] == {"stage0:stop": 2, "stage1:timeout": 1}
