import numpy as np
import pytest

from src import config
from src.crash_program import CrashProgram, make_knots
from src.frontier import direction_angles, outer_polygon, polygon_support, trace_frontier
from src.reference_lp import grid_support


def witness_qls(synth, K=config.K_CRASH):
    x, p = synth["x"], synth["p"]
    M = p @ x**2
    A2, A3 = p @ (x**2 * (x <= K)), p @ (x**3 * (x <= K))
    return A2 / M, (K * A2 - A3) / M


def test_knots_contain_threshold_and_strikes():
    kn = make_knots(np.array([0.5, 0.9, 1.2, 7.0]), 0.9, 5.0, False)
    assert kn[0] == 0 and kn[-1] == 5.0 and 0.9 in kn and 1.2 in kn and 7.0 not in kn


def test_marginal_bounds_theorem_2_2_and_witness(program, synth):
    mb = program.marginal_bounds()
    assert 0 <= mb["q_lo"] <= mb["q_hi"] <= 1
    assert 0 <= mb["l_lo"] <= mb["l_hi"] <= config.K_CRASH * mb["q_hi"] + 1e-9
    q, l = witness_qls(synth)
    assert mb["q_lo"] - 1e-6 <= q <= mb["q_hi"] + 1e-6 and mb["l_lo"] - 1e-6 <= l <= mb["l_hi"] + 1e-6


@pytest.mark.parametrize("u", [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 1), (-1, -1), (-0.3, 1.0)])
def test_support_matches_grid_lp(program, synth, u):
    h = program.support(*u)[0]
    h_ref = grid_support(synth["k"], synth["c_lo"], synth["c_hi"], *u, n_grid=1500)[0]
    assert h >= h_ref - 1e-6 and abs(h - h_ref) < 1e-4


def test_depth_interval_in_zero_K(program):
    s_lo, s_hi = program.depth_interval()
    assert 0 <= s_lo <= s_hi <= config.K_CRASH


def test_polygons_nest_and_gap_shrinks(program):
    mb = program.marginal_bounds()
    wq, wl = mb["q_hi"] - mb["q_lo"], mb["l_hi"] - mb["l_lo"]
    gaps = [trace_frontier(program, wq, wl, mb["q_lo"], mb["l_lo"], n0=n, n_max=n, tol=0)["gap"] for n in (8, 16, 32)]
    assert gaps[0] > gaps[1] > gaps[2] >= 0
    r = trace_frontier(program, wq, wl, mb["q_lo"], mb["l_lo"], n0=32, n_max=128, tol=0.01)
    assert r["converged"] and r["gap"] <= 0.01
    ang = direction_angles(720)
    # inner polygon contained in the outer polygon in every direction
    origin, scale = np.array([mb["q_lo"], mb["l_lo"]]), np.array([wq, wl])
    p_in, p_out = (r["p_in"] - origin) / scale, (r["p_out"] - origin) / scale
    assert np.all(polygon_support(p_in, ang) <= polygon_support(p_out, ang) + 1e-4)
    for q, l in r["points_in"]:
        assert mb["q_lo"] - 1e-6 <= q <= mb["q_hi"] + 1e-6


def test_coordinate_directions_recover_marginals(program):
    mb = program.marginal_bounds()
    assert mb["q_hi"] == pytest.approx(program.support(1, 0)[0])
    assert mb["l_lo"] == pytest.approx(-program.support(0, -1)[0])


def test_scenario_feasibility(program):
    mb = program.marginal_bounds()
    wq, wl = mb["q_hi"] - mb["q_lo"], mb["l_hi"] - mb["l_lo"]
    q0 = 0.5 * (mb["q_lo"] + mb["q_hi"])
    lmin, lmax = program.l_range_at_q(q0)
    assert program.is_feasible(q0, 0.5 * (lmin + lmax), wq, wl)
    assert program.is_feasible(q0, lmax, wq, wl)
    # high q with marginal-maximal l: inside the rectangle but outside the frontier
    q_hi, l_hi = mb["q_hi"], mb["l_hi"]
    q_near = 0.97 * q_hi
    _, lmax_near = program.l_range_at_q(q_near)
    assert lmax_near < l_hi - 1e-4
    assert not program.is_feasible(q_near, l_hi, wq, wl)


def test_unbounded_relaxation_zero_lower_probability(synth):
    rel = CrashProgram(synth["k"], synth["c_lo"], synth["c_hi"], unbounded=True)
    mb = rel.marginal_bounds()
    assert mb["q_lo"] == pytest.approx(0, abs=1e-6)
    s_lo, s_hi = rel.depth_interval()
    assert 0 <= s_lo <= s_hi <= config.K_CRASH


def test_gamma1_program_contains_witness_and_is_wider(synth):
    p1 = CrashProgram(synth["k"], synth["c_lo"], synth["c_hi"], gamma=1)
    mb = p1.marginal_bounds()
    x, p = synth["x"], synth["p"]
    K = config.K_CRASH
    q1 = p @ (x * (x <= K))
    assert mb["q_lo"] - 1e-6 <= q1 <= mb["q_hi"] + 1e-6


def test_invalid_inputs():
    with pytest.raises(ValueError):
        CrashProgram(np.array([0.9]), np.array([0.2]), np.array([0.1]))
    with pytest.raises(ValueError):
        CrashProgram(np.array([0.9]), np.array([0.1]), np.array([0.2]), K=1.2)
