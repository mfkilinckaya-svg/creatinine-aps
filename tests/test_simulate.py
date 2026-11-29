import numpy as np
import pandas as pd
import pytest

from creatinine_aps import data, simulate as sim


@pytest.fixture(scope="module")
def pop():
    return data.synthetic_population(3000, seed=3)


def test_zero_uncertainty_gives_full_agreement(pop):
    s = sim.APSSettings(urel_grid=np.array([0.0]), n_seeds=2)
    for a in sim.DEFAULT_ANALYSES:
        c = sim.agreement_curves(pop, a, s)
        assert np.allclose(c["overall"], 1.0)


def test_agreement_decreases_with_uncertainty(pop):
    s = sim.APSSettings(urel_grid=np.array([0.0, 2.0, 5.0, 10.0]), n_seeds=4)
    c = sim.agreement_curves(pop, sim.DEFAULT_ANALYSES[0], s)["overall"].mean(axis=0)
    assert np.all(np.diff(c) < 0)


def test_aps_from_curve_first_crossing():
    grid = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    curve = np.array([1.0, 0.97, 0.96, 0.94, 0.96])   # non-monotone after crossing
    assert sim.aps_from_curve(curve, grid, 0.95) == 0.2


def test_categorise_boundary_goes_up():
    assert list(sim.categorise(np.array([29.99, 30.0, 49.9, 50.0]), (30, 50))) == [0, 1, 1, 2]


def test_profile_interpolation_constant_outside_range():
    p = sim.MethodProfile("x", np.array([40.0, 100.0]), np.array([10.0, 0.0]), np.array([4.0, 2.0]))
    b, c = p.at(np.array([10.0 / 88.4, 40.0 / 88.4, 1000.0 / 88.4]))
    assert b[0] == pytest.approx(0.10) and b[1] == pytest.approx(0.10) and b[2] == pytest.approx(0.0)
    assert c[2] == pytest.approx(0.02)


def test_pre_idms_inverts_selvin():
    std = np.array([0.8, 1.0, 2.0])
    old = sim.pre_idms_creatinine(std)
    assert np.allclose(-0.184 + 0.960 * old, std)
    assert np.all(old > std)          # Jaffe-era values were higher


def test_conditional_curve_half_at_threshold_without_bias():
    c = sim.conditional_curve("CG", 30, 80, True, 60, lambda s: np.zeros_like(s),
                              lambda s: np.full_like(s, 0.05), rel_range=(0.999, 1.001), n=3)
    assert c["p_misclass"].iloc[1] == pytest.approx(0.5, abs=0.02)


def test_censored_aps_flagged():
    grid = np.array([0.0, 0.1, 0.2])
    curves = {"overall": np.ones((40, 3))}
    s = sim.summarise_aps(curves, grid)
    assert s["censored"].all() and (s["aps_report"] == ">0.2").all()


def test_knhanes_loader_maps_columns(tmp_path, monkeypatch):
    import pandas as pd
    from creatinine_aps import data
    fake = pd.DataFrame({"HE_crea": [0.8, 1.2, 0.9, 0.6], "age": [40, 70, 15, 30], "sex": [1, 2, 2, 2],
                         "HE_wt": [70, 55, 50, 60], "wt_itvex": [100.0, 200.0, 50.0, 80.0],
                         "HE_prg": [8, 0, 8, 1]})
    (tmp_path / "hn18_all.sas7bdat").write_bytes(b"x")
    monkeypatch.setattr(data, "_read_sas", lambda path, cols: fake[cols].copy())
    d = data.load_knhanes(tmp_path)
    assert len(d) == 2 and list(d["female"]) == [False, True] and d["year"].iloc[0] == 2018


def test_agreement_metrics_empty_class_keeps_shape():
    import numpy as np
    from creatinine_aps import simulate as sim
    cat_true = np.array([1, 1, 1])               # nobody below cut 0
    cat_sim = np.ones((4, 3), int)               # 4 grid points
    m = sim.agreement_metrics(cat_true, cat_sim, [30.0])
    assert np.asarray(m["sens_30"]).shape == np.asarray(m["agree_30"]).shape == (4,)
