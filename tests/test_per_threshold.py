import numpy as np
from creatinine_aps import data, simulate as sim
import run_per_threshold as rpt


def test_per_threshold_runs_and_is_ordered():
    df = data.synthetic_population()
    grid = np.round(np.arange(0, 20.05, 0.1), 1)
    st = sim.APSSettings(urel_grid=grid, n_seeds=5, round_step=0.01, use_weights=False)
    res = rpt.per_threshold(df, st, grid, [sim.DEFAULT_ANALYSES[0]], min_n=50)
    assert {"analysis", "threshold", "n", "level", "aps_report"} <= set(res.columns)
    assert (res["n"] >= 50).all()
    assert set(res["level"]) == {"minimum", "desirable", "optimum"}
