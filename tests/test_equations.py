import numpy as np
import pytest

from creatinine_aps import equations as eq


def test_cockcroft_gault_textbook():
    # 70-year-old man, 70 kg, Scr 1.0 mg/dL -> (140-70)*70/72 = 68.06 mL/min
    assert eq.cockcroft_gault(1.0, 70, 70, False) == pytest.approx(68.06, abs=0.01)
    assert eq.cockcroft_gault(1.0, 70, 70, True) == pytest.approx(68.06 * 0.85, abs=0.01)


def test_ckd_epi_2021_reference_points():
    # Hand-calculated from the published equation (Inker 2021)
    # male, 50 y, Scr 1.0: 142 * (1/0.9)^-1.2 * 0.9938^50
    expected_m = 142 * (1 / 0.9) ** -1.2 * 0.9938 ** 50
    assert eq.ckd_epi_2021(1.0, 50, False) == pytest.approx(expected_m)
    assert expected_m == pytest.approx(91.7, abs=0.1)
    # female, 60 y, Scr 0.6 (below kappa): 142 * (0.6/0.7)^-0.241 * 0.9938^60 * 1.012
    expected_f = 142 * (0.6 / 0.7) ** -0.241 * 0.9938 ** 60 * 1.012
    assert eq.ckd_epi_2021(0.6, 60, True) == pytest.approx(expected_f)


def test_ckd_epi_continuous_at_kappa():
    lo = eq.ckd_epi_2021(0.8999999, 50, False)
    hi = eq.ckd_epi_2021(0.9000001, 50, False)
    assert lo == pytest.approx(hi, rel=1e-5)


def test_ekfc_reference_points():
    # male 50 y, Scr 1.0 mg/dL, Q = 0.90 -> 107.3 * (1/0.9)^-1.132 * 0.99^10
    expected = 107.3 * (1.0 / 0.9) ** -1.132 * 0.99 ** 10
    assert eq.ekfc(1.0, 50, False) == pytest.approx(expected)
    # female 30 y, Scr 0.5 (below Q=0.7), no age term
    expected_f = 107.3 * (0.5 / 0.7) ** -0.322
    assert eq.ekfc(0.5, 30, True) == pytest.approx(expected_f)


def test_ekfc_q_continuity_at_25():
    # The paediatric polynomial should meet the adult Q (80 / 62 umol/L) at 25 y
    q_m = eq.ekfc_q(24.999, False) * eq.UMOL_PER_MGDL
    q_f = eq.ekfc_q(24.999, True) * eq.UMOL_PER_MGDL
    assert q_m == pytest.approx(80, abs=1.5)
    assert q_f == pytest.approx(62, abs=1.5)


def test_vectorised_and_monotone():
    scr = np.linspace(0.4, 8.0, 200)
    for name in ("CKD-EPI 2021", "EKFC"):
        g = eq.compute(name, scr, np.full(200, 65), np.zeros(200, bool))
        assert np.all(np.diff(g) < 0)
    g = eq.compute("CG", scr, np.full(200, 65), np.zeros(200, bool), weight=np.full(200, 70))
    assert np.all(np.diff(g) < 0)
