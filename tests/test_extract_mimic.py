import gzip
import numpy as np
import pandas as pd
import extract_mimic as em


def _w(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_extract_builds_one_row_per_patient(tmp_path):
    hosp = tmp_path / "hosp"
    _w(hosp / "d_labitems.csv", pd.DataFrame({"itemid": [50912, 50813], "label": ["Creatinine", "Lactate"],
                                              "fluid": ["Blood", "Blood"], "category": ["Chemistry"] * 2}))
    _w(hosp / "patients.csv", pd.DataFrame({"subject_id": [1, 2, 3], "gender": ["F", "M", "M"],
                                            "anchor_age": [60, 91, 17], "anchor_year": [2150, 2150, 2150]}))
    _w(hosp / "labevents.csv", pd.DataFrame({
        "subject_id": [1, 1, 2, 3, 2], "itemid": [50912, 50912, 50912, 50912, 50813],
        "charttime": ["2152-03-01 10:00", "2151-01-01 08:00", "2150-05-05 12:00", "2150-01-01 00:00", "2150-05-05 12:00"],
        "valuenum": [1.5, 0.9, 2.0, 1.0, 3.0], "valueuom": ["mg/dL"] * 5}))
    _w(hosp / "omr.csv", pd.DataFrame({"subject_id": [1, 2], "chartdate": ["2151-02-01", "2150-05-01"],
                                       "result_name": ["Weight (Lbs)", "Weight (Lbs)"], "result_value": ["154.3", "176.4"]}))
    d = em.build(tmp_path)
    assert len(d) == 2                                   # patient 3 is a minor
    p1 = d[d.subject_id == 1].iloc[0]
    assert p1.scr == 0.9 and p1.age == 61 and p1.female       # first creatinine, age at that date
    assert abs(p1.weight - 70.0) < 0.1
    assert d[d.subject_id == 2].iloc[0].age == 90             # age cap
