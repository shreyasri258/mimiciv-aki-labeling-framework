import pandas as pd, pytest
import numpy as np
from kdigo_pipeline import (compute_measurement_gaps, generate_urine_labels_multiwindow, compute_weight_table_v6_kgwide,
                            kdigo_scr_15x_v6, kdigo_scr_03_v6, kdigo_scr_03_early_v6, compute_baseline_scr)

T0 = pd.Timestamp("2150-01-01 12:00:00")
W = pd.DataFrame({"stay_id": [1], "weight_kg": [60.0]})

def urine(rows, **kw):
    df = pd.DataFrame([{"stay_id": 1, "charttime": T0 + pd.Timedelta(hours=h), "hours_from_icu": h, "urine_ml": v} for h, v in rows])
    out = generate_urine_labels_multiwindow(compute_measurement_gaps(df), W, 0, 48, recompute_gaps=False, **kw).iloc[0]
    return bool(out.urine_evaluable_et), bool(out.urine_labels_et)

def test_gate_blocks_12h_test_when_6h_window_not_rated():
    rows = [(0, 0), (12, 100), (24, 100)]# charted every 12 h: 6 h window spans 12 h, so it is not rated
    assert urine(rows, require_6h_rated=True) == (False, False)
    assert urine(rows, require_6h_rated=False)[0] is True # ungated variant rates the 12 h window

def test_6h_window_positive_below_0_5():
    rows = [(h, 27) for h in range(0, 8)]# 6 h of 27 mL per hour: 0.45 mL/kg/h
    assert urine(rows) == (True, True)

def test_6h_window_exactly_0_5_not_positive():
    rows = [(h, 30) for h in range(0, 8)]
    assert urine(rows) == (True, False)

def wt(*items):
    return pd.DataFrame([{"stay_id": s, "intime": T0, "charttime": T0 + pd.Timedelta(hours=h), "itemid": i, "valuenum": v}
                         for s, h, i, v in items])

def weight(df, sid):
    o = compute_weight_table_v6_kgwide(df).set_index("stay_id")
    return (o.loc[sid, "weight_kg"], o.loc[sid, "weight_origin"]) if sid in o.index else None

def test_kg_item_beats_lb_item_even_if_pre_icu():
    assert weight(wt((1, -1, 226512, 85), (1, 5, 226531, 200)), 1) == (85, "pre_icu")

def test_first_day_beats_pre_icu_within_an_item():
    assert weight(wt((2, -2, 226512, 70), (2, 3, 226512, 75)), 2) == (75, "first_24h")

def test_window_is_minus_24_inclusive_to_plus_24_exclusive():
    df = wt((3, -24.01, 226512, 70), (4, -24.0, 226512, 70), (5, 24.0, 226512, 70))
    assert weight(df, 3) is None and weight(df, 4) == (70, "pre_icu") and weight(df, 5) is None

def test_closest_to_admission_and_range():
    assert weight(wt((6, -10, 226512, 70), (6, -2, 226512, 72)), 6) == (72, "pre_icu")
    assert weight(wt((7, 1, 226512, 19.9), (8, 1, 226512, 20.0), (9, 1, 226512, 300.1)), 7) is None
    assert weight(wt((8, 1, 226512, 20.0)), 8) == (20.0, "first_24h")


# creatinine arithmetic (exact integer hundredths) and baseline 
def cr(*rows):
    return pd.DataFrame([{"stay_id": 1, "charttime": T0 + pd.Timedelta(hours=h), "hours_from_icu": h, "valuenum": v} for h, v in rows])

def base(b):
    return pd.DataFrame({"stay_id": [1], "baseline_scr": [b]})

def test_1_5x_exact_threshold_is_positive():
    for b, v in [(1.0, 1.5), (1.1, 1.65), (2.0, 3.0), (0.8, 1.2)]:# 1.5 x 1.1 is 1.6500000000000001 in floating point
        assert bool(kdigo_scr_15x_v6(cr((30, v)), base(b)).aki_1_5x[0]) is True

def test_1_5x_just_below_threshold_and_missing_values_are_negative():
    assert bool(kdigo_scr_15x_v6(cr((30, 1.64)), base(1.1)).aki_1_5x[0]) is False
    assert bool(kdigo_scr_15x_v6(cr((30, 3.0)), base(np.nan)).aki_1_5x[0]) is False

def test_0_3_rise_exact_and_window_rules():
    assert bool(kdigo_scr_03_v6(cr((10, 1.0), (40, 1.3)), 24, 48).aki_0_3[0]) is True
    assert bool(kdigo_scr_03_v6(cr((10, 0.7), (40, 1.0)), 24, 48).aki_0_3[0]) is True   # 0.30 exactly, floating-point risk
    assert bool(kdigo_scr_03_v6(cr((10, 1.0), (40, 1.29)), 24, 48).aki_0_3[0]) is False
    assert kdigo_scr_03_v6(cr((10, 1.0), (50, 1.5)), 24, 48).empty # later value outside 24-48 h

def test_early_window_pairs_within_24h_only():
    assert bool(kdigo_scr_03_early_v6(cr((1, 1.0), (24, 1.3))).aki_0_3[0]) is True
    assert kdigo_scr_03_early_v6(cr((0, 1.0), (24.5, 1.3))).empty

def test_baseline_min_of_168h_else_first_icu_value_with_no_time_limit():
    c = pd.DataFrame({"stay_id": [1]})
    assert compute_baseline_scr(cr((-100, 1.2), (-50, 0.9), (5, 2.0)), c, "fixed").baseline_scr[0] == 0.9
    assert compute_baseline_scr(cr((-168, 0.7), (3, 1.4)), c, "fixed").baseline_scr[0] == 0.7 # -168 h is inside
    out = compute_baseline_scr(cr((-168.01, 0.7), (3, 1.4)), c, "fixed")
    assert out.baseline_scr[0] == 1.4 and np.isnan(out.pre_icu_baseline[0]) # falls back to first ICU value
    assert compute_baseline_scr(cr((30, 1.2), (40, 2.0)), c, "fixed").baseline_scr[0] == 1.2 # fallback has no time limit