"""
Shared, parameterized core functions for KDIGO AKI labeling.
This is used by both AKI labeling & outcome prevalance notebook and the sensitivity-analysis notebook.
"""

import numpy as np
import pandas as pd


# Measurement-gap computation
def compute_measurement_gaps(outputevents_df):
    """Compute minutes elapsed since the previous measurement, per stay."""
    temp = outputevents_df.sort_values(["stay_id", "charttime"]).copy()
    temp["tm_since_last"] = (
        temp.groupby("stay_id")["charttime"].diff().dt.total_seconds().fillna(0) / 60
    )
    return temp


# Urine-output criterion (elapsed-time method)
def kdigo_urine_elapsed_time(stay_events, weight_kg, window_start, window_end, max_gap_hours=None):
    """
    Evaluate urine-output evaluability for one stay using the elapsed-time method.
    """
    if pd.isna(weight_kg) or weight_kg <= 0:
        return False, False

    stay_events = stay_events.sort_values("charttime").reset_index(drop=True)
    any_evaluable = False
    any_positive = False

    for i, row in stay_events.iterrows():
        # anchor must fall inside the target window to prevent label leakage
        if not (window_start <= row["hours_from_icu"] < window_end):
            continue

        window = stay_events[
            (stay_events["charttime"] <= row["charttime"]) &
            (stay_events["charttime"] >= row["charttime"] - pd.Timedelta(hours=6))
        ]

        if max_gap_hours is not None:
            max_gap_in_window = window["tm_since_last"].max() / 60 if len(window) else 0
            if max_gap_in_window > max_gap_hours:
                continue  # window contains a gap too large to trust; skip this anchor

        elapsed_hours = window["tm_since_last"].sum() / 60
        if elapsed_hours >= 6:
            any_evaluable = True
            rate = window["urine_ml"].sum() / weight_kg / elapsed_hours
            if rate < 0.5:
                any_positive = True

    return any_evaluable, any_positive


def generate_urine_labels_elapsed_time(full_stay_events_df, weight_df, window_start, window_end, max_gap_hours=None):
    """Compute per-stay urine-output evaluability and AKI-positivity for a full cohort."""
    weight_map = weight_df.set_index("stay_id")["weight_kg"]
    results = []
    for stay_id, group in full_stay_events_df.groupby("stay_id"):
        wt = weight_map.get(stay_id, np.nan)
        evaluable, positive = kdigo_urine_elapsed_time(
            group, wt, window_start, window_end, max_gap_hours=max_gap_hours
        )
        results.append({"stay_id": stay_id, "urine_evaluable_et": evaluable, "urine_labels_et": positive})
    return pd.DataFrame(results)



# Serum creatinine criteria
def kdigo_scr_15x(creatinine_df, baseline_df):
    """KDIGO Criterion: Serum creatinine >= 1.5 x baseline."""
    temp = creatinine_df.copy()
    if "baseline_scr" not in temp.columns:
        temp = temp.merge(baseline_df[["stay_id", "baseline_scr"]], on="stay_id", how="left")
    temp["aki_1_5x"] = (temp["valuenum"] >= 1.5 * temp["baseline_scr"])
    return temp.groupby("stay_id")["aki_1_5x"].max().reset_index()


def kdigo_scr_03(creatinine_df, outcome_start=24, outcome_end=48, lookback_hrs=48):
    """KDIGO Criterion: Serum creatinine rise >= 0.3 mg/dL within lookback_hrs,
    with the later qualifying measurement inside [outcome_start, outcome_end)."""
    temp = creatinine_df[["stay_id", "charttime", "valuenum", "hours_from_icu"]].copy()
    temp = temp.dropna(subset=["valuenum", "charttime"]).sort_values(["stay_id", "charttime"])

    later = temp[(temp["hours_from_icu"] >= outcome_start) & (temp["hours_from_icu"] < outcome_end)].copy()
    earlier = temp[temp["hours_from_icu"] >= (outcome_start - lookback_hrs)].copy()

    pairs = earlier.merge(later, on="stay_id", suffixes=("_earlier", "_later"))
    pairs["hours_diff"] = (pairs["charttime_later"] - pairs["charttime_earlier"]).dt.total_seconds() / 3600
    pairs = pairs[(pairs["hours_diff"] > 0) & (pairs["hours_diff"] <= lookback_hrs)].copy()
    pairs["scr_change"] = (pairs["valuenum_later"] - pairs["valuenum_earlier"]).round(2)
    pairs["aki_0_3"] = pairs["scr_change"] >= 0.3

    return pairs.groupby("stay_id")["aki_0_3"].max().reset_index()


def kdigo_scr_03_early(creatinine_df):
    """Early-AKI assessment using only 0-24h measurements (prevents outcome-window leakage)."""
    temp = creatinine_df[["stay_id", "charttime", "valuenum"]].copy()
    temp = temp.dropna(subset=["valuenum"]).sort_values(["stay_id", "charttime"])
    pairs = temp.merge(temp, on="stay_id", suffixes=("_earlier", "_later"))
    pairs["hours_diff"] = (pairs["charttime_later"] - pairs["charttime_earlier"]).dt.total_seconds() / 3600
    pairs = pairs[(pairs["hours_diff"] > 0) & (pairs["hours_diff"] <= 24)].copy()
    pairs["scr_change"] = (pairs["valuenum_later"] - pairs["valuenum_earlier"]).round(2)
    pairs["aki_0_3"] = pairs["scr_change"] >= 0.3
    return pairs.groupby("stay_id")["aki_0_3"].max().reset_index()


def combine_scr_labels(cohort_df, aki15_df, aki03_df):
    """Combine the two KDIGO serum-creatinine sub-criteria into one aki_scr flag."""
    labels = cohort_df[["stay_id"]].merge(aki15_df, on="stay_id", how="left")
    labels = labels.merge(aki03_df, on="stay_id", how="left")
    labels["aki_1_5x"] = labels["aki_1_5x"].fillna(False)
    labels["aki_0_3"] = labels["aki_0_3"].fillna(False)
    labels["aki_scr"] = labels["aki_1_5x"] | labels["aki_0_3"]
    return labels


def get_time_window(df, start_hour, end_hour):
    """Return rows within a half-open ICU time window [start_hour, end_hour)."""
    return df[(df["hours_from_icu"] >= start_hour) & (df["hours_from_icu"] < end_hour)].copy()



# Baseline creatinine 
def compute_baseline_scr(creatinine_df, cohort_df, method="fixed"):
    """
    Per-stay baseline creatinine.
    method="fixed": minimum creatinine in the 168 h before ICU admission; if none,
        the first creatinine at hours_from_icu >= 0 (no time limit).
    method="rolling": trailing 48 h / 7-day minima per measurement (sensitivity variant).
    """
    if method == "fixed":
        baseline_window = creatinine_df[
            (creatinine_df["hours_from_icu"] >= -168) & (creatinine_df["hours_from_icu"] < 0)
        ]
        baseline_scr = (
            baseline_window.groupby("stay_id")["valuenum"].min()
            .reset_index().rename(columns={"valuenum": "baseline_scr"})
        )
        missing_baseline = cohort_df[["stay_id"]].merge(baseline_scr, on="stay_id", how="left")

        first_scr = (
            creatinine_df[creatinine_df["hours_from_icu"] >= 0]
            .sort_values("charttime").groupby("stay_id").first()[["valuenum"]]
            .rename(columns={"valuenum": "first_scr"}).reset_index()
        )
        baseline_scr = missing_baseline.merge(first_scr, on="stay_id", how="left")
        baseline_scr["pre_icu_baseline"] = baseline_scr["baseline_scr"]
        baseline_scr["baseline_scr"] = baseline_scr["baseline_scr"].fillna(baseline_scr["first_scr"])
        return baseline_scr

    elif method == "rolling":
        return compute_rolling_creatinine_baseline(creatinine_df)

    else:
        raise ValueError(f"Unknown baseline method: {method!r}")



# Urine-output evaluability handling (variant)
def get_urine_evaluability_labels(aki_labels, mode="exclude"):
    """
    mode="exclude": stays with no baseline AND no urine evaluability
        are dropped upstream in cohort construction.
    mode="negative": urine-unevaluable stays kept, urine_labels forced False.
    mode="strict_exclude_unevaluable": ALL urine-unevaluable stays removed from the cohort.
    """
    if mode == "exclude":
        return aki_labels
    elif mode == "negative":
        aki_labels = aki_labels.copy()
        aki_labels.loc[~aki_labels["urine_evaluable"], "urine_labels"] = False
        aki_labels["AKI"] = aki_labels["aki_scr"] | aki_labels["urine_labels"]
        return aki_labels
    elif mode == "strict_exclude_unevaluable":
        return aki_labels[aki_labels["urine_evaluable"]].copy()
    else:
        raise ValueError(f"Unknown evaluability mode: {mode!r}")


# Weight determination (variant)

def compute_weight_table(chartevents_df, method="first_24h"):
    """
    Compute per-stay usable weight.

    method="first_24h" (default):
        First kg-native (or lb-converted, kg-priority) weight charted within
        the first 24h of the ICU stay. Held fixed for the whole stay.

    method="full_stay_last_known":
        searches the ENTIRE stay (not just first 24h) for the first available weight. Tests whether the
        24h time restriction itself (not data source) costs usable coverage.
    """
    WEIGHT_ITEMID_KG = 226512
    WEIGHT_ITEMID_KG_DAILY = 224639
    WEIGHT_ITEMID_LB = 226531

    w_raw = chartevents_df[
        chartevents_df["itemid"].isin([WEIGHT_ITEMID_KG, WEIGHT_ITEMID_KG_DAILY, WEIGHT_ITEMID_LB])
    ].copy()
    w_raw["hours_from_icu"] = (w_raw["charttime"] - w_raw["intime"]).dt.total_seconds() / 3600

    if method == "first_24h":
        w_raw = w_raw[(w_raw["hours_from_icu"] >= 0) & (w_raw["hours_from_icu"] < 24)].copy()
    elif method == "full_stay_last_known":
        w_raw = w_raw[w_raw["hours_from_icu"] >= 0].copy()
    else:
        raise ValueError(f"Unknown weight method: {method!r}")

    w_raw["weight_kg"] = np.where(
        w_raw["itemid"] == WEIGHT_ITEMID_LB,
        pd.to_numeric(w_raw["valuenum"], errors="coerce") * 0.45359237,
        pd.to_numeric(w_raw["valuenum"], errors="coerce")
    )
    w_raw = w_raw.dropna(subset=["weight_kg"])
    w_raw = w_raw[w_raw["weight_kg"].between(20, 300)].copy()
    w_raw["priority"] = np.where(
        w_raw["itemid"].isin([WEIGHT_ITEMID_KG, WEIGHT_ITEMID_KG_DAILY]), 0, 1
    )
    w_raw = w_raw.sort_values(["stay_id", "priority", "charttime"])
    weight = w_raw.groupby("stay_id", as_index=False).first()[["stay_id", "weight_kg"]]
    return weight


def compute_weight_from_durations(weight_durations_df, cohort_df):
    """Weight from the weight_durations table: first row per stay by starttime, 20-300 kg."""
    wd = weight_durations_df.merge(cohort_df[["stay_id"]], on="stay_id", how="inner")
    wd = wd.sort_values(["stay_id", "starttime"])
    weight = wd.groupby("stay_id", as_index=False).first()[["stay_id", "weight"]]
    weight = weight.rename(columns={"weight": "weight_kg"})
    weight = weight[weight["weight_kg"].between(20, 300)].copy()
    return weight


def compute_rolling_creatinine_baseline(creatinine_df):
    temp = creatinine_df[["stay_id", "charttime", "valuenum"]].copy()
    temp = temp.dropna(subset=["valuenum"]).sort_values(["stay_id", "charttime"]).reset_index(drop=True)

    merged = temp.merge(temp, on="stay_id", suffixes=("", "_prior"))
    merged = merged[merged["charttime_prior"] < merged["charttime"]] 
    merged["hours_diff"] = (merged["charttime"] - merged["charttime_prior"]).dt.total_seconds() / 3600

    past_48h = merged[merged["hours_diff"] <= 48]
    creat_low_48 = (
        past_48h.groupby(["stay_id", "charttime"])["valuenum_prior"].min()
        .reset_index().rename(columns={"valuenum_prior": "creat_low_past_48hr"}))

    past_7d = merged[merged["hours_diff"] <= 168]
    creat_low_7d = (
        past_7d.groupby(["stay_id", "charttime"])["valuenum_prior"].min()
        .reset_index().rename(columns={"valuenum_prior": "creat_low_past_7day"})
    )

    result = temp.merge(creat_low_48, on=["stay_id", "charttime"], how="left")
    result = result.merge(creat_low_7d, on=["stay_id", "charttime"], how="left")
    return result


def kdigo_scr_15x_rolling(creatinine_rolling_df, outcome_start=None, outcome_end=None, hours_from_icu_df=None):
    """
    Rolling-baseline version of the 1.5x criterion: compares each measurement against its own trailing 7-day minimum, rather than a single fixed baseline.
    If outcome_start/outcome_end given, restricts to measurements with hours_from_icu in that window."""
    temp = creatinine_rolling_df.copy()
    if hours_from_icu_df is not None:
        temp = temp.merge(hours_from_icu_df[["stay_id", "charttime", "hours_from_icu"]], on=["stay_id", "charttime"], how="left")
    if outcome_start is not None and outcome_end is not None:
        temp = temp[(temp["hours_from_icu"] >= outcome_start) & (temp["hours_from_icu"] < outcome_end)]
    temp["aki_1_5x"] = temp["valuenum"] >= 1.5 * temp["creat_low_past_7day"]
    return temp.groupby("stay_id")["aki_1_5x"].max().reset_index()


def kdigo_scr_03_rolling(creatinine_rolling_df, outcome_start=24, outcome_end=48, hours_from_icu_df=None):
    """
    Rolling-baseline version of the 0.3 mg/dL criterion: compares each measurement in the outcome window against ITS own trailing 48h minimum.
    """
    temp = creatinine_rolling_df.copy()
    if hours_from_icu_df is not None:
        temp = temp.merge(hours_from_icu_df[["stay_id", "charttime", "hours_from_icu"]], on=["stay_id", "charttime"], how="left")
    temp = temp[(temp["hours_from_icu"] >= outcome_start) & (temp["hours_from_icu"] < outcome_end)]
    temp["aki_0_3"] = (temp["valuenum"] - temp["creat_low_past_48hr"]).round(2) >= 0.3
    return temp.groupby("stay_id")["aki_0_3"].max().reset_index()




# ---- V6 additions ----


KG_ITEMS = (226512, 224639)   # admission weight (kg), daily weight (kg)
LB_ITEM = 226531              # admission weight (lb)
LB_TO_KG = 0.45359237


def _valid_weights(chartevents_df):
    w = chartevents_df[chartevents_df["itemid"].isin([*KG_ITEMS, LB_ITEM])].copy()
    w["h"] = (w["charttime"] - w["intime"]).dt.total_seconds() / 3600
    v = pd.to_numeric(w["valuenum"], errors="coerce")
    w["weight_kg"] = np.where(w["itemid"] == LB_ITEM, v * LB_TO_KG, v)
    w = w[w["weight_kg"].between(20, 300)].copy()
    w["priority"] = np.where(w["itemid"].isin(KG_ITEMS), 0, 1)
    return w


def compute_weight_table_v6(chartevents_df, lookback_hours=24, hadm_by_stay=None):
    """Selection hierarchy (documented for the manuscript):
      1. First-day ICU weight (0 <= h < 24) wins whenever one exists.
      2. Otherwise the pre-ICU fill: valid weight charted within `lookback_hours` before intime and,
         if `hadm_by_stay` (Series stay_id -> hadm_id) is given and chartevents has hadm_id, only from
         the SAME hospital admission.
      3. Within either step: kg-native items (226512, 224639) beat converted-lb items (226531), then
         first charttime in step 1 / latest charttime in step 2.
      A weight is valid if 20-300 kg after conversion.
    """
    w = _valid_weights(chartevents_df)
    if hadm_by_stay is not None and "hadm_id" in w.columns:
        w = w[w["hadm_id"] == w["stay_id"].map(hadm_by_stay)].copy()

    # V5 weight: First-day weight: first kg-preferred valid weight with 0 <= h < 24
    first24 = w[(w["h"] >= 0) & (w["h"] < 24)].sort_values(["stay_id", "priority", "charttime"])
    base = (first24.groupby("stay_id", as_index=False).first()[["stay_id", "weight_kg", "itemid"]].rename(columns={"itemid": "source_itemid"}))
    base["weight_origin"] = "first_24h"

    # Fill: latest valid pre-ICU weight within the look-back, only for stays without a V5 weight
    pre = w[(w["h"] < 0) & ~w["stay_id"].isin(base["stay_id"])]
    if lookback_hours is not None:
        pre = pre[pre["h"] >= -float(lookback_hours)]
    pre = pre.sort_values(["stay_id", "priority", "charttime"], ascending=[True, True, False])
    fill = (pre.groupby("stay_id", as_index=False).first()[["stay_id", "weight_kg", "itemid"]]
            .rename(columns={"itemid": "source_itemid"}))
    fill["weight_origin"] = "pre_icu"

    return pd.concat([base, fill], ignore_index=True)

def kdigo_urine_elapsed_time_v6(stay_events, weight_kg, window_start, window_end,
                                max_gap_hours=None, drop_first_row=True, max_window_hours=None):
    """Urine-output evaluability and positivity for one stay (V6 rules).

    max_gap_hours:    per-interval cap. Skip an anchor if any row in its 6 h window has a gap before it
                      longer than this (a gap of exactly this length is allowed).
    max_window_hours: reference-style cap (mimiciv_derived.kdigo_uo: uo_tm_6hr >= 6 AND < 12).
                      Skip an anchor if the summed elapsed time of its 6 h window is this long or longer.
    """
    if pd.isna(weight_kg) or weight_kg <= 0:
        return False, False

    stay_events = stay_events.sort_values("charttime").reset_index(drop=True)
    if stay_events.empty:
        return False, False
    first_time = stay_events["charttime"].iloc[0]
    any_evaluable = False
    any_positive = False

    for _, row in stay_events.iterrows():
        if not (window_start <= row["hours_from_icu"] < window_end):
            continue
        window = stay_events[
            (stay_events["charttime"] <= row["charttime"]) &
            (stay_events["charttime"] >= row["charttime"] - pd.Timedelta(hours=6))
        ]
        if max_gap_hours is not None:
            max_gap_in_window = window["tm_since_last"].max() / 60 if len(window) else 0
            if max_gap_in_window > max_gap_hours:
                continue
        if drop_first_row:
            window = window[window["charttime"] != first_time]
        elapsed_hours = window["tm_since_last"].sum() / 60
        if max_window_hours is not None and elapsed_hours >= max_window_hours:
            continue   # window spans too much unobserved time; neither evaluable nor positive
        if elapsed_hours >= 6:
            any_evaluable = True
            rate = window["urine_ml"].sum() / weight_kg / elapsed_hours
            if rate < 0.5:
                any_positive = True
    return any_evaluable, any_positive
def generate_urine_labels_elapsed_time_v6(full_stay_events_df, weight_df, window_start, window_end,
                                          max_gap_hours=None, drop_first_row=True,
                                          recompute_gaps=True, max_single_ml=None,
                                          first_row_hours=None, max_window_hours=None):
    """first_row_hours: reference-style first row. Keep the first row's volume and assume this many
    hours of elapsed time for it (mimiciv_derived.kdigo_uo uses 1 h). None = V6 behaviour (drop_first_row).
    max_window_hours: reference-style window cap (elapsed time under this many hours); None = no cap."""
    weight_map = weight_df.set_index("stay_id")["weight_kg"]
    results = []
    for stay_id, group in full_stay_events_df.groupby("stay_id"):
        g = group
        if max_single_ml is not None:
            g = g[g["urine_ml"] <= max_single_ml]
        if recompute_gaps or max_single_ml is not None:
            g = compute_measurement_gaps(g)
        if first_row_hours is not None:
            g = g.sort_values("charttime").reset_index(drop=True)
            if len(g):
                g.loc[0, "tm_since_last"] = first_row_hours * 60
        wt = weight_map.get(stay_id, np.nan)
        evaluable, positive = kdigo_urine_elapsed_time_v6(
            g, wt, window_start, window_end, max_gap_hours=max_gap_hours,
            drop_first_row=(drop_first_row and first_row_hours is None),
            max_window_hours=max_window_hours)
        results.append({"stay_id": stay_id, "urine_evaluable_et": evaluable, "urine_labels_et": positive})
    return pd.DataFrame(results)


def kdigo_scr_15x_v6(creatinine_df, baseline_df):
    """KDIGO criterion: serum creatinine >= 1.5 x baseline (exact integer comparison)."""
    temp = creatinine_df.copy()
    if "baseline_scr" not in temp.columns:
        temp = temp.merge(baseline_df[["stay_id", "baseline_scr"]], on="stay_id", how="left")
    v = np.rint(temp["valuenum"] * 100)
    b = np.rint(temp["baseline_scr"] * 100)
    temp["aki_1_5x"] = (2 * v >= 3 * b)          # NaN on either side compares False
    return temp.groupby("stay_id")["aki_1_5x"].max().reset_index()


def compute_baseline_scr_v6(creatinine_df, cohort_df, fallback_max_hours=24):
    """Fixed baseline creatinine, V6.
   Lowest value in [-168 h, 0) before ICU admission, the first-ICU-value
    fallback is used only if that value was drawn before `fallback_max_hours` (None = no limit).
    This stops the baseline from coming from inside or after the 24-48 h outcome window.
    Adds `baseline_source`: 'pre_icu', 'first_icu' or 'none'. `first_scr` is kept for all stays.
    """
    win = creatinine_df[(creatinine_df["hours_from_icu"] >= -168) & (creatinine_df["hours_from_icu"] < 0)]
    pre = (win.groupby("stay_id")["valuenum"].min().reset_index().rename(columns={"valuenum": "baseline_scr"}))
    out = cohort_df[["stay_id"]].merge(pre, on="stay_id", how="left")

    icu = creatinine_df[(creatinine_df["hours_from_icu"] >= 0)].dropna(subset=["valuenum"])
    first = (icu.sort_values("charttime").groupby("stay_id").first()[["valuenum", "hours_from_icu"]]
             .rename(columns={"valuenum": "first_scr", "hours_from_icu": "first_scr_hours"}).reset_index())
    out = out.merge(first, on="stay_id", how="left")

    out["pre_icu_baseline"] = out["baseline_scr"]
    usable = out["first_scr"].notna()
    if fallback_max_hours is not None:
        usable &= out["first_scr_hours"] < fallback_max_hours
    out["baseline_scr"] = out["baseline_scr"].where(out["pre_icu_baseline"].notna(), out["first_scr"].where(usable))
    out["baseline_source"] = np.where(out["pre_icu_baseline"].notna(), "pre_icu",
                                      np.where(out["baseline_scr"].notna(), "first_icu", "none"))
    return out


# ---- V6 additions: scaled-integer comparison for every creatinine threshold ----
SCALE = 100   # creatinine is compared in hundredths of mg/dL;


def to_hundredths(x):
    """Round to integer hundredths (NaN stays NaN)."""
    return np.rint(pd.to_numeric(x, errors="coerce") * SCALE)


def ratio_ge(value, baseline, num, den):
    """value >= (num/den) * baseline, exactly, on hundredths: den*value >= num*baseline.
    1.5x -> (3, 2); 2.0x -> (2, 1); 3.0x -> (3, 1)."""
    return (den * to_hundredths(value)) >= (num * to_hundredths(baseline))


def rise_ge(later, earlier, delta_mg_dl=0.3):
    """later - earlier >= delta, exactly, on hundredths (0.3 mg/dL -> 30)."""
    return (to_hundredths(later) - to_hundredths(earlier)) >= int(round(delta_mg_dl * SCALE))


def kdigo_scr_03_v6(creatinine_df, outcome_start=24, outcome_end=48, lookback_hrs=48):
    """Same pairing logic as kdigo_scr_03; only the 0.3 mg/dL comparison is integer-exact."""
    temp = creatinine_df[["stay_id", "charttime", "valuenum", "hours_from_icu"]].copy()
    temp = temp.dropna(subset=["valuenum", "charttime"]).sort_values(["stay_id", "charttime"])
    later = temp[(temp["hours_from_icu"] >= outcome_start) & (temp["hours_from_icu"] < outcome_end)].copy()
    earlier = temp[temp["hours_from_icu"] >= (outcome_start - lookback_hrs)].copy()
    pairs = earlier.merge(later, on="stay_id", suffixes=("_earlier", "_later"))
    pairs["hours_diff"] = (pairs["charttime_later"] - pairs["charttime_earlier"]).dt.total_seconds() / 3600
    pairs = pairs[(pairs["hours_diff"] > 0) & (pairs["hours_diff"] <= lookback_hrs)].copy()
    pairs["aki_0_3"] = rise_ge(pairs["valuenum_later"], pairs["valuenum_earlier"], 0.3)
    return pairs.groupby("stay_id")["aki_0_3"].max().reset_index()


def kdigo_scr_03_early_v6(creatinine_df):
    """Early-window (0-24 h) 0.3 mg/dL rise, integer-exact. Same pairing as kdigo_scr_03_early."""
    temp = creatinine_df[["stay_id", "charttime", "valuenum"]].copy()
    temp = temp.dropna(subset=["valuenum"]).sort_values(["stay_id", "charttime"])
    pairs = temp.merge(temp, on="stay_id", suffixes=("_earlier", "_later"))
    pairs["hours_diff"] = (pairs["charttime_later"] - pairs["charttime_earlier"]).dt.total_seconds() / 3600
    pairs = pairs[(pairs["hours_diff"] > 0) & (pairs["hours_diff"] <= 24)].copy()
    pairs["aki_0_3"] = rise_ge(pairs["valuenum_later"], pairs["valuenum_earlier"], 0.3)
    return pairs.groupby("stay_id")["aki_0_3"].max().reset_index()


def age_at_icu_admission(anchor_age, anchor_year, intime):
    """Approximate age at ICU admission. MIMIC-IV gives age only at anchor_year, so age at a stay in a
    different calendar year is anchor_age + (stay year - anchor_year). Accurate to within one year.
    """
    return anchor_age + (pd.to_datetime(intime).dt.year - anchor_year)


def censor_at_outtime(events_df, cohort_df):
    """Keep only events charted on or before the stay's ICU outtime (an event exactly at outtime is kept)."""
    d = events_df.merge(cohort_df[["stay_id", "outtime"]], on="stay_id", how="inner")
    return d[d["charttime"] <= d["outtime"]].drop(columns=["outtime"])





def kdigo_urine_multiwindow(stay_events, weight_kg, window_start, window_end, max_gap_hours=None,
                            drop_first_row=True, max_window_hours=12, require_6h_rated=False,
                            thr6=0.5, thr12=0.5, thr24=0.3):
    """Multi-window urine rule, mirroring mimiciv_derived.kdigo_uo / kdigo_stages.
    Trailing windows of 6, 12 and 24 h at every charting event inside [window_start, window_end).
      6 h : rated if 6 <= elapsed < max_window_hours (None = no upper cap); positive if rate < thr6 (0.5)
      12 h: rated if elapsed >= 12; positive if rate < thr12 (0.5); a rate of 0 (anuria) is included
      24 h: rated if elapsed >= 24; positive if rate < thr24 (0.3)
    elapsed = summed hours-since-previous-row of the rows in the window (first row of the stay dropped).
    require_6h_rated=True also requires the 6 h window to be rated at that event (reference gating:
    kdigo_stages gives no urine stage when uo_rt_6hr is NULL).
    max_gap_hours is accepted for signature compatibility and not used."""
    out = dict(evaluable=False, positive=False, trigger=None, n_rows=np.nan,
               max_gap_h=np.nan, elapsed_h=np.nan, rate=np.nan, anchor_h=np.nan)
    if pd.isna(weight_kg) or weight_kg <= 0 or stay_events.empty:
        return out
    ev = stay_events.sort_values("charttime").reset_index(drop=True)
    t = ev["charttime"].to_numpy("datetime64[ns]")
    ml = ev["urine_ml"].to_numpy(float)
    gap = ev["tm_since_last"].to_numpy(float) / 60.0
    hrs = ev["hours_from_icu"].to_numpy(float)
    keep = np.ones(len(ev), bool)
    if drop_first_row:
        keep &= (t != t[0])
    cap = np.inf if max_window_hours is None else max_window_hours
    for i in np.flatnonzero((hrs >= window_start) & (hrs < window_end)):
        info = {}
        for w in (6, 12, 24):
            m = keep & (t <= t[i]) & (t >= t[i] - np.timedelta64(w, "h"))
            info[w] = dict(ml=ml[m].sum(), el=gap[m].sum(), n=int(m.sum()), mg=(gap[m].max() if m.any() else 0.0))
        r6 = 6 <= info[6]["el"] < cap
        r12 = info[12]["el"] >= 12
        r24 = info[24]["el"] >= 24
        if require_6h_rated and not r6:
            continue
        if not (r6 or r12 or r24):
            continue
        out["evaluable"] = True
        hits = []
        if r6 and info[6]["ml"] / weight_kg / info[6]["el"] < thr6:
            hits.append(6)
        if r12 and info[12]["ml"] / weight_kg / info[12]["el"] < thr12:
            hits.append(12)
        if r24 and info[24]["ml"] / weight_kg / info[24]["el"] < thr24:
            hits.append(24)
        if hits and not out["positive"]:
            w = hits[0]                      # shortest window that fires at the first positive event
            out.update(positive=True, trigger=f"{w}h", n_rows=info[w]["n"], max_gap_h=info[w]["mg"],
                       elapsed_h=info[w]["el"], rate=info[w]["ml"] / weight_kg / info[w]["el"], anchor_h=hrs[i])
    return out


def generate_urine_labels_multiwindow(full_stay_events_df, weight_df, window_start, window_end,
                                      max_gap_hours=None, drop_first_row=True, recompute_gaps=True,
                                      max_window_hours=12, require_6h_rated=False):
    weight_map = weight_df.set_index("stay_id")["weight_kg"]
    rows = []
    for stay_id, g in full_stay_events_df.groupby("stay_id"):
        if recompute_gaps:
            g = compute_measurement_gaps(g)
        r = kdigo_urine_multiwindow(g, weight_map.get(stay_id, np.nan), window_start, window_end,
                                    max_gap_hours=max_gap_hours, drop_first_row=drop_first_row,
                                    max_window_hours=max_window_hours, require_6h_rated=require_6h_rated)
        rows.append(dict(stay_id=stay_id, urine_evaluable_et=r["evaluable"], urine_labels_et=r["positive"],
                         mw_trigger=r["trigger"], mw_n_rows=r["n_rows"], mw_max_gap_h=r["max_gap_h"],
                         mw_elapsed_h=r["elapsed_h"], mw_rate=r["rate"], mw_anchor_h=r["anchor_h"]))
    return pd.DataFrame(rows)

def compute_weight_table_v6_kgwide(chartevents_df, hadm_by_stay=None):
    """Final V6 weight: valid 20-300 kg, same admission, window -24 h to +24 h. kg items beat the converted lb item;
    within an item the first-day weight beats the pre-ICU one, then the closest to ICU admission."""
    w = _valid_weights(chartevents_df)
    if hadm_by_stay is not None and "hadm_id" in w.columns:
        w = w[w["hadm_id"] == w["stay_id"].map(hadm_by_stay)].copy()
    c = w[(w["h"] >= -24) & (w["h"] < 24)].copy()
    c["seg"], c["dist"] = np.where(c["h"] >= 0, 0, 1), c["h"].abs()
    c = c.sort_values(["stay_id", "priority", "seg", "dist"])
    out = (c.groupby("stay_id", as_index=False).first()[["stay_id", "weight_kg", "itemid", "seg"]]
             .rename(columns={"itemid": "source_itemid"}))
    out["weight_origin"] = np.where(out["seg"] == 0, "first_24h", "pre_icu")
    return out.drop(columns="seg")