"""Shared feature engineering. Used by the notebook AND the API so both
apply identical transformations (this prevents train/serve skew)."""
import numpy as np
import pandas as pd

RAW_FEATURES = [
    "AccountWeeks", "ContractRenewal", "DataPlan", "DataUsage", "CustServCalls",
    "DayMins", "DayCalls", "MonthlyCharge", "OverageFee", "RoamMins",
]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    d = X.copy()
    d["AvgDayCallLen"] = (d["DayMins"] / d["DayCalls"].replace(0, np.nan)).fillna(0)
    d["HighServiceCalls"] = (d["CustServCalls"] >= 4).astype(int)
    d["ChargePerWeek"] = d["MonthlyCharge"] / d["AccountWeeks"].clip(lower=1)
    d["NoRenewalHeavyCalls"] = ((d["ContractRenewal"] == 0) & (d["CustServCalls"] >= 3)).astype(int)
    return d
