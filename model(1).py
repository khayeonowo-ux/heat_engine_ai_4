"""실측 논문 데이터로 물리 모델의 잔차를 학습하는 모듈.
CSV 필수 열: source, TH, TC, pressure, rpm, fluid, physics_efficiency, measured_efficiency
효율 열은 0~1 비율(예: 0.25)로 입력한다.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED = ["source", "TH", "TC", "pressure", "rpm", "fluid", "physics_efficiency", "measured_efficiency"]
NUMERIC = ["TH", "TC", "pressure", "rpm", "physics_efficiency"]
CATEGORICAL = ["fluid", "engine_type"]

def load_dataset(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("CSV에 필요한 열이 없습니다: " + ", ".join(missing))
    if "engine_type" not in df.columns:
        df["engine_type"] = "미기록"
    for col in NUMERIC + ["measured_efficiency"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED)
    df = df[(df.TH > df.TC) & (df.pressure > 0) & (df.rpm > 0)]
    df = df[df.measured_efficiency.between(0, 1) & df.physics_efficiency.between(0, 1)]
    return df

def train_from_csv(path):
    df = load_dataset(path)
    if len(df) < 10 or df.source.nunique() < 3:
        raise ValueError(f"학습에는 최소 10개 행과 3개 이상의 서로 다른 논문 출처가 필요합니다. 현재 {len(df)}행, 출처 {df.source.nunique()}개입니다.")
    X = df[NUMERIC + CATEGORICAL].copy()
    y = df.measured_efficiency - df.physics_efficiency
    groups = df.source.astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    model = Pipeline([("prep", prep), ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    pred = df.physics_efficiency.iloc[test_idx].to_numpy() + model.predict(X.iloc[test_idx])
    pred = np.clip(pred, 0, 1)
    metrics = {"학습 행 수": int(len(train_idx)), "검증 행 수": int(len(test_idx)),
               "검증 논문 수": int(groups.iloc[test_idx].nunique()),
               "MAE (%p)": round(mean_absolute_error(df.measured_efficiency.iloc[test_idx], pred)*100, 3),
               "R²": round(r2_score(df.measured_efficiency.iloc[test_idx], pred), 4) if len(test_idx) > 1 else None}
    return model, metrics, int(len(df))

def predict_corrected(model, row):
    frame = pd.DataFrame([row])
    residual = float(model.predict(frame[NUMERIC + CATEGORICAL])[0])
    return float(np.clip(row["physics_efficiency"] + residual, 0, 1)), residual
