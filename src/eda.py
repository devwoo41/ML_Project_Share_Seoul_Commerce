"""공유용 — 원 저장소 src/eda.py 에서 피처·모델 코드가 쓰는 함수만 추렸다."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import loader as L

SEED = L.SEED
CLASS_ORDER = ["하락", "유지", "성장"]


def q_index(q) -> int:
    s = str(q)
    return int(s[:4]) * 4 + int(s[4]) - 1


def q_shift(q, k: int) -> str:
    i = q_index(q) + k
    return f"{i // 4}{i % 4 + 1}"


def q_label(q) -> str:
    s = str(q)
    return f"{s[:4]}Q{s[4]}"


def regression_metrics(y_true, y_pred) -> dict:
    """log1p RMSE·MAE(주 지표), MAPE, 원 스케일 MAE. 입력은 원 스케일."""
    y_true, y_pred = pd.Series(y_true, dtype=float), pd.Series(y_pred, dtype=float)
    m = y_true.notna() & y_pred.notna()
    y_true, y_pred = y_true[m], y_pred[m]
    lt, lp = np.log1p(y_true.clip(lower=0)), np.log1p(y_pred.clip(lower=0))
    nz = y_true > 0
    return {"n": int(m.sum()),
            "RMSE_log1p": float(np.sqrt(((lt - lp) ** 2).mean())),
            "MAE_log1p": float((lt - lp).abs().mean()),
            "MAPE(%)": float(((y_true[nz] - y_pred[nz]).abs() / y_true[nz]).mean() * 100),
            "MAE_원(백만원)": float((y_true - y_pred).abs().mean() / 1e6)}


def classification_metrics(y_true, y_pred, labels=CLASS_ORDER) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    y_true, y_pred = pd.Series(y_true), pd.Series(y_pred)
    m = y_true.notna() & y_pred.notna()
    y_true, y_pred = y_true[m], y_pred[m]
    out = {"n": int(m.sum()), "Accuracy": accuracy_score(y_true, y_pred),
           "Macro-F1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}
    per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out.update({f"F1_{l}": v for l, v in zip(labels, per)})
    return out
