"""Phase 4 — LightGBM 학습·평가·아티팩트 유틸. 노트북(`Modeling/*.ipynb`)은 이 모듈을 호출한다."""
from __future__ import annotations

import json
import time
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import eda as E
from src import features as F
from src import loader as L

ART = L.DATA / "artifacts"                       # 노트북 03·04 가 저장하는 모델·지표
CLASSES = F.CLASSES

REG_PARAMS = dict(objective="regression", metric="l1", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=127,
                  verbose=-1, seed=E.SEED, num_threads=8)
CLF_PARAMS = dict(objective="multiclass", num_class=3, metric="multi_logloss", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=127,
                  verbose=-1, seed=E.SEED, num_threads=8)


# ── 데이터 준비 ───────────────────────────────────────────────────────────────
def prepare_X(df: pd.DataFrame, num: list[str], cat: list[str], categories: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """범주형은 전체 테이블 기준 카테고리 집합으로 고정 (train/val/test 코드 일치)."""
    X = df[num + cat].copy()
    categories = categories or {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in cat}
    for c in cat:
        X[c] = pd.Categorical(X[c].astype(str).where(X[c].notna(), None), categories=categories[c])
    return X, categories


# ── 학습 ─────────────────────────────────────────────────────────────────────
def fit_regression(X_tr, y_tr, X_va, y_va, params=None, rounds=3000, early_stop=100):
    params = {**REG_PARAMS, **(params or {})}
    dtr, dva = lgb.Dataset(X_tr, y_tr), lgb.Dataset(X_va, y_va)
    t0 = time.time()
    m = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(early_stop, verbose=False), lgb.log_evaluation(0)])
    return m, {"best_iter": m.best_iteration, "train_sec": round(time.time() - t0, 1), "n_train": len(X_tr)}


def fit_multiclass(X_tr, y_tr, X_va, y_va, params=None, rounds=3000, early_stop=100, class_weight=None):
    """y는 CLASSES 문자열. class_weight = {클래스: 가중} (없으면 균등)."""
    params = {**CLF_PARAMS, **(params or {})}
    enc = {c: i for i, c in enumerate(CLASSES)}
    ytr, yva = y_tr.map(enc).astype(int), y_va.map(enc).astype(int)
    w = None if class_weight is None else y_tr.map(class_weight).astype(float).values
    dtr, dva = lgb.Dataset(X_tr, ytr, weight=w), lgb.Dataset(X_va, yva)
    t0 = time.time()
    m = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(early_stop, verbose=False), lgb.log_evaluation(0)])
    return m, {"best_iter": m.best_iteration, "train_sec": round(time.time() - t0, 1), "n_train": len(X_tr)}


def predict_class(model, X) -> pd.Series:
    proba = model.predict(X, num_iteration=model.best_iteration)
    return pd.Series(np.array(CLASSES)[proba.argmax(axis=1)], index=X.index)


# ── 예측 → 분류 전환 (예측값끼리의 중앙값으로 조정 → 미래 정보 불사용) ──────────
def derive_class_from_pred(df: pd.DataFrame, pred_log: pd.Series, thr: float = F.CLS_THR) -> pd.Series:
    g_pred = pred_log - df["log_y_lag3"]
    med = g_pred.groupby([df["서비스_업종_코드"], df["q_next"]]).transform("median")
    return F._cut_class(g_pred - med, thr)


# ── 평가 ─────────────────────────────────────────────────────────────────────
def reg_table(df: pd.DataFrame, preds: dict[str, pd.Series], splits=("val", "test")) -> pd.DataFrame:
    """preds = {이름: 원 스케일 예측 Series}. split별 지표 표."""
    rows = []
    for name, pr in preds.items():
        for sp in splits:
            m = (df["split"] == sp) & pr.notna()
            rows.append({"모델": name, "split": sp, **E.regression_metrics(df.loc[m, "y_next"], pr[m])})
    return pd.DataFrame(rows).set_index(["모델", "split"])


def reg_by_group(df: pd.DataFrame, pred_log: pd.Series, group: str, splits=("val", "test"), base_log: pd.Series | None = None) -> pd.DataFrame:
    m = df["split"].isin(splits) & pred_log.notna()
    err = (df.loc[m, "target_reg"] - pred_log[m]).abs()
    out = err.groupby(df.loc[m, group]).agg(["mean", "size"]).rename(columns={"mean": "MAE_log1p(모델)", "size": "n"})
    if base_log is not None:
        berr = (df.loc[m, "target_reg"] - base_log[m]).abs()
        out["MAE_log1p(기준)"] = berr.groupby(df.loc[m, group]).mean()
        out["개선율"] = 1 - out["MAE_log1p(모델)"] / out["MAE_log1p(기준)"]
    return out


def cls_table(df: pd.DataFrame, preds: dict[str, pd.Series], splits=("val", "test")) -> pd.DataFrame:
    rows = []
    for name, pr in preds.items():
        for sp in splits:
            m = (df["split"] == sp) & df["cls_next"].notna() & pr.notna()
            rows.append({"모델": name, "split": sp, **E.classification_metrics(df.loc[m, "cls_next"], pr[m], labels=CLASSES)})
    return pd.DataFrame(rows).set_index(["모델", "split"])


def shap_importance(model, X: pd.DataFrame, n: int = 5000, seed: int = E.SEED) -> pd.Series:
    """LightGBM 내장 SHAP(pred_contrib)로 평균 |기여도|. 다중분류는 클래스 평균."""
    Xs = X.sample(min(n, len(X)), random_state=seed)
    contrib = model.predict(Xs, pred_contrib=True, num_iteration=model.best_iteration)
    k = X.shape[1] + 1
    if contrib.shape[1] == k:
        vals = np.abs(contrib[:, :-1]).mean(axis=0)
    else:  # multiclass: [n, num_class * (k)]
        vals = np.abs(contrib.reshape(len(Xs), -1, k)[:, :, :-1]).mean(axis=(0, 1))
    return pd.Series(vals, index=X.columns).sort_values(ascending=False)


# ── 아티팩트 ─────────────────────────────────────────────────────────────────
def save_artifacts(exp_id: str, model, features: dict, params: dict, metrics: dict, notes: str = "") -> None:
    d = ART / exp_id
    d.mkdir(parents=True, exist_ok=True)
    model.save_model(str(d / "model.txt"), num_iteration=model.best_iteration)
    (d / "features.json").write_text(json.dumps(features, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "params.json").write_text(json.dumps({k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in params.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps({"saved_at": str(date.today()), "notes": notes, **metrics}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


# ── ② 가게 생존 (이진 분류) ───────────────────────────────────────────────────
BIN_PARAMS = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
                  verbose=-1, seed=E.SEED, num_threads=8)


def fit_binary(X_tr, y_tr, X_va, y_va, params=None, rounds=5000, early_stop=200):
    params = {**BIN_PARAMS, **(params or {})}
    dtr, dva = lgb.Dataset(X_tr, y_tr), lgb.Dataset(X_va, y_va)
    t0 = time.time()
    m = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(early_stop, verbose=False), lgb.log_evaluation(0)])
    return m, {"best_iter": m.best_iteration, "train_sec": round(time.time() - t0, 1), "n_train": len(X_tr)}


def binary_metrics(y_true, p, top=0.2) -> dict:
    """AUC, PR-AUC, Brier, log loss, 위험 상위 top 비율의 적중률·lift, 평균 예측(보정 확인)."""
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    y = np.asarray(y_true, dtype=float); p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    k = max(1, int(round(len(y) * top)))
    idx = np.argsort(-p)[:k]
    prec = y[idx].mean(); base = y.mean()
    return {"n": int(len(y)), "base_rate": base, "AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "LogLoss": log_loss(y, p), f"Prec@top{int(top*100)}%": prec, f"Lift@top{int(top*100)}%": prec / base if base > 0 else np.nan,
            "mean_pred": p.mean()}


def rate_baseline(df: pd.DataFrame, y: str, keys: list[str], train_mask: pd.Series, min_n: int = 30) -> pd.Series:
    """train 구간의 그룹별 사건율을 예측값으로 (그룹 표본 < min_n 이면 상위 키 → 전체 평균으로 후퇴)."""
    tr = df[train_mask & df[y].notna()]
    pred = pd.Series(np.nan, index=df.index)
    for k in range(len(keys), 0, -1):
        g = tr.groupby(keys[:k])[y].agg(["mean", "size"])
        ok = g[g["size"] >= min_n]["mean"]
        fill = df[keys[:k]].apply(tuple, axis=1).map(ok) if k > 1 else df[keys[0]].map(ok)
        pred = pred.where(pred.notna(), fill)
    return pred.fillna(tr[y].mean())


def calibration_table(y_true, p, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(p, dtype=float)})
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    return d.groupby("bin", observed=True).agg(n=("y", "size"), 예측평균=("p", "mean"), 실제율=("y", "mean"))
