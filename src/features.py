"""Phase 3 — 상권×업종×분기 피처·라벨 테이블 (`data/processed/features_ind_v1.parquet`).

타깃 (2026-11-07 확정):
  A 회귀  : target_reg = log1p(매출_{t+1})
  B 분류  : cls_next  = 성장/유지/하락, g = log1p(y_{t+1}) − log1p(y_{t−3}) 에서 (업종, 타깃분기) 중앙값을 뺀 뒤 ±CLS_THR
누수 규칙 (RULE.md §4-2): 피처는 t 이하 정보만 사용. 업종 계절계수는 train 구간(타깃 분기 ≤ 2025Q2)으로만 추정.
분할은 타깃 분기 q_next 기준: train ≤ 2025Q2 / val 2025Q3~Q4 / test 2026Q1~Q2 (MEMORY.md §1).
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from src import eda as E
from src import loader as L

T = "기준_년분기_코드"
KEY = ["상권_코드", "서비스_업종_코드"]
SPLIT = {"train_end": "20252", "val": ["20253", "20254"], "test": ["20261", "20262"]}
CLS_THR = 0.15
CLASSES = ["하락", "유지", "성장"]
OUT = L.PROCESSED / "features_ind_v1.parquet"
SPEC = L.PROCESSED / "features_ind_v1_spec.json"

ID_COLS = [T, "상권_코드", "서비스_업종_코드", "t", "q_next", "split"]
LABEL_COLS = ["y_next", "target_reg", "g_next", "g_next_adj", "cls_next"]
BASELINE_COLS = ["y", "y_lag1", "y_lag2", "y_lag3", "roll_mean4_raw", "cls_cur", "g_cur_adj"]   # g_cur_adj = rel_yoy 와 동일 산식 → 피처에서 제외 (2026-12-08), cls_cur 기준선 계산엔 유지
CAT_FEATURES = ["서비스_업종_코드", "대분류", "상권_구분_코드", "자치구_코드", "상권_변화_지표", "q_of_t", "q_of_next"]


# ── 기본 도구 ─────────────────────────────────────────────────────────────────
def tindex(q: pd.Series) -> pd.Series:
    s = q.astype(str)
    return s.str[:4].astype(int) * 4 + s.str[4].astype(int)


def lag_exact(df: pd.DataFrame, col: str, k: int, key=KEY) -> pd.Series:
    """정확히 k분기 전(k<0이면 뒤) 값. (key, t−k) 행을 분기 코드로 직접 찾으므로 중간 분기가 비어 있어도 그 행만 있으면 값을 쓴다.
    (2026-12-08: 행 shift 방식은 중간 결측 시 k=4 에서 1.8% 를 불필요하게 NaN 으로 만들었음 — 데이터분석팀 지적.)"""
    idx = pd.MultiIndex.from_frame(df[[*key, "t"]])
    if idx.has_duplicates:
        raise ValueError("lag_exact: (key, t) 가 유일하지 않음")
    src = pd.Series(df[col].to_numpy(), index=idx)
    want = pd.MultiIndex.from_arrays([df[c].to_numpy() for c in key] + [(df["t"] - k).to_numpy()])
    return pd.Series(src.reindex(want).to_numpy(), index=df.index)


def _cut_class(x: pd.Series, thr: float = CLS_THR) -> pd.Series:
    out = pd.Series(np.where(x > thr, "성장", np.where(x < -thr, "하락", "유지")), index=x.index, dtype=object)
    out[x.isna()] = None
    return out


# ── 블록 1: 매출 자기 이력·구성 (상권×업종) ────────────────────────────────────
def sales_block(sales: pd.DataFrame) -> pd.DataFrame:
    s = sales.sort_values([*KEY, T]).reset_index(drop=True)
    s["t"] = tindex(s[T])
    y = s["당월_매출_금액"].astype(float)
    n = s["당월_매출_건수"].astype(float)
    f = s[[T, *KEY, "상권_구분_코드", "t"]].copy()
    f["대분류"] = s["서비스_업종_코드"].str[:3].map({"CS1": "외식", "CS2": "서비스", "CS3": "소매"})
    f["y"] = y
    f["log_y"] = np.log1p(y)
    f["log_cnt"] = np.log1p(n)
    f["log_ticket"] = np.log1p(y / n.replace(0, np.nan))
    for k in (1, 2, 3, 4):
        f[f"log_y_lag{k}"] = lag_exact(f, "log_y", k)
    for k in (1, 2, 3):
        f[f"y_lag{k}"] = lag_exact(f, "y", k)
    f["log_cnt_lag1"] = lag_exact(f, "log_cnt", 1)
    f["log_cnt_lag4"] = lag_exact(f, "log_cnt", 4)
    f["qoq_t"] = f["log_y"] - f["log_y_lag1"]
    f["yoy_t"] = f["log_y"] - f["log_y_lag4"]
    f["yoy_t_lag1"] = f["log_y_lag1"] - lag_exact(f, "log_y", 5)
    f["cnt_yoy_t"] = f["log_cnt"] - f["log_cnt_lag4"]
    # 자체 계절 전환 계수 (2026-12-03, 데이터분석팀 QoQ 규칙의 피처화): 과거 3년 같은 분기 전환(t−4k → t+1−4k) 로그 비율의 중앙값.
    # t−3 이전 값만 쓰므로 누수 없음. 작은 시계열의 극단 비율을 막기 위해 [0.7, 1.4] 로 클립. own_season_n = 사용한 연수(0~3).
    ratios = pd.concat([lag_exact(f, "log_y", 4 * k - 1) - lag_exact(f, "log_y", 4 * k) for k in (1, 2, 3)], axis=1)
    f["own_season_f3"] = ratios.median(axis=1).clip(np.log(0.7), np.log(1.4))
    f["own_season_n"] = ratios.notna().sum(axis=1).astype(float)
    hist = f[["log_y", "log_y_lag1", "log_y_lag2", "log_y_lag3"]]
    f["roll_mean4"] = hist.mean(axis=1)
    f["roll_std4"] = hist.std(axis=1)
    f["roll_min4"] = hist.min(axis=1)
    f["roll_max4"] = hist.max(axis=1)
    f["dev_from_mean4"] = f["log_y"] - f["roll_mean4"]
    raw = f[["y", "y_lag1", "y_lag2", "y_lag3"]]
    f["roll_mean4_raw"] = raw.mean(axis=1).where(raw.notna().sum(axis=1) >= 2)
    f["n_hist"] = f.groupby(KEY, sort=False).cumcount() + 1
    # 매출 구성 비중 (t 시점)
    age_cols = [c for c in s.columns if c.startswith("연령대_") and c.endswith("_매출_금액")]
    age_sum = s[age_cols].sum(axis=1).replace(0, np.nan)
    f["sh_weekend"] = s["주말_매출_금액"] / y.replace(0, np.nan)
    f["sh_night"] = (s["시간대_21~24_매출_금액"] + s["시간대_00~06_매출_금액"]) / y.replace(0, np.nan)
    f["sh_lunch"] = s["시간대_11~14_매출_금액"] / y.replace(0, np.nan)
    f["sh_evening"] = s["시간대_17~21_매출_금액"] / y.replace(0, np.nan)
    f["sh_female"] = s["여성_매출_금액"] / (s["남성_매출_금액"] + s["여성_매출_금액"]).replace(0, np.nan)
    f["sh_2030"] = (s["연령대_20_매출_금액"] + s["연령대_30_매출_금액"]) / age_sum
    f["sh_60"] = s["연령대_60_이상_매출_금액"] / age_sum
    f["sh_corp"] = 1 - age_sum / y.replace(0, np.nan)          # 성별·연령 합 = 개인 매출 → 나머지는 법인 매출 추정
    return f


# ── 블록 2: 업종 시장 상황 (t 시점 횡단면) + 계절계수 (train 구간) ─────────────
def industry_block(f: pd.DataFrame) -> pd.DataFrame:
    ind = (f.groupby(["서비스_업종_코드", T])
             .agg(ind_med_logy=("log_y", "median"), ind_med_yoy=("yoy_t", "median"), ind_med_qoq=("qoq_t", "median"),
                  ind_n=("log_y", "size")).reset_index())
    f = f.merge(ind, on=["서비스_업종_코드", T], how="left")
    f["rel_level"] = f["log_y"] - f["ind_med_logy"]
    f["rel_yoy"] = f["yoy_t"] - f["ind_med_yoy"]
    f["q_next"] = f[T].map(lambda q: E.q_shift(q, 1))
    f["q_of_t"] = f[T].str[4].astype(int)
    f["q_of_next"] = f["q_next"].str[4].astype(int)
    train_rows = f[T] <= SPLIT["train_end"]
    fac = f[train_rows].groupby(["서비스_업종_코드", "q_of_t"])["qoq_t"].median().to_dict()
    f["season_next"] = pd.Series(list(zip(f["서비스_업종_코드"], f["q_of_next"])), index=f.index).map(fac)
    f["season_cur"] = pd.Series(list(zip(f["서비스_업종_코드"], f["q_of_t"])), index=f.index).map(fac)
    return f


# ── 블록 3: 업종 점포 (상권×업종) ──────────────────────────────────────────────
def stores_block(stores: pd.DataFrame) -> pd.DataFrame:
    st = stores.sort_values([*KEY, T]).reset_index(drop=True)
    st["t"] = tindex(st[T])
    tot = st["전체_점포_수"].astype(float).replace(0, np.nan)
    st["log_stores"] = np.log1p(st["전체_점포_수"])
    st["open_rate"] = st["개업_점포_수"] / tot
    st["close_rate"] = st["폐업_점포_수"] / tot
    st["fr_ratio"] = st["프랜차이즈_점포_수"] / tot
    st["stores_yoy"] = st["log_stores"] - lag_exact(st, "log_stores", 4)
    st["stores_qoq"] = st["log_stores"] - lag_exact(st, "log_stores", 1)
    return st[[T, *KEY, "log_stores", "open_rate", "close_rate", "fr_ratio", "stores_yoy", "stores_qoq"]]


# ── 블록 4: 상권 레벨 (패널, 완전 격자) ────────────────────────────────────────
_LOG_COLS = {
    "a_flpop": "총_유동인구_수", "a_wrc": "총_직장_인구_수", "a_repop": "총_상주인구_수", "a_stores": "점포집계_전체_점포_수",
    "a_sales": "매출집계_총매출_금액", "a_sales_cnt": "매출집계_총매출_건수", "a_spend": "지출_총금액", "a_apt_price": "아파트_평균_시가",
    "a_dong_sales": "행정동_총매출_금액", "a_bg_sales": "배후지_총매출_금액", "a_bg_repop": "배후지_총_상주인구_수",
    "a_area": "공간_면적_km2", "a_store_den": "공간_점포_밀도", "a_flpop_den": "공간_유동인구_밀도",
    "a_subway_dist": "공간_최근접역_거리_m", "a_subway_1km": "공간_반경1000m_역_수",
}
_RATIO_COLS = {
    "a_open_rate": "점포집계_개업률", "a_close_rate": "점포집계_폐업률", "a_fr_ratio": "점포집계_프랜차이즈_비율",
    "a_entropy": "점포집계_업종_엔트로피", "a_food_share": "점포집계_외식_비중", "a_svc_share": "점포집계_서비스_비중", "a_retail_share": "점포집계_소매_비중",
    "a_sales_weekend": "매출집계_주말_매출_비중", "a_sales_night": "매출집계_야간_매출_비중", "a_sales_female": "매출집계_여성_매출_비중",
    "a_sales_2030": "매출집계_2030_매출_비중", "a_n_ind": "점포집계_업종_수",
}


def panel_block(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["상권_코드", T]).reset_index(drop=True)      # 1,650 × 22 완전 격자 → shift(k) 안전
    g = p.groupby("상권_코드", sort=False)
    out = p[[T, "상권_코드", "자치구_코드", "상권_변화_지표"]].copy()
    out["margin_op"] = p["운영_영업_개월_평균"] - p["서울_운영_영업_개월_평균"]
    out["margin_cl"] = p["폐업_영업_개월_평균"] - p["서울_폐업_영업_개월_평균"]
    out["margin_min"] = out[["margin_op", "margin_cl"]].abs().min(axis=1)
    out["margin_op_trend4"] = out["margin_op"] - out.groupby(p["상권_코드"])["margin_op"].shift(4)
    out["label_same_lag4"] = (p["상권_변화_지표"] == g["상권_변화_지표"].shift(4)).astype(float)
    for new, old in _LOG_COLS.items():
        out[new] = np.log1p(p[old].clip(lower=0))
    out["a_fac"] = np.log1p(p["집객시설_수"].fillna(0))
    out["a_bus"] = np.log1p(p["버스_정거장_수"].fillna(0))
    for new, old in _RATIO_COLS.items():
        out[new] = p[old]
    fl = p["총_유동인구_수"].replace(0, np.nan)
    out["a_flpop_20"] = p["연령대_20_유동인구_수"] / fl
    out["a_flpop_60"] = p["연령대_60_이상_유동인구_수"] / fl
    out["a_flpop_night"] = p["시간대_21_24_유동인구_수"] / fl
    out["a_flpop_weekend"] = (p["토요일_유동인구_수"] + p["일요일_유동인구_수"]) / fl
    out["a_wrc_per_flpop"] = out["a_wrc"] - out["a_flpop"]
    out["a_repop_per_flpop"] = out["a_repop"] - out["a_flpop"]
    # 분기 변량(유동·점포·매출·행정동 매출)만 동적 피처
    for c in ["a_sales", "a_sales_cnt", "a_flpop", "a_stores", "a_dong_sales", "a_bg_sales"]:
        out[c + "_yoy"] = out[c] - out.groupby(p["상권_코드"])[c].shift(4)
    out["a_sales_qoq"] = out["a_sales"] - out.groupby(p["상권_코드"])["a_sales"].shift(1)
    out["a_flpop_qoq"] = out["a_flpop"] - out.groupby(p["상권_코드"])["a_flpop"].shift(1)
    return out


# ── 라벨·분할 ───────────────────────────────────────────────────────────────
def add_labels(f: pd.DataFrame) -> pd.DataFrame:
    f = f.sort_values([*KEY, T]).reset_index(drop=True)
    f["y_next"] = lag_exact(f, "y", -1)
    f["target_reg"] = np.log1p(f["y_next"])
    f["g_next"] = f["target_reg"] - f["log_y_lag3"]                          # log(y_{t+1}/y_{t-3})
    f["g_next_adj"] = f["g_next"] - f.groupby(["서비스_업종_코드", "q_next"])["g_next"].transform("median")
    f["cls_next"] = _cut_class(f["g_next_adj"])
    f["g_cur_adj"] = f["yoy_t"] - f.groupby(["서비스_업종_코드", T])["yoy_t"].transform("median")   # t 시점 상대 성장 (피처 + persistence 기준)
    f["cls_cur"] = _cut_class(f["g_cur_adj"])
    f["split"] = np.select([f["q_next"] <= SPLIT["train_end"], f["q_next"].isin(SPLIT["val"]), f["q_next"].isin(SPLIT["test"])],
                           ["train", "val", "test"], default=None)
    # 라벨 없는 행은 버리되, 마지막 입력 분기(T 최대)는 "forecast"로 남긴다 (다음 분기 전망용. 라벨·검증에는 쓰지 않음)
    last_t = f[T].max()
    f = f[f["y_next"].notna() | (f[T] == last_t)].reset_index(drop=True)
    f.loc[f["y_next"].isna(), "split"] = "forecast"
    return f


def feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    exclude = set(ID_COLS) | set(LABEL_COLS) | set(BASELINE_COLS)
    num = [c for c in df.columns if c not in exclude and c not in CAT_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in CAT_FEATURES if c in df.columns]
    return num, cat


def build(verbose: bool = True) -> pd.DataFrame:
    sales = pd.read_parquet(L.PROCESSED / "sales_full_v1.parquet")
    stores = pd.read_parquet(L.PROCESSED / "stores_full_v1.parquet",
                             columns=[T, *KEY, "전체_점포_수", "개업_점포_수", "폐업_점포_수", "프랜차이즈_점포_수"])
    panel = pd.read_parquet(L.PROCESSED / "panel_sanggwon_v1.parquet")
    f = sales_block(sales)
    f = industry_block(f)
    f = f.merge(stores_block(stores), on=[T, *KEY], how="left")
    f = f.merge(panel_block(panel), on=[T, "상권_코드"], how="left")
    f = add_labels(f)
    if verbose:
        num, cat = feature_lists(f)
        print(f"features_ind_v1: {f.shape[0]:,} 행 × {f.shape[1]} 열 | 수치 피처 {len(num)} + 범주 {len(cat)} | split: {f['split'].value_counts(dropna=False).to_dict()}")
    return f


def save(df: pd.DataFrame) -> None:
    num, cat = feature_lists(df)
    df.to_parquet(OUT, index=False)
    spec = {"built_at": str(date.today()), "n_rows": int(len(df)), "split": SPLIT, "cls_thr": CLS_THR, "classes": CLASSES,
            "features_num": num, "features_cat": cat, "labels": LABEL_COLS, "baseline_cols": BASELINE_COLS, "id_cols": ID_COLS}
    SPEC.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")


def load() -> tuple[pd.DataFrame, dict]:
    return pd.read_parquet(OUT), json.loads(SPEC.read_text(encoding="utf-8"))


if __name__ == "__main__":
    save(build())
