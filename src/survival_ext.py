"""src/survival_ext.py — 가게 생존 데이터 v3 확장 블록 (2026-12-01). survival.build(version="v3") 가 호출한다.

  ⓗ 업종 매핑 보강   : 키워드(브랜드명·빈출어) 추가 + 공정위 브랜드 업종으로 보충 + 편의점(휴게음식점 허가) 제외. 업종_출처 컬럼(업태표/키워드/브랜드/비움)
  ⓘ 과거 개업자 성과 : 개업 t 기준 [t−5y, t−2y) 에 문 연 이웃(반경 100/300m·같은 업종·같은 지번)의 2년 내 폐업률 — t 시점에 결과가 전부 확정된 것만
                       상권·상권×업종·자치구×업종은 개업연도 Y 기준 [Y−5, Y−3] 개업분 (연 단위라 더 보수적)
  ⓙ 상호 유행        : 상호 글자 n-gram(2~4자, 100회 이상)·매칭 브랜드별 서울 개업 수의 직전 1년 vs 그 전 1년 증가율, 토큰이 처음 등장한 뒤 지난 날수 (유행 업종 탐지)
  ⓚ 개별공시지가     : 지번(주소_키) 공시지가 — 개업 전년도 1월 값(공개 시차 때문에 전년도), 전년 대비·3년 변화, 법정동·자치구 중앙값 대비 (OA-1180 연도별 ZIP)
  ⓛ 건축물대장 표제부: 지번의 건물(개업일 이전 사용승인분만) 수·연면적·층수·높이·승강기·호수·주용도·건물 나이 (서울시 OpenAPI vBigDjrTitle 스냅샷)
누수 규칙은 survival.py 와 같다: 개업일 이전에 알 수 있던 정보만.
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

from src import loader as L

LAND_SLIM = L.AUX / "landprice_slim.parquet"      # 연도별 필지 공시지가 — 원본(OA-1180 연도별 CSV, 연 110MB)을 가게 주소_키 필지만 남긴 요약본
LAND_MED = L.AUX / "landprice_medians.parquet"    # 연도별 법정동·자치구 공시지가 중앙값 (원본 전체 필지로 계산)
BLD_CSV = L.AUX / "vBigDjrTitle.csv"              # 건축물대장 (공유본에는 없음 — 채택 모델이 쓰지 않는 블록)
T0 = pd.Timestamp("1990-01-01")

# ── ⓗ 업종 매핑 보강 ──────────────────────────────────────────────────────────
FTC_TO_CS = {"한식": "CS100001", "중식": "CS100002", "일식": "CS100003", "서양식": "CS100004", "기타 외국식": "CS100004", "제과제빵": "CS100005",
             "패스트푸드": "CS100006", "피자": "CS100006", "치킨": "CS100007", "분식": "CS100008", "주점": "CS100009", "커피": "CS100010",
             "음료 (커피 외)": "CS100010", "아이스크림/빙수": "CS100010"}          # '기타 외식' 은 알 수 없음 → 보충 안 함
# 2026-12-01 업종 미상 상호 빈출어·브랜드. 기존 KEYWORDS 보다 먼저 본다 (브랜드명이 더 구체적). 순서 = 우선순위
KEYWORDS_EXTRA = [
    ("CS100005", r"꽈배기|도넛|도나스|츄러스|크레페|붕어빵|호두과자|스콘|케잌|파리바게뜨|뚜레쥬르|던킨|크리스피|베이글|식빵|마카롱"),
    ("CS100010", r"할리스|엔제리너스|투썸|바나프레소|매머드|컴포즈|메가엠지씨|메가커피|빽다방|이디야|스타벅스|폴바셋|탐앤탐스|파스쿠찌|커피빈|드롭탑|더벤티|요거트|요거프레소|탕후루|생과일|에이드|밀크티|버블티|공차|쥬씨|라떼|caffe|카페인|더리터|감성커피|커피에반하다|토프레소|달콤|설빙|배스킨|젤라또|젤라토"),
    ("CS100004", r"샐러드|샐러디|포케|슬로우캘리|브런치|파스타|스테이크|샌드위치"),
    ("CS100007", r"처갓집|페리카나|호식이|노랑통닭|자담|푸라닭|지코바|멕시카나|깐부|또래오래|순살만공격|60계|굽네|교촌|bhc|bbq"),
    ("CS100006", r"서브웨이|맘스터치|노브랜드버거|버거킹|쉐이크쉑|파이브가이즈|프랭크버거|도미노|피자헛|피자스쿨|피자나라|반올림|고피자|롯데리아|맥도날드|kfc|파파존스"),
    ("CS100008", r"라면|떡볶이|신전|엽기|죠스|배떡|두끼|김가네|얌샘|고봉민|바르다김선생|토스트|컵밥"),
    ("CS100009", r"역전할머니|생맥주|호프|포차|술집|이자카야|한잔|펍|주점"),
]
CONVENIENCE = re.compile(r"세븐일레븐|씨유|(?<![A-Za-z])CU(?![A-Za-z])|지에스25|GS25|이마트24|미니스톱|위드미|편의점|무인(?:판매|매장|점|카페)", re.I)


def brand_index(name: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """상호 → 공정위 브랜드 행 번호 (-1 = 없음). survival.brand_features 와 같은 규칙(정규화 상호가 브랜드명과 같거나 3자 이상 브랜드명으로 시작)."""
    from src import survival as S
    b = S.load_brands(); lookup = dict(zip(b["nb"], b.index))
    ns = S._norm_brand(name).str.replace(r"(점|지점)$", "", regex=True)

    def match(x: str) -> int:
        for n in range(min(len(x), 25), 1, -1):
            p = x[:n]
            if p in lookup and (n >= 3 or n == len(x)):
                return lookup[p]
        return -1
    return ns.map(match), b


def brand_upjong(name: pd.Series) -> pd.Series:
    """상호가 공정위 브랜드와 맞으면 그 브랜드의 업종 → 서비스 업종 코드 (시점 무관: 업종은 이름의 정적 속성)."""
    bi, b = brand_index(name)
    out = pd.Series(np.nan, index=name.index, dtype=object); m = bi.ge(0)
    out[m] = b.loc[bi[m], "업종"].map(FTC_TO_CS).values
    return out


def map_upjong_v3(upte: pd.Series, name: pd.Series, brand_up: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(업종_코드, 업종_출처). 업태표 → (모호 업태) 키워드(확장+기존) → 브랜드 업종 보충 → 비움."""
    from src import survival as S
    code = upte.map(S.UPTE_MAP)
    src = pd.Series(np.where(code.notna(), "업태표", None), index=upte.index, dtype=object)
    nm = name.fillna(""); kw = pd.Series(np.nan, index=upte.index, dtype=object)
    for c, rx in [(c, re.compile(p, flags=re.I)) for c, p in KEYWORDS_EXTRA] + S._KW:
        hit = kw.isna() & nm.str.contains(rx); kw[hit] = c
    amb = upte.isin(S.AMBIGUOUS)
    code = code.where(~amb, kw); src = src.where(~amb, pd.Series(np.where(kw.notna(), "키워드", None), index=upte.index, dtype=object))
    code = code.mask(upte.eq("호프/통닭") & kw.eq("CS100007"), "CS100007")
    fill = code.isna() & brand_up.notna()
    code = code.where(~fill, brand_up); src = src.where(~fill, "브랜드")
    src = src.where(code.notna(), "비움")
    return code, src


# ── ⓘ 과거 개업자 성과 ────────────────────────────────────────────────────────
def prior_features(s: pd.DataFrame, coh: pd.Series, verbose: bool = True) -> pd.DataFrame:
    from scipy.spatial import cKDTree
    t0 = time.time()
    st = s[s["인허가일자"].notna()]
    closed2y = (st["폐업일자"].notna() & ((st["폐업일자"] - st["인허가일자"]).dt.days <= 730)).astype(float).to_numpy()
    tt_all = (st["인허가일자"] - T0).dt.days.to_numpy()
    has = st["x"].notna().to_numpy() & st["y"].notna().to_numpy()
    xy = st.loc[has, ["x", "y"]].to_numpy(); tree = cKDTree(xy); sp_t = tt_all[has]; sp_c = closed2y[has]
    sp_up = st.loc[has, "업종_코드"].astype(object).to_numpy(); sp_id = st.loc[has, "관리번호"].to_numpy()
    idx = s.index[coh]; tg = s.loc[idx]
    tx, ty = tg["x"].to_numpy(), tg["y"].to_numpy(); tt = (tg["인허가일자"] - T0).dt.days.to_numpy(); tup = tg["업종_코드"].astype(object).to_numpy(); tid = tg["관리번호"].to_numpy()
    cols = ["pr300_n", "pr300_rate", "pr300_up_n", "pr300_up_rate", "pr100_n", "pr100_rate"]; out = np.full((len(idx), len(cols)), np.nan)
    ok = ~np.isnan(tx) & ~np.isnan(ty) & ~np.isnan(tt)
    for a in range(0, len(idx), 20000):
        e = min(a + 20000, len(idx)); rows = np.where(ok[a:e])[0] + a
        balls = tree.query_ball_point(np.c_[tx[rows], ty[rows]], 300.0)
        for i, nb in zip(rows, balls):
            nb = np.asarray(nb, dtype=int)
            if nb.size:
                dt = tt[i] - sp_t[nb]; nb = nb[(dt >= 730) & (dt < 5 * 365) & (sp_id[nb] != tid[i])]
            if nb.size == 0:
                out[i] = [0, np.nan, 0, np.nan, 0, np.nan]; continue
            c = sp_c[nb]; dx = xy[nb, 0] - tx[i]; dy = xy[nb, 1] - ty[i]; d100 = (dx * dx + dy * dy) <= 100.0 ** 2
            same = (sp_up[nb] == tup[i]) if (tup[i] is not None and tup[i] == tup[i]) else np.zeros(nb.size, bool)
            out[i] = [nb.size, c.mean(), same.sum(), c[same].mean() if same.any() else np.nan, d100.sum(), c[d100].mean() if d100.any() else np.nan]
    P = pd.DataFrame(out, columns=cols, index=idx)
    # 같은 지번 이전 입주자 (10년 내 개업, 2년 결과 확정분)
    g = st[st["주소_키"].notna()].sort_values("인허가일자")
    site_t = {k: v for k, v in g.groupby("주소_키")["인허가일자"].apply(lambda x: (x - T0).dt.days.to_numpy()).items()}
    site_c = {k: v for k, v in g.groupby("주소_키").apply(lambda x: (x["폐업일자"].notna() & ((x["폐업일자"] - x["인허가일자"]).dt.days <= 730)).astype(float).to_numpy(), include_groups=False).items()}
    sn = np.zeros(len(idx)); sr = np.full(len(idx), np.nan)
    for i, (k, t) in enumerate(zip(tg["주소_키"].astype(object).to_numpy(), tt)):
        if k is None or k != k or t != t or k not in site_t:
            continue
        a = site_t[k]; m = (t - a >= 730) & (t - a < 10 * 365)
        if m.any():
            sn[i] = m.sum(); sr[i] = site_c[k][m].mean()
    P["prsite_n"] = sn; P["prsite_rate"] = sr
    # 집계 단위: 개업연도 Y 기준 [Y−5, Y−3] 개업분
    st2 = st.assign(closed_2y=closed2y)
    for keys, name in [(["상권_코드"], "prsg"), (["상권_코드", "업종_코드"], "prsgup"), (["자치구_코드", "업종_코드"], "prguup")]:
        parts = []
        for Y in sorted(tg["개업연도"].dropna().unique()):
            w = st2[(st2["개업연도"] >= Y - 5) & (st2["개업연도"] <= Y - 3)].groupby(keys, observed=True)["closed_2y"].agg(["size", "mean"]).reset_index(); w["개업연도"] = Y; parts.append(w)
        r = pd.concat(parts).rename(columns={"size": f"{name}_n", "mean": f"{name}_rate"})
        mg = tg[keys + ["개업연도"]].reset_index().merge(r, on=keys + ["개업연도"], how="left").set_index("index")
        P[f"{name}_n"] = mg[f"{name}_n"].reindex(idx).values; P[f"{name}_rate"] = mg[f"{name}_rate"].reindex(idx).values
    if verbose:
        print(f"  ⓘ 과거 개업자 성과 {len(P.columns)}개 ({time.time()-t0:.0f}s) | 300m 결측 {P['pr300_rate'].isna().mean():.0%} 지번 {P['prsite_rate'].isna().mean():.0%}")
    return P.reindex(s.index)


# ── ⓙ 상호 유행 ─────────────────────────────────────────────────────────────
def _ngrams(x: str, lo: int = 2, hi: int = 4) -> set[str]:
    return {x[i:i + n] for n in range(lo, hi + 1) for i in range(len(x) - n + 1)}


def trend_features(s: pd.DataFrame, coh: pd.Series, min_count: int = 100, verbose: bool = True, vocab_end_year: int = 2021) -> pd.DataFrame:
    """상호(정규화, 공백 제거, 지점 접미사 제거)의 글자 n-gram(2~4자) + 매칭 브랜드명을 '토큰'으로 보고,
    토큰별 서울 개업 수의 직전 1년 vs 그 전 1년 증가율(log 차)과 토큰이 처음 나타난 뒤 지난 날수를 센다 → 유행 업종(탕후루·마라탕류) 탐지.
    토큰 사전은 vocab_end_year 이전 개업 가게(학습 코호트)에서만 만든다(min_count 회 이상, 토큰별 30곳 이상). 가게별 값은 그 가게 개업일 이전 개업만 센다.
    (2026-12-08: 사전을 전체 기간에서 만들면 '나중에 흔해질 토큰'이 미리 들어가는 약한 누수 — 데이터분석팀 지적.)"""
    t0 = time.time()
    base = s["상호_정규화"].fillna("").str.replace(r"[^가-힣a-z0-9]", "", regex=True)
    bi, b = brand_index(s["사업장명"]); bn = pd.Series(np.nan, index=s.index, dtype=object); m = bi.ge(0); bn[m] = ("brand:" + b.loc[bi[m], "nb"]).values
    tt = (s["인허가일자"] - T0).dt.days
    pre = (s["개업연도"] <= vocab_end_year).to_numpy()
    from collections import Counter
    cnt = Counter()
    for x, p in zip(base, pre):
        if p and len(x) >= 2:
            cnt.update(_ngrams(x))
    vocab = {w for w, c in cnt.items() if c >= min_count}
    # 토큰별 개업일 배열 (전체 가게 — 가게별 집계는 개업일 이전만 세므로 안전), 사전 포함 여부는 vocab_end_year 이전 등장 수로 판정
    per, per_pre = {}, Counter()
    for x, bw, t, p in zip(base, bn, tt, pre):
        if t != t:
            continue
        ws = (_ngrams(x) & vocab) if len(x) >= 2 else set()
        if isinstance(bw, str):
            ws.add(bw)
        for w in ws:
            per.setdefault(w, []).append(t)
            if p:
                per_pre[w] += 1
    arrs = {w: np.sort(np.asarray(v)) for w, v in per.items() if per_pre[w] >= 30}
    idx = s.index[coh]; out = np.full((len(idx), 6), np.nan)
    for i, (x, bw, t) in enumerate(zip(base[idx], bn[idx], tt[idx])):
        if t != t:
            continue
        cand = [w for w in (_ngrams(x) if len(x) >= 2 else set()) if w in arrs]; gmax, nmax, amin, n = np.nan, 0, np.nan, 0
        for w in cand:
            a = arrs[w]; k0, k1, k2 = np.searchsorted(a, [t - 730, t - 365, t]); n12, n12p = k2 - k1, k1 - k0
            if n12 >= 20:
                g = np.log1p(n12) - np.log1p(n12p); gmax = g if gmax != gmax else max(gmax, g)
            nmax = max(nmax, n12); age = t - a[0]
            if age > 0:
                amin = age if amin != amin else min(amin, age)
            n += 1
        out[i, :4] = [n, gmax, nmax, amin]
        if isinstance(bw, str) and bw in arrs:
            a = arrs[bw]; k0, k1, k2 = np.searchsorted(a, [t - 730, t - 365, t]); out[i, 4] = np.log1p(k2 - k1) - np.log1p(k1 - k0); out[i, 5] = t - a[0]
    T = pd.DataFrame(out, columns=["tr_n_tokens", "tr_growth_max", "tr_n12_max", "tr_age_min", "tr_brand_growth", "tr_brand_age"], index=idx)
    if verbose:
        print(f"  ⓙ 상호 유행 ({time.time()-t0:.0f}s) | n-gram 토큰 {len(arrs):,}개 | 토큰 있는 가게 {(T['tr_n_tokens'] > 0).mean():.0%} | 증가율 계산 {T['tr_growth_max'].notna().mean():.0%} | 브랜드 토큰 {T['tr_brand_growth'].notna().mean():.0%}")
    return T.reindex(s.index)


# ── ⓚ 개별공시지가 ──────────────────────────────────────────────────────────
_LAND = {}


def _land_year(y: int) -> pd.DataFrame | None:
    """연도 y 의 필지별 공시지가 (key = '구 동 본번-부번'). 원본은 연도별 CSV 를 읽어 1월 기준·정수 번지만 남겼다; 공유본은 그 결과의 요약본을 읽는다."""
    if not LAND_SLIM.exists():
        return None
    if "slim" not in _LAND:
        _LAND["slim"] = pd.read_parquet(LAND_SLIM); _LAND["med"] = pd.read_parquet(LAND_MED)
    d = _LAND["slim"]; d = d[d["year"] == y]
    return d[["key", "시군구명", "법정동명", "price"]].reset_index(drop=True) if len(d) else None


def _land_medians(y: int):
    """연도 y 의 법정동·자치구 공시지가 중앙값 (전체 필지 기준, 미리 계산)."""
    m = _LAND["med"]; m = m[m["year"] == y]
    return m[m["level"] == "dong"].set_index(["시군구명", "법정동명"])["price"], m[m["level"] == "gu"].set_index("시군구명")["price"]


def landprice_features(s: pd.DataFrame, coh: pd.Series, verbose: bool = True) -> pd.DataFrame:
    t0 = time.time(); idx = s.index[coh]; tg = s.loc[idx, ["주소_키", "개업연도"]]
    years = sorted(tg["개업연도"].dropna().astype(int).unique()); need = sorted({y - k for y in years for k in (1, 2, 4)})
    land = {}
    for y in need:
        d = _land_year(y)
        if d is not None:
            land[y] = d
    if not land:
        if verbose: print("  ⓚ 공시지가 파일 없음 → 건너뜀")
        return pd.DataFrame(index=s.index)
    F = pd.DataFrame(index=idx)
    for Y in years:
        rows = tg.index[tg["개업연도"] == Y]; k = tg.loc[rows, "주소_키"]
        def price(y):
            return k.map(land[y].set_index("key")["price"]) if y in land else pd.Series(np.nan, index=rows)
        p1, p2, p4 = price(Y - 1), price(Y - 2), price(Y - 4)
        F.loc[rows, "lp_log"] = np.log(p1)
        F.loc[rows, "lp_yoy"] = p1 / p2 - 1
        F.loc[rows, "lp_3y"] = p1 / p4 - 1
        if (Y - 1) in land:
            dong_med, gu_med = _land_medians(Y - 1)
            parts = k.str.extract(r"^(\S+구)\s+(\S+?)\s+\S+$"); gu, dong = parts[0], parts[1]
            dm = pd.Series([dong_med.get((a, b_), np.nan) for a, b_ in zip(gu, dong)], index=rows); gm = gu.map(gu_med)
            F.loc[rows, "lp_rel_dong"] = p1 / dm; F.loc[rows, "lp_rel_gu"] = p1 / gm; F.loc[rows, "lp_dong_log"] = np.log(dm)
            if (Y - 2) in land:
                dm2, _ = _land_medians(Y - 2)
                F.loc[rows, "lp_dong_yoy"] = dm / pd.Series([dm2.get((a, b_), np.nan) for a, b_ in zip(gu, dong)], index=rows) - 1
    if verbose:
        print(f"  ⓚ 공시지가 {len(F.columns)}개 ({time.time()-t0:.0f}s) | 매칭 {F['lp_log'].notna().mean():.0%} | 연도 {min(land)}~{max(land)}")
    return F.reindex(s.index)


# ── ⓛ 건축물대장 표제부 ───────────────────────────────────────────────────────
def building_features(s: pd.DataFrame, coh: pd.Series, verbose: bool = True) -> pd.DataFrame:
    if not BLD_CSV.exists():
        if verbose: print("  ⓛ 건축물대장 CSV 없음 → 건너뜀")
        return pd.DataFrame(index=s.index)
    t0 = time.time()
    b = pd.read_csv(BLD_CSV, dtype=str, usecols=["SGG_CD_NM", "STDG_CD_NM", "PLOT_SE_CD_NM", "MN_LOTNO", "SUB_LOTNO", "LDGR_KIND_CD_NM", "GFA", "MN_USG_CD_NM", "GRND_NOFL", "UDGD_NOFL", "HG", "PSNGR_ELVTR_CNT", "HO_CNT", "USE_APRV_YMD"])
    bon = pd.to_numeric(b["MN_LOTNO"], errors="coerce"); bu = pd.to_numeric(b["SUB_LOTNO"], errors="coerce").fillna(0)
    ok = bon.notna() & b["SGG_CD_NM"].notna() & b["STDG_CD_NM"].notna(); b = b[ok].copy(); bon = bon[ok].astype(int); bu = bu[ok].astype(int)
    b["key"] = b["SGG_CD_NM"].str.replace("서울특별시 ", "", regex=False).str.strip() + " " + b["STDG_CD_NM"].str.strip() + " " + np.where(b["PLOT_SE_CD_NM"].eq("산"), "산", "") + bon.astype(str) + np.where(bu > 0, "-" + bu.astype(str), "")
    for c in ("GFA", "GRND_NOFL", "UDGD_NOFL", "HG", "PSNGR_ELVTR_CNT", "HO_CNT"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b["apr"] = (pd.to_datetime(b["USE_APRV_YMD"], errors="coerce") - T0).dt.days
    b["jiphap"] = b["LDGR_KIND_CD_NM"].eq("집합건축물").astype(float)
    groups = {k: g for k, g in b.groupby("key")}
    idx = s.index[coh]; tg = s.loc[idx]; tt = (tg["인허가일자"] - T0).dt.days.to_numpy()
    cols = ["bld_n", "bld_gfa_log", "bld_floors_max", "bld_under_max", "bld_height_max", "bld_elev_sum", "bld_ho_sum", "bld_age_years", "bld_newest_years", "bld_jiphap"]
    out = np.full((len(idx), len(cols)), np.nan); usage = np.full(len(idx), None, dtype=object)
    for i, (k, t) in enumerate(zip(tg["주소_키"].astype(object).to_numpy(), tt)):
        g = groups.get(k) if isinstance(k, str) else None
        if g is None or t != t:
            continue
        g = g[g["apr"].isna() | (g["apr"] <= t)]                      # 개업일 이전 사용승인(또는 승인일 미상)만
        if not len(g):
            out[i, 0] = 0; continue
        apr = g["apr"].dropna()
        out[i] = [len(g), np.log1p(g["GFA"].sum()), g["GRND_NOFL"].max(), g["UDGD_NOFL"].max(), g["HG"].max(), g["PSNGR_ELVTR_CNT"].sum(), g["HO_CNT"].sum(),
                  (t - apr.min()) / 365.25 if len(apr) else np.nan, (t - apr.max()) / 365.25 if len(apr) else np.nan, g["jiphap"].mean()]
        usage[i] = g.loc[g["GFA"].idxmax(), "MN_USG_CD_NM"] if g["GFA"].notna().any() else None
    B = pd.DataFrame(out, columns=cols, index=idx); B["bld_usage"] = usage
    if verbose:
        print(f"  ⓛ 건축물대장 {len(cols)+1}개 ({time.time()-t0:.0f}s) | 지번 매칭 {(B['bld_n'] > 0).mean():.0%} | 주용도 상위 {B['bld_usage'].value_counts().head(4).to_dict()}")
    return B.reindex(s.index)


# ── ⓜ 지하철 승하차 (역별 월 시간대별, CardSubwayTime 2019-01~) ───────────────
SUBWAY_CSV = L.AUX / "CardSubwayTime.csv"          # 월별 승하차 (공유본에는 없음 — 채택 모델이 쓰지 않는 블록)
SUBWAY_MASTER = L.AUX / "subwayStationMaster.csv"


def _norm_station(s: pd.Series) -> pd.Series:
    return s.fillna("").str.replace(r"\(.*?\)", "", regex=True).str.replace(r"\s+|역$", "", regex=True)


def subway_features(s: pd.DataFrame, coh: pd.Series, verbose: bool = True) -> pd.DataFrame:
    """가게 최근접 역(마스터 좌표)의 개업 직전 3개월 승하차: 일평균 승하차, 하차/승차, 전년 동기 대비, 출근(07~09)·저녁(18~21)·심야(22~23) 비중.
    월 단위 자료라 개업 월은 제외(개업 전 정보만). 2019-04 이전 개업은 결측."""
    if not SUBWAY_CSV.exists():
        if verbose: print("  ⓜ 지하철 승하차 CSV 없음 → 건너뜀")
        return pd.DataFrame(index=s.index)
    import geopandas as gpd
    t0 = time.time()
    a = pd.read_csv(SUBWAY_CSV, dtype=str); a["st"] = _norm_station(a["STTN"])
    hr = {c: int(re.match(r"HR_(\d+)_GET", c).group(1)) for c in a.columns if re.match(r"HR_\d+_GET_(ON|OFF)_NOPE", c)}
    for c in hr: a[c] = pd.to_numeric(a[c], errors="coerce").fillna(0)
    on = [c for c in hr if "GET_ON" in c]; off = [c for c in hr if "GET_OFF" in c]
    a["on"] = a[on].sum(axis=1); a["off"] = a[off].sum(axis=1); a["tot"] = a["on"] + a["off"]
    a["morn"] = a[[c for c in hr if hr[c] in (7, 8, 9)]].sum(axis=1); a["eve"] = a[[c for c in hr if hr[c] in (18, 19, 20, 21)]].sum(axis=1); a["night"] = a[[c for c in hr if hr[c] in (22, 23)]].sum(axis=1)
    g = a.groupby(["st", "USE_MM"])[["on", "off", "tot", "morn", "eve", "night"]].sum()          # 환승역은 노선 합
    mi = {k: i for i, k in enumerate(sorted(g.index.get_level_values("USE_MM").unique()))}          # 월 → 인덱스
    months = sorted(mi); tbl = {st: grp.droplevel("st") for st, grp in g.groupby(level="st")}
    days = {m: pd.Period(m, "M").days_in_month for m in months}
    m = pd.read_csv(SUBWAY_MASTER, dtype=str); m["st"] = _norm_station(m["BLDN_NM"]); m = m[m["st"].isin(tbl)].drop_duplicates("st")
    gm = gpd.GeoDataFrame(m, geometry=gpd.points_from_xy(m["LOT"].astype(float), m["LAT"].astype(float)), crs="EPSG:4326").to_crs(5181)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[gm.geometry.x, gm.geometry.y]); names = gm["st"].to_numpy()
    idx = s.index[coh]; tg = s.loc[idx]; ok = tg["x"].notna() & tg["y"].notna() & tg["인허가일자"].notna()
    dist, near = tree.query(np.c_[tg.loc[ok, "x"], tg.loc[ok, "y"]])
    cols = ["sw_daily", "sw_off_on", "sw_yoy", "sw_morning", "sw_evening", "sw_night"]; out = np.full((len(idx), len(cols)), np.nan)
    open_m = tg["인허가일자"].dt.to_period("M")
    for row, (i, st, pm) in enumerate(zip(np.where(ok)[0], names[near], open_m[ok])):
        t = tbl[st]; ms = [str(pm - k) for k in (3, 2, 1)]; ms = [x.replace("-", "") for x in ms]; prev = [str(pm - k).replace("-", "") for k in (15, 14, 13)]
        cur = t.reindex(ms).dropna(); 
        if len(cur) < 3: continue
        tot = cur["tot"].sum(); d = sum(days[x] for x in ms)
        py = t.reindex(prev).dropna(); yoy = tot / py["tot"].sum() - 1 if len(py) == 3 and py["tot"].sum() > 0 else np.nan
        out[i] = [tot / d, cur["off"].sum() / max(cur["on"].sum(), 1), yoy, cur["morn"].sum() / max(tot, 1), cur["eve"].sum() / max(tot, 1), cur["night"].sum() / max(tot, 1)]
    F = pd.DataFrame(out, columns=cols, index=idx)
    if verbose:
        print(f"  ⓜ 지하철 승하차 {len(cols)}개 ({time.time()-t0:.0f}s) | 역 {len(tbl)}개·월 {len(months)} | 값 있는 가게 {F['sw_daily'].notna().mean():.0%} (2019-04 이후 개업만)")
    return F.reindex(s.index)
