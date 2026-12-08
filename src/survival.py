"""② 가게 생존 모델 — 데이터 구축 (IDEA.md §13-1 M3).

흐름
  build_stores()  : 행안부 인허가(일반음식점 072404 + 휴게음식점 072405) → 가게 테이블 (날짜·좌표 5181·상권 매핑·업종 매핑·주소 키)
                    → data/processed/stores_localdata_v2.parquet
  build(version)  : 가게 테이블 → 코호트 라벨 + 피처 블록 → data/processed/survival_{version}.parquet (+ _spec.json)
                    ⓐ 가게 속성·상호 파생  ⓑ 자리 이력(같은 지번 site_* / 같은 호·층 unit_*)  ⓒ 개업 분기 상권 컨텍스트(features_ind_v1)
                    ⓓ 국지 경쟁(개업일에 영업 중이던 이웃)  ⓔ 개업 시기
                    ⓕ 층·호 (주소 문자열 파싱, v2)  ⓖ 프랜차이즈 브랜드 (공정위 정보공개서 목록 매칭, v2)
  v1 (2026-11-15): ⓐ~ⓔ. v2 (2026-11-19): + ⓕⓖ, unit_* 자리 이력, 승계 체인 라벨 y_*_cn / y_*_cu (아래 참조)
  v3 (2026-12-01): + ⓗ 업종 매핑 보강·편의점 제외(stores_localdata_v3) ⓘ 과거 개업자 성과 ⓙ 상호 유행 ⓚ 개별공시지가 ⓛ 건축물대장 — src/survival_ext.py
누수 규칙: 모든 피처는 **개업일(인허가일) 이전 정보만**. 이웃 가게의 개·폐업도 개업일 이전만 센다.
        LASTMODTS·영업상태·폐업일자는 라벨에만 쓴다. 승계(후속 인허가) 정보도 라벨에만 쓴다.
라벨 변형 (v2): 폐업 뒤 같은 호·층 단위에 ±90일 내 후속 인허가가 있고 상호가 같으면(cn) / 업태가 같으면(cu) 같은 사업이 이어진 것으로 보고
        후속 가게의 폐업일까지 체인을 따라간 '사업 종료일'로 라벨을 다시 계산한다. 원 라벨 y_* 는 그대로 둔다.
"""
from __future__ import annotations

import json
import re
from datetime import date

import numpy as np
import pandas as pd

from src import loader as L

RAW = L.ROOT / "data" / "external" / "localdata"
STORES_OUT = L.PROCESSED / "stores_localdata_v2.parquet"
STORES_V3 = L.PROCESSED / "stores_localdata_v3.parquet"             # v3: 업종 매핑 보강(키워드·브랜드)·편의점 제외 (src/survival_ext.py)
VERSION = "v1"                                                     # load() 기본값. v2 = 층·호·브랜드·승계 라벨 추가본
OUT = L.PROCESSED / f"survival_{VERSION}.parquet"
SPEC = L.PROCESSED / f"survival_{VERSION}_spec.json"
FTC_CSV = L.AUX / "franchise_brands.csv"                                   # 공정위 정보공개서 목록 (원 저장소 src/collect/ftc_franchise.py 로 수집)
FOOD_UPJONG = {"한식", "기타 외식", "커피", "치킨", "일식", "분식", "주점", "중식", "서양식", "제과제빵", "피자", "기타 외국식", "패스트푸드",
               "음료 (커피 외)", "아이스크림/빙수"}
SUCC_WINDOW = (-90, 90)                                             # 승계 판정: 후속 인허가일 − 폐업일 (일)
BIG_SITE = 400                                                      # 이보다 가게가 많은 지번(대형 상가)은 호 일치만 승계로 인정
SERVICES = {"LOCALDATA_072404": "일반음식점", "LOCALDATA_072405": "휴게음식점"}
HORIZONS = {"1y": 365, "2y": 730, "3y": 1096}
SPLIT = {"train": [2021], "val": [2022], "test": [2023]}           # 개업 연도 기준
COHORT_YEARS = (2015, 2024)                                        # 저장 범위 (상권 컨텍스트는 2021~ 만 존재)
NEAR_SANGGWON_M = 300

KEEP = {"MGTNO": "관리번호", "APVPERMYMD": "인허가일자", "TRDSTATENM": "영업상태", "DCBYMD": "폐업일자", "SITEAREA": "면적",
        "SITEWHLADDR": "지번주소", "RDNWHLADDR": "도로명주소", "BPLCNM": "사업장명", "UPTAENM": "업태", "X": "x_5174", "Y": "y_5174",
        "LASTMODTS": "최종수정", "MULTUSNUPSOYN": "다중이용업소", "BDNGOWNSENM": "건물소유구분", "TRDPJUBNSENM": "영업장주변구분"}

# ── 업태 → 서비스 업종 코드 ───────────────────────────────────────────────────
UPTE_MAP = {  # 명확한 것
    "한식": "CS100001", "식육(숯불구이)": "CS100001", "냉면집": "CS100001", "탕류(보신용)": "CS100001",
    "중국식": "CS100002",
    "일식": "CS100003", "횟집": "CS100003", "복어취급": "CS100003",
    "경양식": "CS100004", "패밀리레스트랑": "CS100004", "외국음식전문점(인도,태국등)": "CS100004",
    "패스트푸드": "CS100006",
    "분식": "CS100008", "김밥(도시락)": "CS100008",
    "호프/통닭": "CS100009", "정종/대포집/소주방": "CS100009", "감성주점": "CS100009", "라이브카페": "CS100009",
    "커피숍": "CS100010", "다방": "CS100010", "전통찻집": "CS100010", "떡카페": "CS100010", "아이스크림": "CS100010",
}
AMBIGUOUS = {"기타", "기타 휴게음식점", "일반조리판매", "뷔페식"}     # 상호 키워드로 판별, 못 하면 NaN
EXCLUDE = {"출장조리", "키즈카페", "편의점", "백화점", "푸드트럭", "철도역구내", "유원지", "극장", "관광호텔", "고속도로"}
UP_NAME = {"CS100001": "한식음식점", "CS100002": "중식음식점", "CS100003": "일식음식점", "CS100004": "양식음식점", "CS100005": "제과점",
           "CS100006": "패스트푸드점", "CS100007": "치킨전문점", "CS100008": "분식전문점", "CS100009": "호프-간이주점", "CS100010": "커피-음료"}
# 키워드 → 업종 (앞에서부터 먼저 맞는 것). 치킨을 한식보다 먼저, 일식(우동)을 분식보다 먼저.
KEYWORDS = [
    ("CS100007", r"치킨|통닭|닭강정|chicken|bhc|bbq|교촌|굽네|네네"),
    ("CS100005", r"베이커리|빵|제과|케이크|케익|도넛|도너츠|bakery|마카롱|쿠키|타르트|브레드|bread"),
    ("CS100010", r"커피|카페|cafe|coffee|다방|로스터|빙수|디저트|dessert|차\b|티하우스|tea|주스|juice|스무디|음료|베이글|와플|크로플|브루"),
    ("CS100006", r"피자|버거|햄버거|pizza|burger|샌드위치|서브웨이|타코|핫도그|맘스터치|롯데리아|맥도날드|kfc|파파존스|도미노"),
    ("CS100003", r"초밥|스시|라멘|라면집|우동|돈까스|돈가스|오마카세|일식|사케|이자카야|소바|텐동|규동|덮밥|횟집|참치|회\b|sushi"),
    ("CS100002", r"중국|중화|마라|짬뽕|짜장|훠궈|양꼬치|딤섬|탕수육|반점|차이나|china"),
    ("CS100009", r"펍|pub|\bbar\b|바\b|주점|포차|술집|맥주|호프|hof|와인|wine|소주|막걸리|이자카야|라운지|lounge|비어|beer|칵테일"),
    ("CS100008", r"떡볶이|분식|김밥|만두|도시락|토스트|컵밥|순대"),
    ("CS100004", r"파스타|스테이크|이탈리|브런치|양식|레스토랑|키친|kitchen|bistro|비스트로|그릴|grill|다이닝|dining|쌀국수|포\b|베트남|태국|인도|커리|카레|멕시"),
    ("CS100001", r"식당|국밥|김치|찌개|한식|삼겹|고기|갈비|곱창|족발|보쌈|국수|칼국수|냉면|백반|해장|순대|닭갈비|쭈꾸미|낙지|전골|감자탕|설렁탕|곰탕|곰장어|막창|대창|한우|정육|불고기|비빔밥|두부|보리밥|추어탕|삼계탕|한정식|밥집|반찬|죽"),
]
_KW = [(code, re.compile(p, flags=re.I)) for code, p in KEYWORDS]


def _norm_name(s: pd.Series) -> pd.Series:
    return (s.fillna("").str.replace(r"[\(\[（].*?[\)\]）]", "", regex=True).str.replace(r"\s+", "", regex=True)
            .str.replace(r"(주식회사|\(주\)|㈜|유한회사)", "", regex=True).str.replace(r"(점|지점)$", "", regex=True).str.lower())


def _addr_key(s: pd.Series) -> pd.Series:
    """지번주소 → '구 동 번지' 키. 층·건물명·괄호 제거."""
    a = s.fillna("").str.replace(r"[\(\[（].*?[\)\]）]", "", regex=True)
    m = a.str.extract(r"^서울특별시\s+(\S+구)\s+(\S+?)\s+(산?\s?\d+(?:-\d+)?)")
    key = m[0] + " " + m[1] + " " + m[2].str.replace(" ", "", regex=False)
    return key.where(m[0].notna(), a.str.split().str[:4].str.join(" ").where(a.ne(""), None))


def map_upjong(upte: pd.Series, name: pd.Series) -> pd.Series:
    code = upte.map(UPTE_MAP)
    kw = pd.Series(np.nan, index=upte.index, dtype=object)
    nm = name.fillna("")
    for c, rx in _KW:
        hit = kw.isna() & nm.str.contains(rx)
        kw[hit] = c
    amb = upte.isin(AMBIGUOUS)
    code = code.where(~amb, kw)
    # 호프/통닭인데 치킨 키워드면 치킨전문점
    code = code.mask(upte.eq("호프/통닭") & kw.eq("CS100007"), "CS100007")
    return code


# ── 1. 가게 테이블 ─────────────────────────────────────────────────────────────
def build_stores(verbose: bool = True, version: str = "v2") -> pd.DataFrame:
    import geopandas as gpd

    frames = []
    for svc, nm in SERVICES.items():
        d = pd.read_csv(RAW / f"{svc}.csv", dtype=str, keep_default_na=False, usecols=list(KEEP)).replace("", np.nan).rename(columns=KEEP)
        d["출처"] = nm
        frames.append(d)
    s = pd.concat(frames, ignore_index=True).drop_duplicates("관리번호")
    for c in ("인허가일자", "폐업일자"):
        s[c] = pd.to_datetime(s[c].str.slice(0, 10), errors="coerce")
    for c in ("면적", "x_5174", "y_5174"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    s["폐업"] = s["영업상태"].eq("폐업")
    s["영업일수"] = (s["폐업일자"] - s["인허가일자"]).dt.days
    s["개업연도"] = s["인허가일자"].dt.year
    s["개업분기"] = s["인허가일자"].dt.year.astype("Int64").astype(str) + s["인허가일자"].dt.quarter.astype("Int64").astype(str)
    s["상호_정규화"] = _norm_name(s["사업장명"])
    s["주소_키"] = _addr_key(s["지번주소"])
    s["업종_코드"] = map_upjong(s["업태"], s["사업장명"])
    s["분석대상"] = ~s["업태"].isin(EXCLUDE) & s["인허가일자"].notna()
    if version in ("v3", "v4"):                                                # ⓗ 업종 매핑 보강 + 편의점 제외 (src/survival_ext.py)
        from src import survival_ext as X
        s["업종_코드"], s["업종_출처"] = X.map_upjong_v3(s["업태"], s["사업장명"], X.brand_upjong(s["사업장명"]))
        s["편의점"] = s["사업장명"].fillna("").str.contains(X.CONVENIENCE)
        s["분석대상"] &= ~s["편의점"]
        if verbose: print(f"  ⓗ 업종 출처 {s['업종_출처'].value_counts().to_dict()} | 편의점 제외 {s['편의점'].sum():,}")
    # 좌표 → 5181, 상권 매핑
    m = s["x_5174"].gt(0) & s["y_5174"].gt(0)
    area = L.read_area_shp("영역-상권")[["상권_코드", "상권_구분_코드", "자치구_코드", "행정동_코드", "geometry"]]
    g = gpd.GeoDataFrame(s.loc[m, ["관리번호"]], geometry=gpd.points_from_xy(s.loc[m, "x_5174"], s.loc[m, "y_5174"]), crs="EPSG:5174").to_crs(area.crs)
    s.loc[m, "x"], s.loc[m, "y"] = g.geometry.x.values, g.geometry.y.values
    w = gpd.sjoin(g, area, how="left", predicate="within"); w = w[~w.index.duplicated()]
    n = gpd.sjoin_nearest(g, area[["상권_코드", "geometry"]].rename(columns={"상권_코드": "최근접_상권_코드"}), distance_col="최근접_거리_m"); n = n[~n.index.duplicated()]
    s.loc[m, "상권_코드_within"] = w["상권_코드"].values
    s.loc[m, "최근접_상권_코드"] = n["최근접_상권_코드"].values
    s.loc[m, "최근접_거리_m"] = n["최근접_거리_m"].values
    s["상권_코드"] = s["상권_코드_within"].where(s["상권_코드_within"].notna(), s["최근접_상권_코드"].where(s["최근접_거리_m"] <= NEAR_SANGGWON_M))
    meta = area.drop(columns="geometry").drop_duplicates("상권_코드")
    s = s.merge(meta, on="상권_코드", how="left")
    out_path = STORES_V3 if version in ("v3", "v4") else STORES_OUT
    s.to_parquet(out_path, index=False)
    if verbose:
        print(f"가게 테이블 {len(s):,}행 → {out_path.name} | 출처 {s['출처'].value_counts().to_dict()} | 좌표 {m.mean():.1%} | 상권(300m) {s['상권_코드'].notna().mean():.1%} | 업종 매핑 {s['업종_코드'].notna().mean():.1%}")
    return s


# ── 2. 피처 블록 ───────────────────────────────────────────────────────────────
def name_features(s: pd.DataFrame) -> pd.DataFrame:
    nm = s["사업장명"].fillna("")
    f = pd.DataFrame(index=s.index)
    f["nm_len"] = nm.str.len()
    f["nm_hangul"] = nm.str.count(r"[가-힣]") / f["nm_len"].clip(lower=1)
    f["nm_latin"] = nm.str.count(r"[A-Za-z]") / f["nm_len"].clip(lower=1)
    f["nm_digit"] = nm.str.contains(r"\d").astype(int)
    f["nm_branch"] = nm.str.contains(r"(점|지점)\s*$|\S+점\)?$").astype(int)
    f["nm_paren"] = nm.str.contains(r"[\(（]").astype(int)
    f["nm_corp"] = nm.str.contains(r"주식회사|\(주\)|㈜|유한회사|협동조합").astype(int)
    f["nm_words"] = nm.str.split().str.len()
    # 시간 인식 동일 상호 수: 이 가게 개업일 이전에 서울에서 같은 정규화 상호로 문 연 가게 수
    order = s.sort_values("인허가일자")
    f["nm_same_before"] = order.groupby("상호_정규화").cumcount().reindex(s.index)
    f.loc[s["상호_정규화"].eq(""), "nm_same_before"] = np.nan
    f["nm_franchise_like"] = (f["nm_same_before"] >= 10).astype(int)
    return f


def site_history(s: pd.DataFrame, key: str = "주소_키", prefix: str = "site_") -> pd.DataFrame:
    """같은 자리 키(key)에서 이 가게보다 먼저 개업한 가게들의 이력 (개업일 이전 정보만).
    key='주소_키'(지번) → site_*, key='unit_key'(호·층까지) → unit_*."""
    o = s.sort_values([key, "인허가일자"]).copy()
    g = o.groupby(key, sort=False)
    o["n_prior"] = g.cumcount()
    o["prev_open"] = g["인허가일자"].shift(1)
    o["prev_close"] = g["폐업일자"].shift(1)
    o["prev_upte"] = g["업태"].shift(1)
    o["prev_up"] = g["업종_코드"].shift(1)
    f = pd.DataFrame(index=o.index)
    f[f"{prefix}n_prior"] = o["n_prior"]
    closed_before = o["prev_close"].notna() & (o["prev_close"] <= o["인허가일자"])
    f[f"{prefix}prev_dur_days"] = ((o["prev_close"] - o["prev_open"]).dt.days).where(closed_before)
    f[f"{prefix}gap_days"] = ((o["인허가일자"] - o["prev_close"]).dt.days).where(closed_before)
    f[f"{prefix}prev_overlap"] = (o["prev_open"].notna() & ~closed_before).astype(int)          # 이전 가게가 개업 시점에 아직 영업(다른 층 등)
    f[f"{prefix}prev_same_upte"] = (o["prev_upte"].notna() & (o["prev_upte"] == o["업태"])).astype(int)
    f[f"{prefix}prev_same_up"] = (o["prev_up"].notna() & (o["prev_up"] == o["업종_코드"])).astype(int)
    # 같은 자리에서 개업일 이전 5년간 폐업 건수 (회전율)
    o["_open_days"] = (o["인허가일자"] - pd.Timestamp("1990-01-01")).dt.days
    o["_close_days"] = (o["폐업일자"] - pd.Timestamp("1990-01-01")).dt.days
    cnt = np.zeros(len(o))
    for _, idx in g.indices.items():
        if len(idx) < 2:
            continue
        od = o["_open_days"].values[idx]; cd = o["_close_days"].values[idx]
        for k in range(len(idx)):
            cnt[idx[k]] = np.sum((cd < od[k]) & (cd >= od[k] - 5 * 365))
    f[f"{prefix}closures_5y"] = cnt
    f.loc[o[key].isna(), :] = np.nan
    return f.reindex(s.index)


# ── ⓕ 층·호 (주소 문자열) ─────────────────────────────────────────────────────
def parse_unit(addr: pd.Series) -> pd.DataFrame:
    """'… 1층 101호', '지하1층', '1,2층' 등에서 층·호·동을 뽑는다. 못 찾으면 NaN."""
    a = addr.fillna("")
    f = pd.DataFrame(index=a.index)
    base = a.str.contains(r"지하|\bB\s*\d+\s*(?:층|호)|지\s*\d+\s*층", regex=True)
    fl = a.str.extract(r"((?:\d+\s*[,~\-·]\s*)*\d+)\s*층")[0]
    nums = fl.dropna().str.findall(r"\d+").map(lambda l: [int(x) for x in l])
    f["floor_min"] = nums.map(min).reindex(a.index).astype(float)
    f["floor_n"] = nums.map(len).reindex(a.index).astype(float)
    bn = a.str.extract(r"지하\s*(\d+)\s*층")[0].astype(float)
    f.loc[base, "floor_min"] = -bn.where(bn.notna(), 1.0)[base]
    f.loc[base & f["floor_n"].isna(), "floor_n"] = 1.0
    f["basement"] = base.astype(int)
    f["ho"] = a.str.extract(r"([A-Za-z]?\d+(?:[,~\-·]\d+)*)\s*호")[0]
    f["dong"] = a.str.extract(r"(\d+)\s*동(?!\d)")[0]
    return f


def unit_features(s: pd.DataFrame) -> pd.DataFrame:
    """지번주소 우선, 없으면 도로명주소에서 층·호. unit_key = 주소_키 + 호(있으면) 또는 층(있으면)."""
    p1, p2 = parse_unit(s["지번주소"]), parse_unit(s["도로명주소"])
    p = p1.copy()
    m = p1["floor_min"].isna() & p2["floor_min"].notna()
    p.loc[m, ["floor_min", "floor_n", "basement"]] = p2.loc[m, ["floor_min", "floor_n", "basement"]]
    m = p1["ho"].isna() & p2["ho"].notna()
    p.loc[m, ["ho", "dong"]] = p2.loc[m, ["ho", "dong"]]
    f = pd.DataFrame(index=s.index)
    f["floor_min"], f["floor_n"], f["basement"] = p["floor_min"], p["floor_n"], p["basement"]
    f["has_floor"] = p["floor_min"].notna().astype(int)
    f["has_ho"] = p["ho"].notna().astype(int)
    f["ho_key"] = p["ho"].fillna("").str.upper()
    f["dong_key"] = p["dong"].fillna("")
    sub = np.where(f["ho_key"].ne(""), "h" + f["ho_key"], np.where(p["floor_min"].notna(), "f" + p["floor_min"].fillna(0).astype(int).astype(str), ""))
    f["unit_key"] = (s["주소_키"] + "|" + pd.Series(sub, index=s.index)).where(s["주소_키"].notna())
    return f


# ── ⓖ 프랜차이즈 브랜드 (공정위 정보공개서 목록) ─────────────────────────────
def _norm_brand(s: pd.Series) -> pd.Series:
    return (s.fillna("").str.replace(r"[\(\[（].*?[\)\]）]", "", regex=True).str.replace(r"(주식회사|\(주\)|㈜|유한회사)", "", regex=True)
            .str.replace(r"[\s\.\-_'’&·,/!×]+", "", regex=True).str.lower())


def load_brands() -> pd.DataFrame:
    b = pd.read_csv(FTC_CSV, dtype=str, parse_dates=["최초등록일"])
    b["nb"] = _norm_brand(b["브랜드명"])
    b = b[b["업종"].isin(FOOD_UPJONG) & b["nb"].str.len().ge(2)].sort_values("최초등록일").drop_duplicates("nb").reset_index(drop=True)
    return b


def brand_features(s: pd.DataFrame) -> pd.DataFrame:
    """상호 → 브랜드 매칭 (정규화 상호가 브랜드명과 같거나, 3자 이상 브랜드명으로 시작: '메가엠지씨커피 송정역점').
    fr_match = 브랜드가 이 가게 개업일 이전에 공정위에 등록돼 있었음(엄격). fr_n_before / fr_closed_before = 같은 브랜드의 서울 가게 중
    개업일 이전에 문 연 수 / 그중 개업일 이전에 이미 닫은 수 (시간 인식, 누수 없음).
    주의: 브랜드 목록은 2026-11 스냅샷 → 그 사이 사라진 브랜드는 목록에 없을 수 있음(생존 편향 가능, MEMORY 참조)."""
    b = load_brands()
    lookup = dict(zip(b["nb"], b.index))
    ns = _norm_brand(s["사업장명"]).str.replace(r"(점|지점)$", "", regex=True)

    def match(x: str) -> int:
        for n in range(min(len(x), 25), 1, -1):
            p = x[:n]
            if p in lookup and (n >= 3 or n == len(x)):
                return lookup[p]
        return -1

    bi = ns.map(match)
    f = pd.DataFrame(index=s.index)
    m = bi.ge(0)
    reg = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]"); reg[m] = b.loc[bi[m], "최초등록일"].values
    strict = m & reg.le(s["인허가일자"])
    f["fr_brand"] = pd.Series(np.nan, index=s.index, dtype=object); f.loc[m, "fr_brand"] = b.loc[bi[m], "브랜드명"].values
    f["fr_match_any"] = m.astype(int)
    f["fr_match"] = strict.astype(int)
    f["fr_brand_age_days"] = ((s["인허가일자"] - reg).dt.days).where(strict)
    f["fr_upjong"] = pd.Series(np.nan, index=s.index, dtype=object); f.loc[strict, "fr_upjong"] = b.loc[bi[strict], "업종"].values
    # 브랜드 서울 발자국 (개업일 이전 정보만): 같은 브랜드로 먼저 문 연 가게 수, 그중 내 개업일 전에 닫은 수
    o = s.loc[m, ["인허가일자", "폐업일자"]].assign(bi=bi[m]).sort_values("인허가일자")
    n_before = o.groupby("bi").cumcount()
    closed_before = pd.Series(0, index=o.index)
    for _, idx in o.groupby("bi").indices.items():
        if len(idx) < 2:
            continue
        od = o["인허가일자"].values[idx]
        cdv = o["폐업일자"].values[idx]; cdv = np.sort(cdv[~pd.isna(cdv)])
        closed_before.iloc[idx] = np.searchsorted(cdv, od, side="left")
    f["fr_n_before"] = n_before.reindex(s.index).where(strict)
    f["fr_closed_before"] = closed_before.reindex(s.index).where(strict)
    return f


# ── 승계 체인 (라벨 전용) ─────────────────────────────────────────────────────
def successor_links(s: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """폐업 가게마다 같은 '단위'의 후속 인허가(폐업일 ±SUCC_WINDOW) 중 최적 1건.
    단위 일치 등급: A 호 일치 / B 호 없고 층·면적 일치 / C 소규모 필지(가게 ≤2) / D 층·호 불명이지만 면적 일치. 다른 호·층이면 제외.
    대형 지번(BIG_SITE 초과)은 A만. 우선순위: 같은 상호 > 같은 업태 > 그 외, 그다음 등급, 그다음 |gap| 최소.
    반환 index=관리번호: succ_id, succ_gap, succ_grade, succ_same_name, succ_same_upte, succ_same_up"""
    cols = ["관리번호", "주소_키", "인허가일자", "폐업일자", "업태", "업종_코드", "상호_정규화", "면적", "floor_min", "has_floor", "ho_key", "has_ho", "dong_key"]
    base = s[cols].copy()
    nkey = base.groupby("주소_키")["관리번호"].transform("size")
    closed = base[s["폐업"] & s["폐업일자"].notna() & s["주소_키"].notna() & s["개업연도"].ge(COHORT_YEARS[0] - 1)].assign(n_key=nkey)
    others = base.rename(columns={c: f"o_{c}" for c in cols if c != "주소_키"})
    small, big = closed[closed["n_key"].le(BIG_SITE)], closed[closed["n_key"].gt(BIG_SITE)]
    p1 = small.merge(others, on="주소_키")
    oh = others[others["o_ho_key"].ne("")]
    p2 = big[big["ho_key"].ne("")].merge(oh, left_on=["주소_키", "ho_key"], right_on=["주소_키", "o_ho_key"])
    p = pd.concat([p1, p2], ignore_index=True)
    p = p[p["관리번호"] != p["o_관리번호"]]
    p["gap"] = (p["o_인허가일자"] - p["폐업일자"]).dt.days
    p = p[p["gap"].between(*SUCC_WINDOW)].copy()
    both_ho = p["has_ho"].eq(1) & p["o_has_ho"].eq(1)
    same_ho = both_ho & (p["ho_key"] == p["o_ho_key"]) & ((p["dong_key"] == p["o_dong_key"]) | p["dong_key"].eq("") | p["o_dong_key"].eq(""))
    both_fl = p["has_floor"].eq(1) & p["o_has_floor"].eq(1)
    same_fl = both_fl & (p["floor_min"] == p["o_floor_min"])
    diff = (both_ho & ~same_ho) | (both_fl & ~same_fl)
    same_area = (p["면적"] - p["o_면적"]).abs().le(0.5)
    grade = np.select([same_ho, diff, ~both_ho & same_fl & same_area, p["n_key"].le(2), same_area], ["A", "X", "B", "C", "D"], "U")
    p["succ_grade"] = grade
    p = p[np.isin(grade, ["A", "B", "C", "D"])].copy()
    p["succ_same_name"] = (p["상호_정규화"].ne("") & (p["상호_정규화"] == p["o_상호_정규화"])).astype(int)
    p["succ_same_upte"] = (p["업태"] == p["o_업태"]).astype(int)
    p["succ_same_up"] = (p["업종_코드"].notna() & (p["업종_코드"] == p["o_업종_코드"])).astype(int)
    p["_abs"] = p["gap"].abs()
    p = p.sort_values(["관리번호", "succ_same_name", "succ_same_upte", "succ_grade", "_abs"], ascending=[True, False, False, True, True]).drop_duplicates("관리번호")
    out = p.set_index("관리번호")[["o_관리번호", "gap", "succ_grade", "succ_same_name", "succ_same_upte", "succ_same_up"]].rename(columns={"o_관리번호": "succ_id", "gap": "succ_gap"})
    if verbose:
        print(f"  승계 후보: 폐업 가게 {len(closed):,} 중 같은 단위 후속 {len(out):,} ({len(out) / max(len(closed), 1):.1%}) | 등급 {out['succ_grade'].value_counts().to_dict()} | 같은 상호 {out['succ_same_name'].mean():.1%} 같은 업태 {out['succ_same_upte'].mean():.1%}")
    return out


def chain_end(s: pd.DataFrame, links: pd.DataFrame, kind: str, max_hops: int = 8) -> pd.Series:
    """kind='name': 같은 상호 승계만 따라감 / 'upte': 같은 업태(상호 포함) 승계. 체인 끝 가게의 폐업일자(영업 중이면 NaT). index=s.index."""
    ok = links["succ_same_name"].eq(1) if kind == "name" else (links["succ_same_upte"].eq(1) | links["succ_same_name"].eq(1))
    nxt = links.loc[ok, "succ_id"]
    close = s.set_index("관리번호")["폐업일자"]
    cur = s["관리번호"].copy()
    for _ in range(max_hops):
        step = cur.map(nxt)
        if step.isna().all():
            break
        cur = step.where(step.notna(), cur)
    return cur.map(close)


def local_competition(s: pd.DataFrame, cohort_mask: pd.Series, radii=(100, 300), verbose=True) -> pd.DataFrame:
    """개업일 기준 반경 내: 영업 중 가게 수(전체·동일 업종), 직전 1년 개업·폐업 수. 지하철역 거리·500m 내 역 수."""
    from scipy.spatial import cKDTree

    has = s["x"].notna() & s["y"].notna()
    xy = s.loc[has, ["x", "y"]].to_numpy()
    tree = cKDTree(xy)
    pos = {i: k for k, i in enumerate(s.index[has])}
    epoch = pd.Timestamp("1990-01-01")
    od = ((s["인허가일자"] - epoch).dt.days).to_numpy(dtype=float)
    cd = ((s["폐업일자"] - epoch).dt.days).to_numpy(dtype=float); cd = np.where(np.isnan(cd), np.inf, cd)
    up = s["업종_코드"].fillna("NA").to_numpy(); ut = s["업태"].fillna("NA").to_numpy()
    assert isinstance(s.index, pd.RangeIndex), "s.index 는 RangeIndex 여야 함 (라벨 = 위치)"
    pos_to_idx = s.index.to_numpy()[has.to_numpy()]
    targets = [i for i in s.index[cohort_mask & has]]
    cols = {f"nb{r}_{k}": np.full(len(s), np.nan) for r in radii for k in ("open", "same_up", "same_upte", "opened_1y", "closed_1y")}
    for r in radii:
        balls = tree.query_ball_point(xy[[pos[i] for i in targets]], r)
        for i, nb in zip(targets, balls):
            j = pos_to_idx[np.asarray(nb, dtype=int)]
            jl = j[j != i]
            li = i; d = od[li]
            open_at = (od[jl] <= d) & (cd[jl] > d)
            cols[f"nb{r}_open"][li] = open_at.sum()
            cols[f"nb{r}_same_up"][li] = (open_at & (up[jl] == up[li])).sum() if up[li] != "NA" else np.nan
            cols[f"nb{r}_same_upte"][li] = (open_at & (ut[jl] == ut[li])).sum()
            cols[f"nb{r}_opened_1y"][li] = ((od[jl] <= d) & (od[jl] > d - 365)).sum()
            cols[f"nb{r}_closed_1y"][li] = ((cd[jl] <= d) & (cd[jl] > d - 365)).sum()
        if verbose:
            print(f"  반경 {r}m 완료 ({len(targets):,}곳)")
    f = pd.DataFrame(cols, index=s.index)
    # 지하철
    st = L.read_api("subwayStationMaster")
    from pyproj import Transformer                      # 위경도(4326) → 상권 좌표계(5181); 원본은 geopandas to_crs, 결과 동일
    sx, sy = Transformer.from_crs("EPSG:4326", "EPSG:5181", always_xy=True).transform(st["경도"].astype(float).to_numpy(), st["위도"].astype(float).to_numpy())
    stree = cKDTree(np.c_[sx, sy])
    dist, _ = stree.query(xy, k=1)
    f.loc[has, "subway_dist_m"] = dist
    f.loc[has, "subway_n_500m"] = [len(b) for b in stree.query_ball_point(xy, 500)]
    return f


def context_features(s: pd.DataFrame) -> pd.DataFrame:
    """개업 분기(T)의 상권×업종 컨텍스트(c_*)와 상권 컨텍스트(a_*, margin). v4 부터 모델 입력이 아니라 화면 설명용 열(feature_lists 가 제외)."""
    f = pd.read_parquet(L.PROCESSED / "features_ind_v1.parquet")
    ind_cols = ["log_y", "log_cnt", "log_ticket", "yoy_t", "qoq_t", "roll_mean4", "roll_std4", "dev_from_mean4", "sh_weekend", "sh_night",
                "sh_female", "sh_2030", "rel_level", "rel_yoy", "ind_med_yoy", "log_stores", "open_rate", "close_rate", "fr_ratio", "stores_yoy", "season_cur", "g_cur_adj"]
    ind = f[["상권_코드", "서비스_업종_코드", "기준_년분기_코드"] + ind_cols].rename(columns={c: f"c_{c}" for c in ind_cols})
    a_cols = [c for c in f.columns if c.startswith("a_")] + ["margin_op", "margin_cl", "margin_min", "상권_변화_지표"]
    sg = f.drop_duplicates(["상권_코드", "기준_년분기_코드"])[["상권_코드", "기준_년분기_코드"] + a_cols]
    key = s[["상권_코드", "업종_코드", "개업분기"]].rename(columns={"업종_코드": "서비스_업종_코드", "개업분기": "기준_년분기_코드"})
    out = key.merge(ind, on=["상권_코드", "서비스_업종_코드", "기준_년분기_코드"], how="left").merge(sg, on=["상권_코드", "기준_년분기_코드"], how="left")
    out.index = s.index
    return out.drop(columns=["상권_코드", "서비스_업종_코드", "기준_년분기_코드"])


# ── 3. 라벨·조립 ──────────────────────────────────────────────────────────────
def add_labels(s: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """y_{k} = 개업 후 k일 안 폐업(1/0). 관측 기간(cutoff − 개업일)이 k일 미만이면 폐업 여부와 무관하게 NaN.
    (2026-12-08: 예전에는 미완 관측이라도 이미 폐업했으면 1 로 넣어 3y test 폐업률이 .417 로 과대(완전 관측 .385) — 데이터분석팀 지적으로 제거.)"""
    for k, days in HORIZONS.items():
        observed = (cutoff - s["인허가일자"]).dt.days >= days
        closed_in = s["폐업"] & s["영업일수"].le(days)
        s[f"y_{k}"] = np.where(observed, closed_in.astype(float), np.nan)
    s["event"] = s["폐업"].astype(int)
    s["time_days"] = np.where(s["폐업"], s["영업일수"], (cutoff - s["인허가일자"]).dt.days)
    return s


def add_chain_labels(df: pd.DataFrame, cutoff: pd.Timestamp, end: pd.Series, suffix: str) -> pd.DataFrame:
    """승계 체인 끝의 폐업일(end)로 '사업 종료' 라벨 y_{k}_{suffix}, time_days_{suffix}, event_{suffix}."""
    dur = (end - df["인허가일자"]).dt.days
    for k, days in HORIZONS.items():
        observed = (cutoff - df["인허가일자"]).dt.days >= days
        closed_in = end.notna() & dur.le(days)
        df[f"y_{k}_{suffix}"] = np.where(observed, closed_in.astype(float), np.nan)
    df[f"event_{suffix}"] = end.notna().astype(int)
    df[f"time_days_{suffix}"] = np.where(end.notna(), dur, (cutoff - df["인허가일자"]).dt.days)
    return df


def build(verbose: bool = True, version: str = "v2", ext_blocks=("prior", "trend", "land")) -> pd.DataFrame:
    """공유본: v3 확장 블록 중 ext_blocks 만 계산한다. 채택 모델(S022)은 prior·trend·land 까지만 쓴다 (건축물대장·지하철 승하차는 기여 0 으로 제외)."""
    out, spec = L.PROCESSED / f"survival_{version}.parquet", L.PROCESSED / f"survival_{version}_spec.json"
    sp = STORES_V3 if version in ("v3", "v4") else STORES_OUT
    s = pd.read_parquet(sp) if sp.exists() else build_stores(verbose, version=version)
    cutoff = pd.to_datetime(s["최종수정"].str.slice(0, 10), errors="coerce").max()
    s = s[s["분석대상"]].reset_index(drop=True)
    coh = s["개업연도"].between(*COHORT_YEARS)
    if verbose:
        print(f"분석 대상 {len(s):,} | 코호트 {COHORT_YEARS} {coh.sum():,} | 관측 기준일 {cutoff.date()} | 버전 {version}")
    blocks = [s, name_features(s), site_history(s)]
    if version != "v1":
        uf = unit_features(s)
        s = pd.concat([s, uf], axis=1)                                   # unit_key·ho_key 등은 승계 판정에도 쓰임
        blocks = [s, name_features(s), site_history(s), site_history(s, key="unit_key", prefix="unit_"), brand_features(s)]
        if verbose: print(f"  층·호 파싱: 층 {uf['has_floor'].mean():.1%} 호 {uf['has_ho'].mean():.1%} | 브랜드 매칭(엄격) {blocks[-1]['fr_match'].mean():.1%}")
    if verbose: print("  상호·자리 이력 완료")
    lc = local_competition(s, coh, verbose=verbose)
    ctx = context_features(s)
    if version in ("v3", "v4"):                                                # ⓘ~ⓛ 확장 블록 (src/survival_ext.py)
        from src import survival_ext as X
        fns = {"prior": lambda: X.prior_features(s, coh, verbose), "trend": lambda: X.trend_features(s, coh, verbose=verbose), "land": lambda: X.landprice_features(s, coh, verbose),
               "bld": lambda: X.building_features(s, coh, verbose), "subway": lambda: X.subway_features(s, coh, verbose)}
        blocks += [fns[k]() for k in ext_blocks]
    df = pd.concat(blocks + [lc, ctx], axis=1)[coh].copy()
    df = add_labels(df, cutoff)
    if version != "v1":
        links = successor_links(s, verbose=verbose)
        for c in links.columns:
            df[c] = df["관리번호"].map(links[c])
        for kind, suf in (("name", "cn"), ("upte", "cu")):
            end = chain_end(s, links, kind)
            end.index = s.index
            df = add_chain_labels(df, cutoff, end.reindex(df.index), suf)
        if verbose:
            print(f"  승계 라벨: y_2y {df['y_2y'].mean():.3f} → cn {df['y_2y_cn'].mean():.3f} / cu {df['y_2y_cu'].mean():.3f}")
    df["log_area"] = np.log1p(df["면적"])
    df["in_sanggwon"] = df["상권_코드_within"].notna().astype(int)
    df["q_open"] = df["인허가일자"].dt.quarter
    df["month_open"] = df["인허가일자"].dt.month
    # 정제 플래그: 한시적(팝업·행사) 허가, 면적 0, 개업 30일 내 폐업(미개업·오류·즉시 양도)은 "창업"이 아님 → 주 코호트에서 제외
    df["임시영업"] = df["사업장명"].fillna("").str.contains(r"한시적|팝업|pop-?up", case=False, regex=True)
    df["비정상"] = df["면적"].fillna(0).le(0) | (df["폐업"] & df["영업일수"].le(30))
    df["cohort_main"] = ~df["임시영업"] & ~df["비정상"]
    df["split"] = "extra"
    for k, yrs in SPLIT.items():
        df.loc[df["개업연도"].isin(yrs), "split"] = k
    df.to_parquet(out, index=False)
    num, cat = feature_lists(df)
    labels = [c for c in df.columns if c.startswith(("y_", "event", "time_days"))]
    spec.write_text(json.dumps({"built_at": str(date.today()), "version": version, "cutoff": str(cutoff.date()), "n_rows": len(df), "split": SPLIT, "horizons": HORIZONS,
                                "features_num": num, "features_cat": cat, "labels": labels}, ensure_ascii=False, indent=1), encoding="utf-8")
    if verbose:
        print(f"저장 {out.name}: {df.shape} | split {df['split'].value_counts().to_dict()} | y_2y 평균 {df['y_2y'].mean():.3f} | 피처 수치 {len(num)} 범주 {len(cat)}")
    return df


ID_COLS = ["관리번호", "인허가일자", "폐업일자", "영업상태", "폐업", "영업일수", "최종수정", "사업장명", "상호_정규화", "지번주소", "도로명주소", "주소_키",
           "x_5174", "y_5174", "x", "y", "상권_코드_within", "최근접_상권_코드", "상권_코드", "행정동_코드", "분석대상", "개업분기", "개업연도", "split",
           "y_1y", "y_2y", "y_3y", "event", "time_days", "면적", "임시영업", "비정상", "cohort_main",
           # v2: 승계·체인 라벨(라벨 전용) + 키 문자열
           "ho_key", "dong_key", "unit_key", "fr_brand", "fr_match_any", "succ_id", "succ_gap", "succ_grade", "succ_same_name", "succ_same_upte", "succ_same_up",
           "y_1y_cn", "y_2y_cn", "y_3y_cn", "event_cn", "time_days_cn", "y_1y_cu", "y_2y_cu", "y_3y_cu", "event_cu", "time_days_cu",
           # v3
           "업종_출처", "편의점"]
CAT_FEATURES = ["업태", "업종_코드", "출처", "자치구_코드", "상권_구분_코드", "다중이용업소", "건물소유구분", "영업장주변구분", "상권_변화_지표", "fr_upjong", "bld_usage"]
BLOCK_PREFIX = {"ⓕ 층·호": ("floor_", "basement", "has_floor", "has_ho"), "ⓑ' 호 단위 자리 이력": ("unit_",), "ⓖ 브랜드": ("fr_",),
                "ⓘ 과거 개업자 성과": ("pr",), "ⓙ 상호 유행": ("tr_",), "ⓚ 공시지가": ("lp_",), "ⓛ 건축물대장": ("bld_",), "ⓜ 지하철 승하차": ("sw_",)}   # v3 (src/survival_ext.py)


CONTEXT_PREFIX = ("c_", "a_", "margin_")                             # ⓒ 개업 분기 상권 컨텍스트 (수치)
CONTEXT_CAT = ["상권_변화_지표"]                                       # ⓒ (범주)


def feature_lists(df: pd.DataFrame, exclude_context: bool = True) -> tuple[list[str], list[str]]:
    """모델 입력 피처 목록. exclude_context=True(기본, 2026-12-08 v4): ⓒ 상권 컨텍스트 블록 제외 — 개업 '분기' 전체 값이라 개업일 이후 정보를 담고(분기 말까지 중앙값 44일),
    계절계수는 2025Q2 까지의 값이며, 상권 데이터가 2021Q1 부터라 학습 코호트의 90% 가 결측이라 제거해도 AUC 변화 없음(+.001 [−.001,+.003]). 열 자체는 화면 설명용으로 남긴다."""
    cat = [c for c in CAT_FEATURES if c in df.columns and not (exclude_context and c in CONTEXT_CAT)]
    num = [c for c in df.columns if c not in ID_COLS and c not in CAT_FEATURES and pd.api.types.is_numeric_dtype(df[c])
           and not (exclude_context and c.startswith(CONTEXT_PREFIX))]
    return num, cat


def load(version: str = VERSION) -> tuple[pd.DataFrame, dict]:
    out, spec = L.PROCESSED / f"survival_{version}.parquet", L.PROCESSED / f"survival_{version}_spec.json"
    return pd.read_parquet(out), json.loads(spec.read_text(encoding="utf-8"))
