"""공유용 로더 — share/ 폴더 기준 경로. 원 저장소 src/loader.py 의 축약본 (원본 CSV·ZIP·API 수집 함수는 뺐다)."""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # share/
DATA = ROOT / "data"
PROCESSED = DATA / "processed"                      # 통합 parquet (입력) + 피처 테이블 (노트북 01·02 가 생성)
AUX = DATA / "aux"                                  # 보조 테이블: 공정위 브랜드, 지하철역 마스터, 공시지가 요약본
API_DIR = AUX
SEED = 42

_COLUMN_MAP = {"subwayStationMaster": {"BLDN_ID": "역사_ID", "BLDN_NM": "역사명", "ROUTE": "호선", "LAT": "위도", "LOT": "경도"}}


def column_map() -> dict:
    return _COLUMN_MAP


def read_api(service: str, korean: bool = True) -> pd.DataFrame:
    """share/data/aux/{service}*.csv → DataFrame (korean=True 면 영문 컬럼을 한글로)."""
    files = sorted(glob.glob(str(AUX / f"{service}*.csv")))
    if not files:
        raise FileNotFoundError(f"보조 CSV 없음: {AUX / service}*.csv")
    df = pd.concat([pd.read_csv(f, encoding="utf-8", low_memory=False) for f in files], ignore_index=True)
    if korean:
        df = df.rename(columns=_COLUMN_MAP.get(service, {}))
    return df.rename(columns=lambda c: str(c).strip())
