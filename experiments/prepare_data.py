# -*- coding: utf-8 -*-
"""
통합 데이터 준비 스크립트
=========================
광명시 CSV + 충남 전자민원 xlsx + 충남 국민신문고 xlsx를 읽어
각각 정규화된 CSV를 data/processed/ 에 저장합니다.

실행:
  python prepare_data.py
  python prepare_data.py --raw-dir data/raw --out-dir data/processed

산출물:
  data/processed/gwangmyeong_complaints.csv       … 광명 (민원분야 필터 적용)
  data/processed/chungnam_elec_complaints.csv     … 충남 전자민원처리부
  data/processed/chungnam_sinmungo_complaints.csv … 충남 국민신문고
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed"

# 광명 도메인 필터 (민원분야 컬럼 기준)
GWANGMYEONG_TARGET_FIELDS = {"도로교통", "도시안전", "청소환경", "공원녹지"}

# 충남 파일명 패턴
CHUNGNAM_ELEC_PATTERN = "전자민원"
CHUNGNAM_SINMUNGO_PATTERN = "국민신문고"


# ---------------------------------------------------------------------------
# 광명 데이터 로더
# ---------------------------------------------------------------------------

def load_gwangmyeong(raw_dir: Path) -> pd.DataFrame:
    """광명시 CSV → 정규화 DataFrame."""
    # 대소문자 구분 없이 중복 방지: stem 기준 dedup
    seen: set = set()
    candidates = []
    for p in sorted(raw_dir.iterdir()):
        if p.suffix.lower() == ".csv" and ("광명" in p.name or "gwangmyeong" in p.name.lower()):
            key = p.stem.lower()
            if key not in seen:
                seen.add(key)
                candidates.append(p)
    if not candidates:
        logger.warning("광명 CSV 없음: %s", raw_dir)
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    for path in candidates:
        for enc in ("cp949", "utf-8-sig", "utf-8"):
            try:
                df = pd.read_csv(path, encoding=enc)
                logger.info("광명 로드: %s (%d행)", path.name, len(df))
                frames.append(df)
                break
            except Exception:
                continue

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    # 도메인 필터 (민원분야 컬럼 존재 시)
    if "민원분야" in df.columns:
        before = len(df)
        df = df[df["민원분야"].isin(GWANGMYEONG_TARGET_FIELDS)].copy()
        logger.info("광명 도메인 필터(%s): %d → %d행", GWANGMYEONG_TARGET_FIELDS, before, len(df))

    # 통합 컬럼으로 정규화
    title_col = "제목" if "제목" in df.columns else None
    dept_col  = "담당부서" if "담당부서" in df.columns else None
    field_col = "민원분야" if "민원분야" in df.columns else None

    out = pd.DataFrame()
    out["complaint_text"] = (
        df[title_col].fillna("").astype(str).str.strip() if title_col else ""
    )
    out["assigned_dept"]  = (
        df[dept_col].fillna("").astype(str).str.strip() if dept_col else ""
    )
    out["domain_field"]   = (
        df[field_col].fillna("").astype(str) if field_col else ""
    )
    out["__source"]       = "gwangmyeong"
    out["source_file"]    = candidates[0].name
    out["received_at"]    = df.get("접수일시", pd.Series([""] * len(df))).fillna("").astype(str)
    out["region"]         = df.get("지역", pd.Series([""] * len(df))).fillna("").astype(str)

    # 빈 텍스트 제거
    out = out[out["complaint_text"].str.len() > 0].reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# 충남 공통 유틸
# ---------------------------------------------------------------------------

def _norm_col(c: object) -> str:
    return " ".join(str(c).split())


def _series_or_empty(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series([""] * len(df), index=df.index)
    return df[name].fillna("").astype(str).str.strip()


def _read_xlsx_sheet(path: Path, sheet: str) -> Optional[pd.DataFrame]:
    """시트 단위 읽기 (header=1 → 2번째 행이 컬럼명)."""
    try:
        df = pd.read_excel(path, sheet_name=sheet, header=1, engine="openpyxl")
    except Exception as e:
        logger.warning("시트 생략 [%s / %s]: %s", path.name, sheet, e)
        return None
    if df.empty or len(df.columns) < 3:
        return None
    df.columns = [_norm_col(c) for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# 충남 전자민원처리부 로더
# ---------------------------------------------------------------------------

def load_chungnam_electronic(raw_dir: Path) -> pd.DataFrame:
    """충남 전자민원처리부 xlsx → 정규화 DataFrame."""
    candidates = [p for p in raw_dir.glob("*.xlsx") if CHUNGNAM_ELEC_PATTERN in p.name]
    if not candidates:
        logger.warning("충남 전자민원 xlsx 없음: %s", raw_dir)
        return pd.DataFrame()

    parts: List[pd.DataFrame] = []
    for path in candidates:
        xl = pd.ExcelFile(path, engine="openpyxl")
        for sheet in xl.sheet_names:
            df = _read_xlsx_sheet(path, sheet)
            if df is None:
                continue
            # 컬럼 확인: 민원명 + 민원요지 + 처리부서
            if "민원명" not in df.columns or "처리부서" not in df.columns:
                continue
            title  = _series_or_empty(df, "민원명")
            body   = _series_or_empty(df, "민원요지")
            dept   = _series_or_empty(df, "처리부서")
            region = _series_or_empty(df, "민원발생지역")
            rcvd   = _series_or_empty(df, "접수일자")
            status = _series_or_empty(df, "처리상태")
            text   = (title + "\n" + body).str.strip()

            sub = pd.DataFrame({
                "complaint_text": text,
                "assigned_dept":  dept,
                "__source":       "chungnam",
                "chungnam_channel": "electronic",
                "source_file":    path.name,
                "source_sheet":   sheet,
                "region":         region,
                "received_at":    rcvd,
                "processing_status": status,
            })
            sub = sub[sub["complaint_text"].str.len() > 0]
            if not sub.empty:
                parts.append(sub)
                logger.info("  충남 전자민원 [%s / %s]: %d행", path.name, sheet, len(sub))

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# 충남 국민신문고 로더
# ---------------------------------------------------------------------------

def load_chungnam_sinmungo(raw_dir: Path) -> pd.DataFrame:
    """충남 국민신문고 xlsx → 정규화 DataFrame."""
    candidates = [p for p in raw_dir.glob("*.xlsx") if CHUNGNAM_SINMUNGO_PATTERN in p.name]
    if not candidates:
        logger.warning("충남 국민신문고 xlsx 없음: %s", raw_dir)
        return pd.DataFrame()

    parts: List[pd.DataFrame] = []
    for path in candidates:
        xl = pd.ExcelFile(path, engine="openpyxl")
        for sheet in xl.sheet_names:
            df = _read_xlsx_sheet(path, sheet)
            if df is None:
                continue

            # 컬럼명이 공백 포함(예: "제  목") → 정규화 후 매칭
            cols_clean = {re.sub(r"\s+", "", c): c for c in df.columns}

            title_key = cols_clean.get("제목")
            body_key  = cols_clean.get("요지")
            dept_nat_key = cols_clean.get("처리부서국")
            dept_key  = cols_clean.get("처리부서")

            if title_key is None or dept_key is None:
                logger.warning("  국민신문고 컬럼 미확인 [%s / %s], 건너뜀", path.name, sheet)
                continue

            title  = _series_or_empty(df, title_key)
            body   = _series_or_empty(df, body_key) if body_key else pd.Series([""] * len(df))
            dept_nat = _series_or_empty(df, dept_nat_key) if dept_nat_key else pd.Series([""] * len(df))
            dept   = _series_or_empty(df, dept_key)
            # 국 + 과 조합
            full_dept = (dept_nat + " " + dept).str.strip()
            region = _series_or_empty(df, "민원발생지")
            rcvd   = _series_or_empty(df, "접수일자")
            s1     = _series_or_empty(df, "처리상태1")
            s2     = _series_or_empty(df, "처리상태2")
            status = (s1 + " / " + s2).str.strip().str.strip(" /")
            text   = (title + "\n" + body).str.strip()

            sub = pd.DataFrame({
                "complaint_text":    text,
                "assigned_dept":     full_dept,
                "__source":          "chungnam",
                "chungnam_channel":  "sinmungo",
                "source_file":       path.name,
                "source_sheet":      sheet,
                "region":            region,
                "received_at":       rcvd,
                "processing_status": status,
            })
            sub = sub[sub["complaint_text"].str.len() > 0]
            if not sub.empty:
                parts.append(sub)
                logger.info("  충남 국민신문고 [%s / %s]: %d행", path.name, sheet, len(sub))

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(description="통합 데이터 준비 — 광명 + 충남 전자민원 + 충남 국민신문고")
    ap.add_argument("--raw-dir",  type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--out-dir",  type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    raw_dir = args.raw_dir if args.raw_dir.is_absolute() else PROJECT_ROOT / args.raw_dir
    out_dir = args.out_dir if args.out_dir.is_absolute() else PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # 1) 광명
    df_gm = load_gwangmyeong(raw_dir)
    if not df_gm.empty:
        out_path = out_dir / "gwangmyeong_complaints.csv"
        df_gm.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("광명 → %d행 저장: %s", len(df_gm), out_path)
        results["gwangmyeong"] = len(df_gm)

    # 2) 충남 전자민원
    df_elec = load_chungnam_electronic(raw_dir)
    if not df_elec.empty:
        out_path = out_dir / "chungnam_elec_complaints.csv"
        df_elec.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("충남 전자민원 → %d행 저장: %s", len(df_elec), out_path)
        results["chungnam_electronic"] = len(df_elec)

    # 3) 충남 국민신문고
    df_sinmungo = load_chungnam_sinmungo(raw_dir)
    if not df_sinmungo.empty:
        out_path = out_dir / "chungnam_sinmungo_complaints.csv"
        df_sinmungo.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("충남 국민신문고 → %d행 저장: %s", len(df_sinmungo), out_path)
        results["chungnam_sinmungo"] = len(df_sinmungo)

    print("\n=== 데이터 준비 완료 ===")
    for k, v in results.items():
        print(f"  {k}: {v:,}행")
    if not results:
        print("  [경고] 저장된 데이터 없음. --raw-dir 경로와 파일명을 확인하세요.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
