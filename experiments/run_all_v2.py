# -*- coding: utf-8 -*-
"""
Noise-Aware Hybrid Complaint Dispatch — 통합 실험 파이프라인 (완전판)
=====================================================================
모든 기능이 이 파일 하나에 통합된 독립 실행형 스크립트입니다.
외부 모듈 의존성 없음. 논문 제출용 모든 학술 메트릭 포함.

필수 패키지:
  pip install pandas openai rdflib requests python-dotenv openpyxl tqdm scikit-learn

.env 설정:
  OLLAMA_MODEL=deepseek-r1:8b
  OLLAMA_JUDGE_MODEL=qwen3:8b
  OLLAMA_BASE_URL=http://localhost:11434/v1
  LLM_BACKEND=ollama

실행:
  python run_all_v2.py                             # 전체 실행
  python run_all_v2.py --only gwangmyeong          # 광명만
  python run_all_v2.py --skip-prepare              # 데이터 준비 생략
  python run_all_v2.py --llm-judge                 # LLM judge + Adjusted Accuracy
  python run_all_v2.py --resume                    # 체크포인트에서 재개
  python run_all_v2.py --mock-llm                  # LLM 없이 테스트
  python run_all_v2.py --skip-pure-llm             # Pure LLM 건너뜀
  python run_all_v2.py --human-adjudication-csv human_labels.csv
  python run_all_v2.py --gold-standard-csv gold.csv

산출 지표 (논문용):
  - Accuracy, Macro F1, Weighted F1
  - Error Correction Rate, Decoy ECR
  - Exact McNemar (2-sided binomial)
  - Adjusted Accuracy (Dual-LLM consensus) + Bootstrap 95% CI
  - Cohen κ (LLM vs Human judges, disagreement subset)
  - Hybrid Adjusted Accuracy (인간 라벨 우선)
  - Fleiss κ (인간 평가자 간 신뢰도)
  - Class-wise Precision / Recall / F1
  - Confusion Matrix CSV
  - Ablation Study Summary
  - rdflib 3-layer Ontology Graph (감사 로그)
"""
from __future__ import annotations

import argparse, json, logging, math, os, random, re, sys, textwrap, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

try:
    from tqdm import tqdm as _tqdm
    TQDM_OK = True
except ImportError:
    TQDM_OK = False

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*a, **k): return False  # type: ignore

try:
    from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef
    RDFLIB_OK = True
except ImportError:
    RDFLIB_OK = False

# ==========================================================================
# 경로
# ==========================================================================
PROJECT_ROOT   = Path(__file__).resolve().parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_ROOT   = PROJECT_ROOT / "results"
ENV_PATH       = PROJECT_ROOT / ".env"


# ==========================================================================
# 로깅 — tqdm과 충돌 방지 (한 줄 업데이트)
# ==========================================================================
class _TqdmSafe(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if TQDM_OK:
                _tqdm.write(msg, file=sys.stderr)
            else:
                sys.stderr.write(msg + "\n")
                sys.stderr.flush()
        except Exception:
            self.handleError(record)

logging.basicConfig(
    handlers=[_TqdmSafe()], level=logging.INFO,
    format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def make_pbar(total: int, desc: str) -> Any:
    if TQDM_OK:
        return _tqdm(
            total=total, desc=desc, unit="건", ncols=90,
            dynamic_ncols=False, leave=True, file=sys.stdout,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                       "[{elapsed}<{remaining}, {rate_fmt}]{postfix}",
        )
    class _Dummy:
        def update(self, n=1): pass
        def set_postfix(self, **k): pass
        def close(self): pass
    return _Dummy()


# ==========================================================================
# 환경 변수
# ==========================================================================
def load_env() -> None:
    load_dotenv(ENV_PATH)
    if ENV_PATH.is_file():
        for raw in ENV_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

def _backend() -> str:
    r = (os.environ.get("LLM_BACKEND") or "ollama").strip().lower()
    return r if r in ("ollama", "openai", "mock") else "ollama"

def use_ollama() -> bool: return _backend() == "ollama"
def use_mock()   -> bool: return _backend() == "mock"

def _ollama_url()    -> str: return (os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434/v1").rstrip("/")
def _ollama_model()  -> str: return (os.environ.get("OLLAMA_MODEL")       or "deepseek-r1:8b").strip()
def _judge_model()   -> str: return (os.environ.get("OLLAMA_JUDGE_MODEL") or "qwen3:8b").strip()
def _openai_key()    -> Optional[str]: return os.environ.get("OPENAI_API_KEY")

def _client(judge: bool = False) -> Any:
    if OpenAI is None:
        raise RuntimeError("pip install openai")
    if use_ollama():
        return OpenAI(base_url=_ollama_url(), api_key=_openai_key() or "ollama")
    key = _openai_key()
    if not key:
        raise RuntimeError("OPENAI_API_KEY 미설정")
    return OpenAI(api_key=key)

def _model(judge: bool = False) -> str:
    if use_ollama():
        return _judge_model() if judge else _ollama_model()
    return os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

def check_ollama() -> bool:
    try:
        import requests
        r = requests.get(_ollama_url().replace("/v1", "") + "/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ==========================================================================
# JSON 파싱 (DeepSeek-R1 <think> 태그 제거 포함)
# ==========================================================================
def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


# ==========================================================================
# Few-shot 내장 샘플
# ==========================================================================
FEW_SHOT: List[Dict[str, str]] = [
    {"consQustCntn": "도로가 움푹 꺼졌는데 하수 냄새도 같이 납니다.",
     "nobdAnsrCntn": "지반·관로 이상을 구분해 관할 기관에 연계합니다.", "kywdNm": "도로,하수,악취"},
    {"consQustCntn": "빗물 때 맨홀에서 물이 역류합니다.",
     "nobdAnsrCntn": "하수·우수 관로 점검 및 복구 안내.", "kywdNm": "맨홀,역류"},
    {"consQustCntn": "아파트 앞 불법주차 차량이 매일 있습니다.",
     "nobdAnsrCntn": "주정차 단속 부서로 연계합니다.", "kywdNm": "주정차,불법주차"},
    {"consQustCntn": "쓰레기 무단투기가 심합니다.",
     "nobdAnsrCntn": "환경·청소 부서로 연계합니다.", "kywdNm": "쓰레기,무단투기"},
]

SCHEMA_HINT = textwrap.dedent("""
    출력은 JSON 객체 하나만 (코드펜스·설명 없이):
    {"Decoy":["감정·날씨 등 무관 표현"],"Visible_Clue":["현상1","현상2"],"Hidden_Cause":"근본원인 한 문장"}
""").strip()

def _fmt_fs(examples: List[Dict[str, str]], n: int = 4) -> str:
    return "\n".join(
        f"- 질문: {e.get('consQustCntn','')}\n"
        f"  키워드: {e.get('kywdNm','')}\n"
        f"  요지: {e.get('nobdAnsrCntn','')}"
        for e in examples[:n]
    )


# ==========================================================================
# LLM 추출 — neural_extract
# ==========================================================================
def _mock_extract(text: str) -> Dict[str, Any]:
    decoys = [f + " 관련 서술"
              for f in ("비가", "짜증", "어제", "스트레스", "밤늦게") if f in text]
    clues: List[str] = []
    for frag, label in [
        ("포트홀","도로 함몰"), ("함몰","도로 함몰"), ("싱크홀","싱크홀"),
        ("역류","배수 역류"), ("악취","악취"), ("하수","하수관 이상"),
        ("소음","소음 민원"), ("쓰레기","쓰레기 무단투기"), ("주정차","불법주정차"),
        ("신호등","신호등 이상"), ("건축물","건축 관련"),
    ]:
        if frag in text and label not in clues:
            clues.append(label)
    if not clues:
        clues = ["일반 민원"]
    road  = any(k in text for k in ("도로","포장","포트홀","함몰","싱크홀","차도"))
    sewer = any(k in text for k in ("하수","맨홀","역류","배수","오수","상수도"))
    if road and sewer:   cause = "노후 하수관 파열에 기인한 도로 침하 및 배수 역류"
    elif sewer:          cause = "하수·배수 관로 이상에 따른 역류·악취"
    elif road:           cause = "도로 포장층 구조적 손상"
    else:                cause = "현장 확인 필요한 복합 민원"
    return {"Decoy": decoys or [], "Visible_Clue": clues, "Hidden_Cause": cause}


def _norm_ext(data: Dict[str, Any]) -> Dict[str, Any]:
    d = data.get("Decoy") or data.get("decoy") or []
    c = data.get("Visible_Clue") or data.get("visible_clue") or []
    h = data.get("Hidden_Cause") or data.get("hidden_cause") or ""
    if isinstance(d, str): d = [d]
    if isinstance(c, str): c = [c]
    return {
        "Decoy":        [str(x) for x in d],
        "Visible_Clue": [str(x) for x in c],
        "Hidden_Cause": str(h).strip() or "미상",
    }


def neural_extract(text: str, fs: List[Dict[str, str]], retries: int = 3) -> Dict[str, Any]:
    if use_mock() or OpenAI is None:
        return _mock_extract(text)
    try:
        cli   = _client()
        model = _model()
    except RuntimeError as e:
        logger.warning("LLM 클라이언트 생성 실패 → Mock: %s", e)
        return _mock_extract(text)

    user = (f"[참고 사례]\n{_fmt_fs(fs)}\n\n[민원 본문]\n{text}\n\n{SCHEMA_HINT}")
    sys_ = ("행정 민원 분석가. 감정·날씨는 Decoy, 현상은 Visible_Clue, "
            "근본원인은 Hidden_Cause. 유효한 JSON 하나만 출력. 마크다운 금지.")

    for i in range(max(1, retries)):
        try:
            resp = cli.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sys_},
                           {"role": "user",   "content": user}],
                temperature=0.2,
            )
            raw  = (resp.choices[0].message.content or "").strip()
            data = _parse_json(raw)
            if data:
                return _norm_ext(data)
            logger.warning("JSON 파싱 실패(%d/%d): %.80s…", i + 1, retries, raw)
        except Exception as e:
            logger.warning("LLM 추론 실패(%d/%d): %s", i + 1, retries, e)
        if i < retries - 1:
            time.sleep(2.0 * (i + 1))

    logger.warning("LLM 최종 실패 → Mock 폴백")
    return _mock_extract(text)


# ==========================================================================
# 온톨로지 충돌 해결
# ==========================================================================
INTERP_MOCK = (
    "[법제처 해석례 Mock] 지하시설물 파손에 의한 도로 침하는 "
    "지하시설물 관리청이 우선 복구한다."
)

def apply_conflict(hidden: str, clues: Sequence[str]) -> Tuple[List[str], str, List[str]]:
    t = hidden + " " + " ".join(clues)
    road  = any(k in t for k in ("도로","포장","함몰","포트홀","싱크홀","침하","차도"))
    sewer = any(k in t for k in ("하수","관로","맨홀","역류","배수","상수도","지하시설"))
    rivals: List[str] = []
    if road:  rivals.append("도로과")
    if sewer: rivals.append("상수도사업본부")
    if road and sewer: return ["상수도사업본부"], INTERP_MOCK, rivals
    if sewer:          return ["상수도사업본부"], "", rivals
    if road:           return ["도로과"], "", rivals
    return ["종합민원실(1차 배정)"], "", rivals


# ==========================================================================
# rdflib 3-layer Ontology Graph (감사 로그)
# ==========================================================================
def build_ontology_graph(extraction: Dict[str, Any], dept: str) -> Optional[Any]:
    if not RDFLIB_OK:
        return None
    EX = Namespace("http://example.org/egov-neurosym#")
    g  = Graph()
    g.bind("ex", EX)
    for cls in (EX.Phenomenon, EX.LegalMandate, EX.Department):
        g.add((cls, RDF.type, RDFS.Class))
    slug = re.sub(r"\W+", "_", extraction.get("Hidden_Cause", "cause")[:40])
    phen = URIRef(f"http://example.org/phenomenon/{slug}")
    mand = URIRef("http://example.org/mandate/mock_infra")
    dep  = URIRef(f"http://example.org/dept/{re.sub(r'[^a-z]','_',dept.lower())}")
    g.add((phen, RDF.type,      EX.Phenomenon))
    g.add((phen, RDFS.label,    Literal(extraction.get("Hidden_Cause", ""))))
    g.add((mand, RDF.type,      EX.LegalMandate))
    g.add((mand, RDFS.label,    Literal("[Mock] 지하배수·도로 응급복구 연계 조항")))
    g.add((dep,  RDF.type,      EX.Department))
    g.add((dep,  RDFS.label,    Literal(dept)))
    g.add((phen, EX.regulatedBy, mand))
    g.add((mand, EX.enforcedBy,  dep))
    return g


# ==========================================================================
# 부서명 정규화
# ==========================================================================
DEPT_MAP: Dict[str, str] = {
    "도시교통과":"교통과","교통행정과":"교통과","도로교통과":"교통과",
    "교통정책과":"교통과","주차관리과":"교통과","주차행정과":"교통과",
    "교통지능과":"교통과","대중교통과":"교통과","보행교통과":"교통과","교통운영과":"교통과",
    "도로과":"도로과","도로관리과":"도로과","도로시설과":"도로과",
    "가로시설과":"도로과","도로보수과":"도로과","도로건설과":"도로과","시설1과":"도로과",
    "건설지원과":"건설과","건설정책과":"건설과","개발행정과":"건설과","토목과":"건설과",
    "상수도과":"상수도사업본부","하수과":"상수도사업본부","수도과":"상수도사업본부",
    "수도사업소":"상수도사업본부","상하수도사업본부":"상수도사업본부",
    "하수도사업본부":"상수도사업본부","하수도과":"상수도사업본부",
    "배수과":"상수도사업본부","수질관리과":"상수도사업본부",
    "맑은물과":"상수도사업본부","맑은물사업소":"상수도사업본부","하천개발과":"상수도사업본부",
    "건축과":"건축과","도시건축과":"건축과","가로정비과":"건축과",
    "건축안전과":"건축과","건축허가과":"건축과","건축도시과":"건축과",
    "환경과":"환경과","청소행정과":"환경과","자원순환과":"환경과",
    "환경관리과":"환경과","환경위생과":"환경과","대기관리과":"환경과",
    "폐기물과":"환경과","청소과":"환경과","녹색환경과":"환경과",
    "환경안전관리과":"환경과","환경보전과":"환경과","보건위생과":"환경과",
    "균형개발과":"주택개발과","주택과":"주택개발과","도시개발과":"주택개발과",
    "신도시조성과":"주택개발과","도시재생과":"주택개발과","도시계획과":"주택개발과",
    "주택건설과":"주택개발과","도시주택과":"주택개발과","개발사업과":"주택개발과",
    "재난안전도시과":"재난상황실","안전도시과":"재난상황실","도시안전과":"재난상황실",
    "안전총괄과":"재난상황실","재난안전과":"재난상황실","시민안전과":"재난상황실",
    "재난대응과":"재난상황실","재난관리과":"재난상황실","화재대책과":"재난상황실",
    "예방안전과":"재난상황실","소방행정과":"재난상황실","재난과":"재난상황실",
    "종합민원실":"종합민원실","민원실":"종합민원실","주민복지과":"종합민원실",
    "복지정책과":"종합민원실","행정교육과":"종합민원실","행정교육":"종합민원실",
    "자치행정과":"종합민원실","서무과":"종합민원실","조사과":"종합민원실",
    "세정과":"종합민원실","인사과":"종합민원실","총무과":"종합민원실",
    "홍보기획관":"종합민원실","시민봉사과":"종합민원실","민원봉사과":"종합민원실",
    "투자입지과":"종합민원실","식의약안전과":"종합민원실","보건정책과":"종합민원실",
    "에너지과":"종합민원실","소상공기업과":"종합민원실","건강생활과":"종합민원실",
    "도민협력새마을과":"종합민원실","광명4동":"종합민원실","광명1동":"종합민원실",
    "시민소통관":"시민소통관","체육진흥과":"체육진흥과",
    "도시농업과":"도시농업과","축산과":"도시농업과",
    "공원관리과":"공원관리과","정원도시과":"정원도시과",
    "문화관광과":"문화관광과","교육청소년과":"교육청소년과","탄소중립과":"탄소중립과",
    "종합건설사업소":"도로과","건설본부":"도로과","감사위원회":"종합민원실",
}

def norm(raw: Optional[str]) -> str:
    if not raw or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = str(raw).strip()
    for pat in (r"^(경기도\s*)?광명시\s*", r"^충청남도\s*", r"^아산시\s*", r"^경기도\s*"):
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
    for tok in reversed(s.split()):
        if tok in DEPT_MAP:
            return DEPT_MAP[tok]
    if s in DEPT_MAP:
        return DEPT_MAP[s]
    if "소방" in s:                               return "재난상황실"
    if any(k in s for k in ("종합건설사업소","건설본부")): return "도로과"
    if "감사위원회" in s:                          return "종합민원실"
    return s


# ==========================================================================
# 키워드
# ==========================================================================
TGT = (
    "도로","포장","포트홀","함몰","싱크홀","차도","아스팔트","침하","노면",
    "하수","하수관","맨홀","역류","상수도","배수관","오수","누수","수압",
    "불법건축","건축물","가설","증축","건축허가","가림막",
    "소음","악취","쓰레기","무단투기","대기","먼지","폐기물",
    "주정차","불법주정차","신호등","교통","주차","횡단보도","과속","버스",
    "태풍","호우","폭우","재난","대설","지진","장마",
)
DCY = ("날씨","우천","비가","폭우","호우","태풍","대설","장마",
       "짜증","스트레스","감정","힘듭")

def has_tgt(t: str) -> bool: return any(k in t for k in TGT)
def has_dcy(t: str) -> bool: return any(k in t for k in DCY)


# ==========================================================================
# 라우터
# ==========================================================================
RULES: List[Tuple[Sequence[str], str]] = [
    (["재개발","아파트","주택","조합","분양","사업지구","균형개발","신도시","택지",
      "이주","철거","입주","임대주택","공공주택","건축허가","용적률","주택건설",
      "도시개발","정비구역","시공사","LH","한국토지주택","개발사업","주거"], "주택개발과"),
    (["청원","시민의견","주민설명","설명회","공청회","시민참여","소통센터"], "시민소통관"),
    (["체육","운동장","구장","축구","야구","배구","체육시설","수영장","체육관"], "체육진흥과"),
    (["농로","텃밭","도시농업","유기농","영농"], "도시농업과"),
    (["공원","산책로","광장","수목","숲길"], "공원관리과"),
    (["정원","가로수","조경","수목전지"], "정원도시과"),
    (["불법주정차","주정차","노상주정차","신호등","교통안전","버스","정류장",
      "과속","횡단보도","교통카드","도시교통"], "교통과"),
    (["불법건축","불법 건축","가림막","무단가설","불법 증축","건축물"], "건축과"),
    (["소음","악취","쓰레기 무단","무단투기","대기오염","먼지"], "환경과"),
    (["태풍","호우","낙뢰","지진","재난","폭우","대설","장마"], "재난과"),
    (["하수","하수관","맨홀","역류","상수도","배수관","오수","지하시설"], "상수도사업본부"),
    (["도로","포장","포트홀","함몰","싱크홀","차도","아스팔트","포장파손"], "도로과"),
]

def route_heuristic(text: str) -> str:
    t = text or ""
    if any(k in t for k in ("날씨","우천","비가","폭우","호우","태풍","대설","장마")):
        return "재난과"
    for kws, dept in RULES:
        if any(k in t for k in kws):
            return dept
    return "종합민원실"

def route_pure_llm(text: str) -> str:
    """Baseline-3 / Ablation-A: 온톨로지 제약 없이 LLM 직접 예측."""
    if use_mock() or OpenAI is None:
        return "종합민원실"
    dept_list = ", ".join(sorted(set(DEPT_MAP.values())))
    prompt = (
        f"너는 한국 지방자치단체 민원 배정 시스템이다.\n"
        f"민원 텍스트를 읽고 아래 부서 목록 중 가장 적합한 부서 이름 하나만 출력하라.\n"
        f"부서 목록: {dept_list}\n\n민원 텍스트:\n{text}\n\n"
        f"출력 형식: 부서명만 (예: 도로과)"
    )
    try:
        resp = _client().chat.completions.create(
            model=_model(),
            messages=[{"role": "system", "content": "한국 민원 배정 전문가. 부서명만 출력."},
                       {"role": "user",   "content": prompt}],
            temperature=0.0,
        )
        raw = re.sub(r"<think>[\s\S]*?</think>",
                     "", resp.choices[0].message.content or "").strip()
        for dept in sorted(set(DEPT_MAP.values()), key=len, reverse=True):
            if dept in raw:
                return dept
        return norm(raw) or "종합민원실"
    except Exception as e:
        logger.debug("Pure LLM 실패: %s", e)
        return "종합민원실"

def route_neuro_sym(text: str, ext: Dict[str, Any]) -> str:
    """Ablation-C / Proposed: LLM 추출 + 온톨로지 충돌 해결."""
    depts, _, _ = apply_conflict(
        str(ext.get("Hidden_Cause", "")),
        ext.get("Visible_Clue", []) or [],
    )
    d0 = depts[0] if depts else "종합민원실"
    if d0 != "종합민원실(1차 배정)":
        return d0
    blob = (text or "") + " " + str(ext.get("Hidden_Cause", ""))
    for kws, dept in RULES:
        if any(k in blob for k in kws):
            return dept
    return "종합민원실"


# ==========================================================================
# TF-IDF + SVM (80/20 분리 학습)
# ==========================================================================
class SVMBaseline:
    def __init__(self) -> None:
        self._model: Any = None
        self._ok = False

    def fit(self, tr_texts: List[str], tr_labels: List[str]) -> None:
        try:
            from sklearn.pipeline import Pipeline
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.svm import LinearSVC
        except ImportError:
            logger.warning("scikit-learn 없음 → TF-IDF+SVM 비활성화")
            return
        if len(set(tr_labels)) < 2:
            logger.warning("TF-IDF+SVM: 클래스 1개뿐 → 학습 생략")
            return
        self._model = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4),
                max_features=50_000, sublinear_tf=True)),
            ("clf", LinearSVC(max_iter=2000, C=1.0)),
        ])
        self._model.fit(tr_texts, tr_labels)
        self._ok = True
        tr_acc = sum(p == l for p, l in zip(self._model.predict(tr_texts), tr_labels)) / len(tr_labels)
        logger.info("TF-IDF+SVM: train=%d건(%d클래스) train_acc=%.4f",
                    len(tr_texts), len(set(tr_labels)), tr_acc)

    def predict(self, text: str) -> str:
        if not self._ok:
            return "종합민원실"
        try:
            return str(self._model.predict([text])[0])
        except Exception:
            return "종합민원실"


# ==========================================================================
# LLM-as-Judge
# ==========================================================================
@dataclass
class JudgeResult:
    proposed_preferred: bool
    confidence: str
    rationale: str
    model_used: str = ""

def llm_judge_call(text: str, gt: str, prop: str, judge_num: int = 1) -> JudgeResult:
    """단일 LLM judge 호출. judge_num에 따라 다른 모델 사용 (순환편향 완화)."""
    null = JudgeResult(False, "n/a", "", "")
    if use_mock() or OpenAI is None or gt == prop:
        return null

    # Judge 1: 추출 모델, Judge 2: judge 모델 (순환편향 완화)
    is_judge = (judge_num == 2)
    schema = (
        '출력은 JSON만:\n'
        '{"proposed_preferred": true/false, '
        '"confidence": "high"|"medium"|"low", '
        '"primary_criterion": "legal_mandate"|"organizational_jurisdiction"|"factual_fit"|"unclear", '
        '"rationale_ko": "한 문장 한국어 근거"}'
    )
    prompt = (
        f"너는 행정 감사관이다.\n"
        f"민원 원문: {text[:500]}\n"
        f"운영 배정(Baseline): [{gt}]  제안 배정(Proposed): [{prop}]\n\n"
        f"법령상 관할·조직상 담당·사실관계 적합성을 고려할 때, "
        f"제안 배정이 운영 배정보다 행정적으로 명백히 더 타당한가?\n"
        f"판정 원칙(보수적): 제안이 명백히 우위일 때만 true. "
        f"애매하거나 동등하면 false. 운영 배정이 법령상 타당하면 false.\n\n{schema}"
    )
    try:
        model = _model(judge=is_judge)
        resp  = _client(judge=is_judge).chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "행정 감사·민원 배당 타당성 평가. JSON만 출력. 보수적 판정."},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.0,
        )
        raw  = re.sub(r"<think>[\s\S]*?</think>",
                      "", resp.choices[0].message.content or "").strip()
        data = _parse_json(raw)
        if data:
            p = data.get("proposed_preferred", False)
            if isinstance(p, str):
                p = p.strip().lower() in ("true", "1", "yes", "예")
            return JudgeResult(
                proposed_preferred=bool(p),
                confidence=str(data.get("confidence", "")).strip() or "unspecified",
                rationale=str(data.get("rationale_ko", data.get("rationale", ""))).strip(),
                model_used=model,
            )
    except Exception as e:
        logger.debug("Judge%d 실패: %s", judge_num, e)
    return null


# ==========================================================================
# 통계 함수 (학술용)
# ==========================================================================

def _norm_sf(z: float) -> float:
    """표준정규분포 상단 누적(scipy 없이). Abramowitz & Stegun 근사."""
    if z < 0:
        return 1.0 - _norm_sf(-z)
    t = 1.0 / (1.0 + 0.2316419 * z)
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
           + t * (-1.821255978 + t * 1.330274429))))
    return poly * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def exact_mcnemar(b01: int, b10: int) -> Dict[str, Any]:
    """
    McNemar 검정 (paired nominal data).
    - n <= 25: Exact binomial (2-sided)
    - n > 25 : Chi-square with continuity correction (표준 학술 관행)
    두 경우 모두 논문에 보고 가능. method 키로 구분.
    """
    n   = b01 + b10
    or_ = (b01 / b10) if b10 > 0 else float("inf")
    if n == 0:
        return {"n_discordant": 0, "p_value": float("nan"),
                "odds_ratio": float("nan"), "b01": 0, "b10": 0, "method": "n/a"}

    if n <= 25:
        # Exact 2-sided binomial
        m = min(b01, b10)
        log_p = float("-inf")
        log_half_n = n * math.log(0.5)
        for i in range(0, m + 1):
            log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
            # log-sum-exp
            if math.isinf(log_p):
                log_p = log_term
            else:
                mx = max(log_p, log_term)
                log_p = mx + math.log(math.exp(log_p - mx) + math.exp(log_term - mx))
        p = min(1.0, 2.0 * math.exp(log_p))
        method = "exact_binomial"
    else:
        # Chi-square with continuity correction (Yates)
        # 논문에서 McNemar (1947) 인용 시 이 방식이 표준
        try:
            from scipy.stats import chi2 as _chi2
            chi_sq = (abs(b01 - b10) - 1) ** 2 / n
            p = float(_chi2.sf(chi_sq, df=1))
        except ImportError:
            # scipy 없을 때: 정규 근사
            z = (abs(b01 - b10) - 1) / math.sqrt(n)
            p = min(1.0, 2.0 * _norm_sf(z))
        method = "chi2_continuity_correction"

    return {"n_discordant": n, "p_value": p, "odds_ratio": or_,
            "b01": b01, "b10": b10, "method": method}


def bootstrap_ci(
    gt: List[str], prop: List[str],
    verdicts: List[Optional[bool]],
    n_boot: int = 2000, seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap 95% CI for Adjusted Accuracy.
    반환: (point_estimate, ci_lo, ci_hi)
    """
    n = len(gt)
    if n == 0 or n_boot <= 0:
        return (0.0, float("nan"), float("nan"))

    def _adj(idxs: List[int]) -> float:
        match = sum(1 for i in idxs if prop[i] == gt[i])
        llm_  = sum(1 for i in idxs
                    if prop[i] != gt[i] and verdicts[i] is True)
        return (match + llm_) / len(idxs) if idxs else 0.0

    point = _adj(list(range(n)))
    rng   = random.Random(seed)
    stats = sorted(_adj([rng.randrange(n) for _ in range(n)]) for _ in range(n_boot))
    lo    = stats[max(0, int(0.025 * n_boot))]
    hi    = stats[min(len(stats) - 1, int(0.975 * n_boot))]
    return point, lo, hi


def cohen_kappa(a: List[int], b: List[int]) -> float:
    """Cohen κ (binary 0/1 lists)."""
    if len(a) != len(b) or len(a) < 2:
        return float("nan")
    n    = len(a)
    pa1  = sum(a) / n; pa0 = 1 - pa1
    pb1  = sum(b) / n; pb0 = 1 - pb1
    po   = sum(1 for i in range(n) if a[i] == b[i]) / n
    pe   = pa1 * pb1 + pa0 * pb0
    if abs(1 - pe) < 1e-12:
        return float("nan")
    return (po - pe) / (1 - pe)


def fleiss_kappa(ratings: List[List[int]], n_cats: int = 2) -> float:
    """
    Fleiss κ for multiple raters.
    ratings: List of [n_raters × n_categories] count vectors per subject.
    """
    N = len(ratings)
    if N == 0:
        return float("nan")
    n = sum(ratings[0]) if ratings else 0
    if n == 0:
        return float("nan")
    pj = [sum(row[j] for row in ratings) / (N * n) for j in range(n_cats)]
    Pe = sum(p ** 2 for p in pj)
    Pi = [
        (sum(row[j] ** 2 for j in range(n_cats)) - n) / (n * (n - 1))
        for row in ratings
    ]
    Pbar = sum(Pi) / N
    if abs(1 - Pe) < 1e-12:
        return float("nan")
    return (Pbar - Pe) / (1 - Pe)


# ==========================================================================
# 인간 평가 CSV 로더
# ==========================================================================
def load_human_adjudication(path: Path) -> pd.DataFrame:
    """
    row_id + human_proposed_preferred (1/0 또는 true/false) 열을 가진 CSV.
    """
    try:
        h = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        h = pd.read_csv(path, encoding="utf-8")
    h.columns = [str(c).strip() for c in h.columns]
    rid_col  = next((c for c in h.columns if c.lower() in ("row_id","rowid")), None)
    pref_col = next((c for c in h.columns
                     if c.lower() in ("human_proposed_preferred","human_judge",
                                      "reviewer_proposed_preferred")), None)
    if not rid_col or not pref_col:
        raise ValueError("인간 평가 CSV: row_id 와 human_proposed_preferred 열 필요")
    out = h[[rid_col, pref_col]].copy()
    out.rename(columns={rid_col: "row_id", pref_col: "human_raw"}, inplace=True)
    out["row_id"] = out["row_id"].astype(str)
    return out.drop_duplicates("row_id", keep="last")


def _parse_human_cell(x: Any) -> Optional[bool]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = str(x).strip().lower()
    if s in ("", "nan", "na", "미기재"):
        return None
    if s in ("1", "true", "yes", "y", "예", "o", "t"):
        return True
    if s in ("0", "false", "no", "n", "아니오", "x", "f"):
        return False
    return None


def hybrid_adjusted_accuracy(
    gt: List[str], prop: List[str],
    llm_v: List[Optional[bool]], human_v: List[Optional[bool]],
) -> Tuple[float, int, int, int]:
    """불일치: 인간 라벨 있으면 인간 우선, 없으면 LLM."""
    n     = len(gt)
    score = 0
    n_hov = 0   # 인간이 제안 우위로 인정한 건
    n_hlab = 0  # 인간 라벨이 있는 불일치 건 수
    n_llm  = 0  # LLM만 사용한 보정 건
    for i in range(n):
        if prop[i] == gt[i]:
            score += 1
            continue
        h = human_v[i] if i < len(human_v) else None
        l = llm_v[i]   if i < len(llm_v)   else None
        if h is not None:
            n_hlab += 1
            if h:
                score += 1
                n_hov += 1
        elif l is True:
            score += 1
            n_llm += 1
    return (score / n if n else 0.0), n_hov, n_hlab, n_llm


# ==========================================================================
# Gold Standard CSV 로더
# ==========================================================================
def load_gold_standard(path: Path) -> pd.DataFrame:
    try:
        g = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        g = pd.read_csv(path, encoding="utf-8")
    g.columns = [str(c).strip() for c in g.columns]
    rid_col  = next((c for c in g.columns if c.lower() in ("row_id","rowid")), "row_id")
    gold_col = next((c for c in g.columns
                     if c.lower() in ("gold_dept","gold_standard","human_gold","gold",
                                      "reviewer_final_dept")), None)
    if not gold_col:
        raise ValueError("Gold CSV: gold_dept 또는 reviewer_final_dept 열 필요")
    out = g[[rid_col, gold_col]].copy()
    out.rename(columns={rid_col: "row_id", gold_col: "gold_dept_raw"}, inplace=True)
    out["row_id"]         = out["row_id"].astype(str)
    out["gold_dept_norm"] = out["gold_dept_raw"].map(
        lambda x: norm(x) if pd.notna(x) and str(x).strip() else "")
    return out


# ==========================================================================
# 메트릭 계산 (완전판)
# ==========================================================================
def compute_metrics(
    gt: List[str], pred: List[str],
    texts: Optional[List[str]] = None,
    name: str = "",
) -> Dict[str, Any]:
    try:
        from sklearn.metrics import (accuracy_score, f1_score,
                                     precision_score, recall_score,
                                     confusion_matrix)
    except ImportError:
        n = len(gt)
        return {"model": name, "n": n,
                "accuracy": sum(g == p for g, p in zip(gt, pred)) / n if n else 0.0}

    # NaN/float/None 완전 제거 후 문자열 강제 변환
    import math as _math
    valid_mask = [
        i for i in range(len(gt))
        if gt[i] is not None and pred[i] is not None
        and not (isinstance(gt[i],   float) and _math.isnan(gt[i]))
        and not (isinstance(pred[i], float) and _math.isnan(pred[i]))
        and str(gt[i]).strip() not in ("", "nan", "SKIP")
        and str(pred[i]).strip() not in ("", "nan", "SKIP")
    ]
    if not valid_mask:
        return {"model": name, "n": 0, "accuracy": float("nan"),
                "macro_f1": float("nan"), "weighted_f1": float("nan")}
    gt   = [str(gt[i])   for i in valid_mask]
    pred = [str(pred[i]) for i in valid_mask]
    if texts:
        texts = [texts[i] for i in valid_mask]
    n      = len(gt)
    labels = sorted(set(gt) | set(pred))
    acc    = accuracy_score(gt, pred)
    f1_m   = f1_score(gt, pred, average="macro",    labels=labels, zero_division=0)
    f1_w   = f1_score(gt, pred, average="weighted", labels=labels, zero_division=0)

    base_preds = [route_heuristic(t) for t in (texts or [])]
    bw = [i for i, (g, b) in enumerate(zip(gt, base_preds)) if g != b]
    ecr       = (sum(1 for i in bw if pred[i] == gt[i]) / len(bw)
                 if bw else float("nan"))
    dcy_idx   = [i for i in bw if texts and has_dcy(texts[i])]
    decoy_ecr = (sum(1 for i in dcy_idx if pred[i] == gt[i]) / len(dcy_idx)
                 if dcy_idx else float("nan"))

    b01 = sum(1 for i in range(n) if base_preds[i] != gt[i] and pred[i] == gt[i]) if texts else 0
    b10 = sum(1 for i in range(n) if base_preds[i] == gt[i] and pred[i] != gt[i]) if texts else 0

    f1c   = f1_score(gt, pred, average=None, labels=labels, zero_division=0)
    prec  = precision_score(gt, pred, average=None, labels=labels, zero_division=0)
    rec   = recall_score(gt, pred, average=None, labels=labels, zero_division=0)
    cw    = {
        lab: {"precision": float(prec[i]), "recall": float(rec[i]),
              "f1": float(f1c[i]), "support": gt.count(lab)}
        for i, lab in enumerate(labels)
    }
    cm    = confusion_matrix(gt, pred, labels=labels).tolist()

    return {
        "model":                      name,
        "n":                          n,
        "accuracy":                   float(acc),
        "macro_f1":                   float(f1_m),
        "weighted_f1":                float(f1_w),
        "error_correction_rate":      float(ecr),
        "decoy_error_correction_rate":float(decoy_ecr),
        "n_baseline_errors":          len(bw),
        "n_decoy_baseline_errors":    len(dcy_idx),
        "mcnemar_vs_heuristic":       exact_mcnemar(b01, b10),
        "classwise":                  cw,
        "confusion_matrix":           cm,
        "confusion_labels":           labels,
    }


def _prl(lines: List[str]) -> None:
    for l in lines:
        _tqdm.write(l) if TQDM_OK else print(l)


def print_summary(mlist: List[Dict[str, Any]], name: str) -> None:
    def _f(v: Any) -> str:
        return f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else "  n/a"
    _prl(
        [f"\n{'='*72}", f"[{name}] 모델별 성능 비교", f"{'='*72}",
         f"{'모델':<38} {'Acc':>7} {'MacF1':>7} {'WtF1':>7} {'ECR':>7}", "-" * 64]
        + [f"{m.get('model','?')[:37]:<38} "
           f"{_f(m.get('accuracy', float('nan'))):>7} "
           f"{_f(m.get('macro_f1', float('nan'))):>7} "
           f"{_f(m.get('weighted_f1', float('nan'))):>7} "
           f"{_f(m.get('error_correction_rate', float('nan'))):>7}"
           for m in mlist]
        + [f"{'='*72}\n"]
    )


def save_cm(m: Dict[str, Any], out_dir: Path, tag: str) -> None:
    cm, labels = m.get("confusion_matrix"), m.get("confusion_labels")
    if not cm or not labels:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^a-z0-9]", "_", tag.lower())[:30].strip("_")
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        out_dir / f"cm_{safe}.csv", encoding="utf-8-sig")


# ==========================================================================
# 데이터 로더
# ==========================================================================
GWM_FIELDS = {"도로교통", "도시안전", "청소환경", "공원녹지"}

def load_gwangmyeong(raw_dir: Path) -> pd.DataFrame:
    seen: Set[str] = set()
    cands = []
    for p in sorted(raw_dir.iterdir()):
        if p.suffix.lower() == ".csv" and ("광명" in p.name or "gwangmyeong" in p.name.lower()):
            if p.stem.lower() not in seen:
                seen.add(p.stem.lower())
                cands.append(p)
    if not cands:
        logger.warning("광명 CSV 없음: %s", raw_dir)
        return pd.DataFrame()
    frames = []
    for p in cands:
        for enc in ("cp949", "utf-8-sig", "utf-8"):
            try:
                frames.append(pd.read_csv(p, encoding=enc))
                logger.info("광명 로드: %s (%d행)", p.name, len(frames[-1]))
                break
            except Exception:
                continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "민원분야" in df.columns:
        b = len(df)
        df = df[df["민원분야"].isin(GWM_FIELDS)].copy()
        logger.info("광명 도메인 필터: %d → %d행", b, len(df))
    tc = "제목"    if "제목"    in df.columns else None
    dc = "담당부서" if "담당부서" in df.columns else None
    out = pd.DataFrame()
    out["complaint_text"] = df[tc].fillna("").astype(str).str.strip() if tc else ""
    out["assigned_dept"]  = df[dc].fillna("").astype(str).str.strip() if dc else ""
    out["__source"]       = "gwangmyeong"
    out["received_at"]    = df.get("접수일시", pd.Series([""]*len(df))).fillna("").astype(str)
    out["region"]         = df.get("지역",    pd.Series([""]*len(df))).fillna("").astype(str)
    return out[out["complaint_text"].str.len() > 0].reset_index(drop=True)


def _s(df: pd.DataFrame, col: str) -> pd.Series:
    return (df[col].fillna("").astype(str).str.strip()
            if col in df.columns
            else pd.Series([""] * len(df), index=df.index))

def _rx(path: Path, sheet: str) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_excel(path, sheet_name=sheet, header=1, engine="openpyxl")
    except Exception as e:
        logger.warning("시트 생략 [%s/%s]: %s", path.name, sheet, e)
        return None
    if df.empty or len(df.columns) < 3:
        return None
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    return df

def load_chungnam_elec(raw_dir: Path) -> pd.DataFrame:
    parts = []
    for path in raw_dir.glob("*.xlsx"):
        if "전자민원" not in path.name:
            continue
        xl = pd.ExcelFile(path, engine="openpyxl")
        for sheet in xl.sheet_names:
            df = _rx(path, sheet)
            if df is None or "민원명" not in df.columns:
                continue
            text = (_s(df, "민원명") + "\n" + _s(df, "민원요지")).str.strip()
            sub  = pd.DataFrame({
                "complaint_text": text, "assigned_dept": _s(df, "처리부서"),
                "__source": "chungnam", "chungnam_channel": "electronic",
                "source_sheet": sheet,
            })
            sub = sub[sub["complaint_text"].str.len() > 0]
            if not sub.empty:
                parts.append(sub)
                logger.info("  전자민원 [%s/%s]: %d행", path.name, sheet, len(sub))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

def load_chungnam_sinmungo(raw_dir: Path) -> pd.DataFrame:
    parts = []
    for path in raw_dir.glob("*.xlsx"):
        if "국민신문고" not in path.name:
            continue
        xl = pd.ExcelFile(path, engine="openpyxl")
        for sheet in xl.sheet_names:
            df = _rx(path, sheet)
            if df is None:
                continue
            cc  = {re.sub(r"\s+", "", c): c for c in df.columns}
            tk  = cc.get("제목"); bk = cc.get("요지")
            dk  = cc.get("처리부서"); nk = cc.get("처리부서국")
            if not tk or not dk:
                continue
            body = _s(df, bk) if bk else pd.Series([""] * len(df))
            dnat = _s(df, nk) if nk else pd.Series([""] * len(df))
            full = (dnat + " " + _s(df, dk)).str.strip()
            text = (_s(df, tk) + "\n" + body).str.strip()
            sub  = pd.DataFrame({
                "complaint_text": text, "assigned_dept": full,
                "__source": "chungnam", "chungnam_channel": "sinmungo",
                "source_sheet": sheet,
            })
            sub = sub[sub["complaint_text"].str.len() > 0]
            if not sub.empty:
                parts.append(sub)
                logger.info("  국민신문고 [%s/%s]: %d행", path.name, sheet, len(sub))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def prepare_data(raw_dir: Path, out_dir: Path) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res: Dict[str, int] = {}
    for name, loader, fname in [
        ("gwangmyeong",       lambda: load_gwangmyeong(raw_dir),      "gwangmyeong_complaints.csv"),
        ("chungnam_elec",     lambda: load_chungnam_elec(raw_dir),     "chungnam_elec_complaints.csv"),
        ("chungnam_sinmungo", lambda: load_chungnam_sinmungo(raw_dir), "chungnam_sinmungo_complaints.csv"),
    ]:
        df = loader()
        if not df.empty:
            df.to_csv(out_dir / fname, index=False, encoding="utf-8-sig")
            logger.info("%s → %d행 저장", name, len(df))
            res[name] = len(df)
    return res


def load_processed(csv_path: Path, min_len: int = 10,
                   domain_filter: bool = False) -> pd.DataFrame:
    if not csv_path.is_file():
        logger.error("CSV 없음: %s", csv_path)
        return pd.DataFrame()
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(csv_path, encoding="utf-8")
    df["complaint_text"] = df["complaint_text"].fillna("").astype(str)
    df["assigned_dept"]  = df["assigned_dept"].fillna("").astype(str)
    df = df[(df["complaint_text"].str.len() >= min_len) &
            (df["assigned_dept"].str.len() > 0)].copy()
    if domain_filter:
        b = len(df)
        df = df[df["complaint_text"].map(has_tgt)].copy()
        logger.info("도메인 필터: %d → %d행", b, len(df))
    df = df.reset_index(drop=True)
    src = df["__source"].astype(str) if "__source" in df.columns else pd.Series(["x"] * len(df))
    df["row_id"] = df.index.astype(str) + "_" + src
    return df


def sample_pool(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or len(pool) <= n:
        return pool.copy()
    return pool.sample(n=n, random_state=seed).reset_index(drop=True)


# ==========================================================================
# 메인 배치 실행
# ==========================================================================
def run_batch(
    dataset_name: str,
    pool: pd.DataFrame,
    n_samples: int,
    seed: int,
    out_dir: Path,
    train_ratio: float = 0.8,
    checkpoint_every: int = 50,
    resume: bool = False,
    llm_judge_flag: bool = False,
    llm_judge_delay: float = 0.0,
    bootstrap_samples: int = 2000,
    skip_pure_llm: bool = False,
    human_adj_csv: Optional[Path] = None,
    gold_csv: Optional[Path] = None,
    build_graph: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path    = out_dir / "checkpoint.csv"
    final_path = out_dir / "evaluation_results.csv"

    # 체크포인트 복구
    done: Set[str] = set()
    rows: List[Dict[str, Any]] = []
    if resume and ck_path.is_file():
        prev = pd.read_csv(ck_path, encoding="utf-8-sig")
        rows = prev.to_dict("records")
        done = set(prev["row_id"].astype(str))
        logger.info("[%s] 체크포인트 복구: %d건", dataset_name, len(done))

    # TF-IDF+SVM 80/20 분리 학습
    svm = SVMBaseline()
    all_texts  = pool["complaint_text"].tolist()
    all_labels = [norm(d) for d in pool["assigned_dept"].tolist()]
    idx = list(range(len(pool)))
    random.Random(seed).shuffle(idx)
    cut = int(len(pool) * train_ratio)
    svm.fit([all_texts[i] for i in idx[:cut]],
            [all_labels[i] for i in idx[:cut]])

    # Gold Standard 로드
    gold_df: Optional[pd.DataFrame] = None
    if gold_csv and gold_csv.is_file():
        try:
            gold_df = load_gold_standard(gold_csv)
            logger.info("Gold Standard 로드: %d행", len(gold_df))
        except Exception as e:
            logger.warning("Gold CSV 로드 실패: %s", e)

    sample = sample_pool(pool, n_samples, seed)
    logger.info("[%s] 평가 시작: %d건 (풀: %d건)", dataset_name, len(sample), len(pool))
    pbar = make_pbar(len(sample), f"[{dataset_name[:28]}]")

    for _, row in sample.iterrows():
        rid  = str(row["row_id"])
        if rid in done:
            pbar.update(1)
            continue
        text = str(row["complaint_text"])
        gt   = str(row["assigned_dept"]).strip()
        t0   = time.perf_counter()

        b1 = route_heuristic(text)
        b2 = svm.predict(text)
        b3 = route_pure_llm(text) if not skip_pure_llm else "SKIP"

        try:
            ext = neural_extract(text, FEW_SHOT)
            err = ""
        except Exception as e:
            ext = _mock_extract(text)
            err = str(e)[:200]

        ab_c = route_neuro_sym(text, ext)

        # rdflib 감사 로그 (선택)
        graph_triples = 0
        if build_graph:
            g = build_ontology_graph(ext, ab_c)
            if g:
                graph_triples = len(g)

        rows.append({
            "row_id":           rid,
            "complaint_excerpt":text[:400],
            "ground_truth":     gt,
            "gt_norm":          norm(gt),
            # Gold (있을 때만)
            "gold_norm":        "",
            # Baselines
            "heuristic":        b1, "heuristic_norm":  norm(b1),
            "tfidf_svm":        b2, "tfidf_svm_norm":  norm(b2),
            "pure_llm":         b3, "pure_llm_norm":   norm(b3) if b3 != "SKIP" else "SKIP",
            # Ablation
            "ablation_a_norm":  norm(b3) if b3 != "SKIP" else "SKIP",
            "ablation_b_norm":  norm(b1),
            "ablation_c_norm":  norm(ab_c),
            "proposed_norm":    norm(ab_c),
            # 메타
            "has_decoy":        has_dcy(text),
            "hidden_cause":     ext.get("Hidden_Cause", "")[:200],
            "visible_clue_json":json.dumps(ext.get("Visible_Clue", []), ensure_ascii=False),
            "decoy_json":       json.dumps(ext.get("Decoy", []), ensure_ascii=False),
            "graph_triples":    graph_triples,
            "source":           str(row.get("__source", "")),
            "channel":          str(row.get("chungnam_channel", "")),
            "elapsed_sec":      round(time.perf_counter() - t0, 3),
            "error":            err,
        })
        done.add(rid)
        pbar.update(1)
        pbar.set_postfix(
            gt=norm(gt)[:8], prop=norm(ab_c)[:8], heur=norm(b1)[:8], refresh=False)

        if len(rows) % checkpoint_every == 0:
            pd.DataFrame(rows).to_csv(ck_path, index=False, encoding="utf-8-sig")

    pbar.close()
    df = pd.DataFrame(rows)

    # Gold 주입
    if gold_df is not None and not gold_df.empty:
        df["row_id"] = df["row_id"].astype(str)
        df = df.merge(gold_df[["row_id", "gold_dept_norm"]],
                      on="row_id", how="left", suffixes=("", "_g"))
        if "gold_dept_norm_g" in df.columns:
            df["gold_norm"] = df["gold_dept_norm_g"].fillna("")
            df.drop(columns=["gold_dept_norm_g"], inplace=True)
        elif "gold_dept_norm" in df.columns:
            df["gold_norm"] = df["gold_dept_norm"].fillna("")

    # 평가 기준: Gold 있으면 우선, 없으면 운영 라벨
    df["eval_gt"] = df.apply(
        lambda r: r["gold_norm"] if str(r.get("gold_norm","")).strip() else r["gt_norm"],
        axis=1,
    )

    df.to_csv(ck_path,    index=False, encoding="utf-8-sig")
    df.to_csv(final_path, index=False, encoding="utf-8-sig")
    logger.info("[%s] 평가 완료: %d건 → %s", dataset_name, len(df), final_path)

    if df.empty:
        return

    gt_l   = df["eval_gt"].tolist()
    txt_l  = df["complaint_excerpt"].tolist()

    TAG = {
        "Baseline-1: Heuristic":              "b1_heuristic",
        "Baseline-2: TF-IDF+SVM":             "b2_tfidf_svm",
        "Baseline-3/Ablation-A: Pure LLM":    "b3_pure_llm",
        "Ablation-B: Pure Symbolic":           "ab_b_symbolic",
        "Ablation-C/Proposed: Neuro-Symbolic": "ab_c_proposed",
    }

    def _calc(col: str, name: str) -> Dict[str, Any]:
        if col not in df.columns:
            return {}
        preds = df[col].astype(str).tolist()
        valid = [(g, p, t) for g, p, t in zip(gt_l, preds, txt_l) if p != "SKIP"]
        if not valid:
            return {}
        g_v, p_v, t_v = zip(*valid)
        return compute_metrics(list(g_v), list(p_v), list(t_v), name)

    all_m: List[Dict[str, Any]] = []
    for col, name in [
        ("heuristic_norm",  "Baseline-1: Heuristic"),
        ("tfidf_svm_norm",  "Baseline-2: TF-IDF+SVM"),
        ("pure_llm_norm",   "Baseline-3/Ablation-A: Pure LLM"),
        ("ablation_b_norm", "Ablation-B: Pure Symbolic"),
        ("ablation_c_norm", "Ablation-C/Proposed: Neuro-Symbolic"),
    ]:
        m = _calc(col, name)
        if m:
            all_m.append(m)
            save_cm(m, out_dir, TAG.get(name, name))

    print_summary(all_m, dataset_name)

    (out_dir / "metrics_all_models.json").write_text(
        json.dumps(all_m, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # 클래스별 상세 (Proposed)
    pm = next((m for m in all_m if "Proposed" in m.get("model", "")), None)
    if pm and "classwise" in pm:
        pd.DataFrame([{"dept": k, **v} for k, v in pm["classwise"].items()]
                     ).sort_values("f1", ascending=False).to_csv(
            out_dir / "classwise_proposed.csv", index=False, encoding="utf-8-sig")

    # 절제 연구 요약
    ab = [m for m in all_m if "Ablation" in m.get("model","") or "Proposed" in m.get("model","")]
    if ab:
        pd.DataFrame([{
            "model":       m["model"],
            "accuracy":    m.get("accuracy"),
            "macro_f1":    m.get("macro_f1"),
            "weighted_f1": m.get("weighted_f1"),
            "ecr":         m.get("error_correction_rate"),
        } for m in ab]).to_csv(
            out_dir / "ablation_summary.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # LLM-as-Judge (Dual-Judge Consensus + Bootstrap CI)
    # ------------------------------------------------------------------
    if llm_judge_flag:
        gt_s    = df["eval_gt"].astype(str)
        prop_s  = df["proposed_norm"].astype(str)
        n_total = len(df)

        # Judge 1 (추출 모델)
        verdicts_j1: List[Optional[bool]] = []
        verdicts_j2: List[Optional[bool]] = []
        details_j1:  List[Optional[JudgeResult]] = []
        details_j2:  List[Optional[JudgeResult]] = []

        jp = make_pbar(n_total, f"[Judge]{dataset_name[:16]}")
        for _, row in df.iterrows():
            g   = str(row["eval_gt"])
            p   = str(row["proposed_norm"])
            txt = str(row["complaint_excerpt"])
            if g == p:
                verdicts_j1.append(None); verdicts_j2.append(None)
                details_j1.append(None);  details_j2.append(None)
            else:
                r1 = llm_judge_call(txt, g, p, judge_num=1)
                r2 = llm_judge_call(txt, g, p, judge_num=2)
                verdicts_j1.append(r1.proposed_preferred)
                verdicts_j2.append(r2.proposed_preferred)
                details_j1.append(r1); details_j2.append(r2)
                if llm_judge_delay > 0:
                    time.sleep(llm_judge_delay)
            jp.update(1)
        jp.close()

        df["llm_judge_j1"] = verdicts_j1
        df["llm_judge_j2"] = verdicts_j2

        # Unanimous consensus (both_true — 논문 주 지표)
        unanimous: List[Optional[bool]] = [
            (True  if (v1 is True  and v2 is True)  else
             False if (v1 is not None and v2 is not None) else None)
            for v1, v2 in zip(verdicts_j1, verdicts_j2)
        ]
        df["llm_judge_unanimous"] = unanimous

        # String match 기반 Adjusted Accuracy (Judge1 기준)
        n_str = int((gt_s == prop_s).sum())
        n_j1  = sum(1 for i, v in enumerate(verdicts_j1)
                    if v is True and gt_s.iloc[i] != prop_s.iloc[i])
        n_unm = sum(1 for i, v in enumerate(unanimous)
                    if v is True and gt_s.iloc[i] != prop_s.iloc[i])

        adj_j1  = (n_str + n_j1)  / n_total if n_total else 0.0
        adj_unm = (n_str + n_unm) / n_total if n_total else 0.0

        # Bootstrap CI (unanimous consensus 기준 — 보수적)
        gt_list   = gt_s.tolist()
        prop_list = prop_s.tolist()
        pt_unm, ci_lo, ci_hi = bootstrap_ci(
            gt_list, prop_list, unanimous,
            n_boot=bootstrap_samples, seed=seed,
        )

        # Cohen κ between two judges (disagreement subset)
        dis_idx = [i for i in range(n_total) if gt_s.iloc[i] != prop_s.iloc[i]]
        qbin = [1 if verdicts_j1[i] is True else 0
                for i in dis_idx if verdicts_j1[i] is not None and verdicts_j2[i] is not None]
        gbin = [1 if verdicts_j2[i] is True else 0
                for i in dis_idx if verdicts_j1[i] is not None and verdicts_j2[i] is not None]
        kappa_j = cohen_kappa(qbin, gbin)

        # McNemar (unanimous consensus vs heuristic)
        heur_list = [norm(route_heuristic(t)) for t in txt_l]
        bw_h = [i for i in range(n_total) if heur_list[i] != gt_list[i]]
        b01_adj = sum(1 for i in bw_h if prop_list[i] == gt_list[i] or unanimous[i] is True)
        b10_adj = sum(1 for i in range(n_total)
                      if heur_list[i] == gt_list[i] and prop_list[i] != gt_list[i]
                      and unanimous[i] is not True)
        mc_adj = exact_mcnemar(b01_adj, b10_adj)

        logger.info(
            "Adjusted Accuracy — J1: %.4f  Unanimous: %.4f  95%%CI[%.4f,%.4f]  κ=%.4f",
            adj_j1, adj_unm, ci_lo, ci_hi, kappa_j,
        )

        adj_payload: Dict[str, Any] = {
            "n_total":                     n_total,
            "n_string_match":              n_str,
            "n_disagree":                  len(dis_idx),
            "adjusted_accuracy_judge1":    adj_j1,
            "adjusted_accuracy_unanimous": adj_unm,
            "adjusted_accuracy_unanimous_bootstrap_ci95": [ci_lo, ci_hi],
            "bootstrap_samples":           bootstrap_samples,
            "cohen_kappa_j1_vs_j2_on_disagree": kappa_j,
            "mcnemar_adjusted_vs_heuristic":     mc_adj,
            "judge1_model":  details_j1[next((i for i,d in enumerate(details_j1) if d), 0)].model_used
                             if any(d for d in details_j1) else _model(),
            "judge2_model":  details_j2[next((i for i,d in enumerate(details_j2) if d), 0)].model_used
                             if any(d for d in details_j2) else _judge_model(),
        }

        # ------------------------------------------------------------------
        # 인간 검수 연동 (human_adjudication_csv)
        # ------------------------------------------------------------------
        if human_adj_csv and human_adj_csv.is_file():
            try:
                hdf = load_human_adjudication(human_adj_csv)
                lut = hdf.set_index("row_id")["human_raw"].to_dict()
                human_v: List[Optional[bool]] = [
                    _parse_human_cell(lut.get(str(row["row_id"])))
                    for _, row in df.iterrows()
                ]
                df["human_preferred"] = human_v

                # Hybrid Adjusted Accuracy
                hyb, n_hov, n_hlab, n_llm_only = hybrid_adjusted_accuracy(
                    gt_list, prop_list, verdicts_j1, human_v)

                # Cohen κ (LLM J1 vs Human, disagreement)
                kappa_lh_a, kappa_lh_b = [], []
                for i in dis_idx:
                    h = human_v[i]
                    l = verdicts_j1[i]
                    if h is not None and l is not None:
                        kappa_lh_a.append(1 if l else 0)
                        kappa_lh_b.append(1 if h else 0)
                kappa_lh = cohen_kappa(kappa_lh_a, kappa_lh_b)

                # Fleiss κ (인간 평가자 수 추론)
                rater_cols = [c for c in hdf.columns if c.startswith("Rater") or "rater" in c.lower()]
                fleiss_k = float("nan")
                if rater_cols:
                    ratings = []
                    for _, hrow in hdf.iterrows():
                        yes = sum(1 for c in rater_cols
                                  if _parse_human_cell(hrow.get(c)) is True)
                        no  = sum(1 for c in rater_cols
                                  if _parse_human_cell(hrow.get(c)) is False)
                        ratings.append([yes, no])
                    fleiss_k = fleiss_kappa(ratings, n_cats=2)

                logger.info(
                    "Hybrid Adj Acc: %.4f  인간라벨 불일치건: %d  κ(LLM vs Human): %.4f  Fleiss κ: %.4f",
                    hyb, n_hlab, kappa_lh, fleiss_k,
                )

                adj_payload.update({
                    "hybrid_adjusted_accuracy":          hyb,
                    "n_human_labels_on_disagree":        n_hlab,
                    "n_human_override_to_proposed":      n_hov,
                    "n_llm_only_overrides":              n_llm_only,
                    "cohen_kappa_llm_vs_human_disagree": kappa_lh,
                    "fleiss_kappa_human_raters":         fleiss_k,
                    "human_csv":                         str(human_adj_csv),
                })
            except Exception as e:
                logger.warning("인간 검수 CSV 처리 실패: %s", e)

        df.to_csv(out_dir / "results_with_judge.csv", index=False, encoding="utf-8-sig")
        (out_dir / "adjusted_metrics.json").write_text(
            json.dumps(adj_payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")

        # Judge audit log
        audit = []
        for i, (_, row) in enumerate(df.iterrows()):
            d1 = details_j1[i]; d2 = details_j2[i]
            if d1 is None and d2 is None:
                continue
            audit.append({
                "row_id":          row["row_id"],
                "eval_gt":         row["eval_gt"],
                "proposed_norm":   row["proposed_norm"],
                "j1_preferred":    verdicts_j1[i],
                "j2_preferred":    verdicts_j2[i],
                "unanimous":       unanimous[i],
                "j1_confidence":   d1.confidence if d1 else "",
                "j2_confidence":   d2.confidence if d2 else "",
                "j1_rationale":    d1.rationale  if d1 else "",
                "j2_rationale":    d2.rationale  if d2 else "",
            })
        if audit:
            pd.DataFrame(audit).to_csv(
                out_dir / "judge_audit.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 인간 평가 후보 추출
    # ------------------------------------------------------------------
    gt_s   = df["eval_gt"].astype(str)
    prop_s = df["proposed_norm"].astype(str)
    disc   = df[gt_s != prop_s].copy()
    if not disc.empty:
        if len(disc) > 50:
            disc = disc.sample(50, random_state=42)
        cols = [c for c in ["row_id","complaint_excerpt","eval_gt","proposed_norm",
                             "heuristic_norm","tfidf_svm_norm"] if c in disc.columns]
        disc[cols].rename(columns={"eval_gt":"ground_truth_norm"}).to_csv(
            out_dir / "human_eval_candidates.csv", index=False, encoding="utf-8-sig")
        logger.info("인간 평가 후보 %d건 → human_eval_candidates.csv", len(disc))

    logger.info("[%s] 모든 산출물 저장 완료 → %s", dataset_name, out_dir)


# ==========================================================================
# 진입점
# ==========================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Noise-Aware Hybrid Complaint Dispatch — 논문용 통합 실험")
    p.add_argument("--only",
                   choices=["gwangmyeong","chungnam_elec","chungnam_sinmungo"],
                   default=None)
    p.add_argument("--skip-prepare",     action="store_true")
    p.add_argument("--n-gwangmyeong",    type=int, default=0,
                   help="0=전수(약 1,582건)")
    p.add_argument("--n-chungnam-elec",  type=int, default=3000)
    p.add_argument("--n-chungnam-sinmungo", type=int, default=3000)
    p.add_argument("--seed",             type=int, default=42)
    p.add_argument("--min-text-len",     type=int, default=10)
    p.add_argument("--no-domain-filter", action="store_true")
    p.add_argument("--resume",           action="store_true")
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--train-ratio",      type=float, default=0.8,
                   help="TF-IDF+SVM 학습/평가 분리 비율 (기본 0.8)")
    p.add_argument("--llm-judge",        action="store_true",
                   help="Dual-LLM judge + Adjusted Accuracy + Bootstrap CI")
    p.add_argument("--llm-judge-delay",  type=float, default=0.0)
    p.add_argument("--bootstrap-samples",type=int, default=2000,
                   help="Bootstrap CI 반복 횟수")
    p.add_argument("--skip-pure-llm",   action="store_true",
                   help="Pure LLM 비교군 건너뜀 (속도 우선)")
    p.add_argument("--mock-llm",         action="store_true",
                   help="LLM 없이 Mock 모드 (테스트용)")
    p.add_argument("--build-graph",      action="store_true",
                   help="rdflib 3-layer Ontology Graph 생성 (감사 로그)")
    p.add_argument("--human-adjudication-csv", type=str, default="",
                   help="인간 검수 CSV (row_id + human_proposed_preferred)")
    p.add_argument("--gold-standard-csv",      type=str, default="",
                   help="Gold Standard CSV (row_id + gold_dept)")
    return p.parse_args()


def main() -> int:
    load_env()
    args = parse_args()

    if args.mock_llm:
        os.environ["LLM_BACKEND"] = "mock"

    if not use_mock():
        if check_ollama():
            logger.info("Ollama 연결 확인 ✓  추출=%s  판정=%s",
                        _ollama_model(), _judge_model())
        else:
            logger.warning("Ollama 연결 실패 → Mock 추출로 동작. "
                           "Ollama를 실행하고 올바른 모델을 pull 하세요.")

    raw_dir = PROJECT_ROOT / "data" / "raw"

    if not args.skip_prepare:
        logger.info("데이터 준비 중…")
        res = prepare_data(raw_dir, DATA_PROCESSED)
        print("\n=== 데이터 준비 완료 ===")
        for k, v in res.items():
            print(f"  {k}: {v:,}행")
        if not res:
            logger.error("데이터 없음. data/raw/ 폴더를 확인하세요.")
            return 1

    af          = not args.no_domain_filter
    human_csv   = Path(args.human_adjudication_csv) if args.human_adjudication_csv else None
    gold_csv    = Path(args.gold_standard_csv)       if args.gold_standard_csv       else None

    datasets = [
        # (key, csv_path, n_samples, domain_filter, out_dir, display_name)
        ("gwangmyeong",
         DATA_PROCESSED / "gwangmyeong_complaints.csv",
         args.n_gwangmyeong, False,
         RESULTS_ROOT / "gwangmyeong" / "filtered",
         "광명시 Filtered (Primary testbed)"),
        ("gwangmyeong",
         DATA_PROCESSED / "gwangmyeong_complaints.csv",
         0, True,
         RESULTS_ROOT / "gwangmyeong" / "full",
         "광명시 Full/Unfiltered (Boundary test)"),
        ("chungnam_elec",
         DATA_PROCESSED / "chungnam_elec_complaints.csv",
         args.n_chungnam_elec, af,
         RESULTS_ROOT / "chungnam" / "electronic",
         "충남 전자민원 (Cross-regional ch.1)"),
        ("chungnam_sinmungo",
         DATA_PROCESSED / "chungnam_sinmungo_complaints.csv",
         args.n_chungnam_sinmungo, af,
         RESULTS_ROOT / "chungnam" / "sinmungo",
         "충남 국민신문고 (Cross-regional ch.2)"),
    ]

    for key, csv_path, n_samp, dom_filter, out_dir, disp in datasets:
        if args.only not in (None, key):
            continue
        pool = load_processed(csv_path, args.min_text_len, dom_filter)
        if pool.empty:
            logger.warning("%s 데이터 없음, 건너뜀", disp)
            continue
        run_batch(
            dataset_name     = disp,
            pool             = pool,
            n_samples        = n_samp,
            seed             = args.seed,
            out_dir          = out_dir,
            train_ratio      = args.train_ratio,
            checkpoint_every = args.checkpoint_every,
            resume           = args.resume,
            llm_judge_flag   = args.llm_judge,
            llm_judge_delay  = args.llm_judge_delay,
            bootstrap_samples= args.bootstrap_samples,
            skip_pure_llm    = args.skip_pure_llm,
            human_adj_csv    = human_csv,
            gold_csv         = gold_csv,
            build_graph      = args.build_graph,
        )

    print("\n모든 실험 완료. 결과는 results/ 폴더에 저장되었습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
