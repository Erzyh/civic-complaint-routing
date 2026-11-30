"""
Plan B label mapping (names only; no complaint text is read).

광명  : unit level. Raw label -> unit in the rule version in force on the received date
        (build_ontology.map_label). 동 행정복지센터 labels have no unit in the rule -> unmapped.
충남  : bureau/기관 level. Only the 2023 rule (제3503호) is retrievable, and unit names
        changed many times in 2012–2022, so labels are scored at the parent 실·국/기관 of the
        2023 rule. Historical 실·국/기관 names are mapped to their 2023 successor by the
        crosswalk below (name continuity only). Labels with no identifiable 실·국/기관,
        or whose successor is ambiguous, are unmapped and reported.

Output: major-revision/ontology/label_map.csv  (corpus,row_id,ver,raw,eval_unit,level,reason)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
import route_v2 as R          # noqa: E402
import build_ontology as B    # noqa: E402

# Historical name (substring of the raw label) -> 2023 parent group. Order matters: first match wins.
CN_CROSSWALK = [
    ("감사위원회", "충청남도 감사위원회"),
    ("종합건설사업소", "충청남도 건설본부"),
    ("건설본부", "충청남도 건설본부"),          # 건설본부 서부/동부사무소 etc. (not 내포신도시건설본부, handled below)
    ("소방서", "소방서"),
    ("소방본부", "소방본부"),
    ("119특수대응단", "충청남도 119특수대응단"),
    ("보건환경연구원", "충청남도 보건환경연구원"),
    ("농업기술원", "충청남도 농업기술원"),
    ("산림자원연구소", "충청남도 산림자원연구소"),
    ("수산자원연구소", "충청남도 수산자원연구소"),
    ("동물위생시험소", "충청남도 동물위생시험소"),
    ("축산기술연구소", "충청남도 축산기술연구소"),
    ("인재개발원", "충청남도 인재개발원"),
    ("남부출장소", "충청남도 남부출장소"),
    ("자치경찰위원회", "충청남도 자치경찰위원회"),
    ("기획조정실", "기획조정실"), ("기획관리실", "기획조정실"),
    ("건설교통항만국", "건설교통국"), ("국토교통국", "건설교통국"), ("건설교통국", "건설교통국"),
    ("기후환경녹지국", "기후환경국"), ("환경녹지국", "기후환경국"), ("기후환경국", "기후환경국"),
    ("경제통상실", "산업경제실"), ("경제산업실", "산업경제실"), ("경제실", "산업경제실"),
    ("미래산업국", "산업경제실"), ("산업경제실", "산업경제실"),
    ("안전자치행정국", "자치안전실"), ("자치행정국", "자치안전실"), ("자치안전실", "자치안전실"),
    ("저출산보건복지실", "복지보건국"), ("보건복지국", "복지보건국"), ("복지보건국", "복지보건국"),
    ("문화체육관광국", "문화체육관광국"),
    ("농림축산국", "농림축산국"),
    ("해양수산국", "해양수산국"),
    ("균형발전국", "균형발전국"),
]
# 농수산국/농정국 were split; decide by the 과 name only
FARM_SEA = re.compile(r"(농수산국|농정국)")
# 재난안전실 was split: 하천 units went to 기후환경국, the rest to 자치안전실 (decided by the 과 name only)
DISASTER = re.compile(r"재난안전실")
SEA_UNIT = re.compile(r"(수산|어촌|해양|항만|어업)")
# successors not identifiable from names alone
CN_AMBIGUOUS = ("내포신도시건설본부", "내포신도시건설지원본부")

CN_MERGE_PARENT = {  # subdivisions scored as their 기관
    "충청남도 농업기술원 기술개발국": "충청남도 농업기술원",
    "충청남도 농업기술원 농촌지원국": "충청남도 농업기술원",
    "충청남도 보건환경연구원 감염병연구부": "충청남도 보건환경연구원",
    "충청남도 보건환경연구원 식약품연구부": "충청남도 보건환경연구원",
    "충청남도 보건환경연구원 대기연구부": "충청남도 보건환경연구원",
    "충청남도 보건환경연구원 물환경연구부": "충청남도 보건환경연구원",
}


def cn_group_of_unit(unit_id: str) -> str:
    parent = unit_id.split("|")[0] if "|" in unit_id else unit_id
    return CN_MERGE_PARENT.get(parent, parent)


def cn_group_of_label(raw: str) -> tuple:
    s = re.sub(r"^충청남도\s*", "", str(raw).strip())
    if any(a in s for a in CN_AMBIGUOUS):
        return "", "ambiguous_successor"
    if DISASTER.search(s):
        return ("기후환경국" if "하천" in s else "자치안전실"), "crosswalk_split_by_unit"
    m = FARM_SEA.search(s)
    if m:
        return ("해양수산국" if SEA_UNIT.search(s) else "농림축산국"), "crosswalk_split_by_unit"
    for hist, new in CN_CROSSWALK:
        if hist in s:
            return new, "crosswalk"
    # label without a bureau: use it only if the name is a unique 2023 unit name
    hits = [u for u in CN_UNITS if u["name"] == s]
    if len(hits) == 1:
        return cn_group_of_unit(hits[0]["id"]), "unique_2023_unit_name"
    return "", "no_bureau_in_label"


CN_UNITS = R.load_units("chungnam_base.json")


def main() -> None:
    idx = R.load_index()
    cache, rows = {}, []
    for corpus, (gov, _) in R.CORPORA.items():
        df = R.full_texts(corpus)
        lab = pd.read_csv(R.FINAL / corpus / "results_with_judge.csv", encoding="utf-8-sig",
                          usecols=["row_id", "ground_truth"])
        df = df.merge(lab, on="row_id")
        for r in df.to_dict("records"):
            ver = R.version_for(gov, R.ref_date(r), idx)
            if gov == "gwangmyeong":
                if ver not in cache:
                    cache[ver] = R.load_units(ver) if ver else []
                uid, why = B.map_label(r["ground_truth"], cache[ver]) if ver else ("", "no_version")
                rows.append((corpus, r["row_id"], ver, r["ground_truth"], uid, "unit", why))
            else:
                g, why = cn_group_of_label(r["ground_truth"])
                rows.append((corpus, r["row_id"], ver, r["ground_truth"], g, "bureau", why))
    m = pd.DataFrame(rows, columns=["corpus", "row_id", "ver", "raw", "eval_unit", "level", "reason"])
    m.to_csv(R.MR / "ontology" / "label_map.csv", index=False, encoding="utf-8-sig")
    print(m.groupby("corpus").apply(lambda x: f"{(x.eval_unit != '').mean():.3f} mapped of {len(x)}"))
    print(m.reason.value_counts().to_string())
    print(m[m.eval_unit == ""].groupby("raw").size().sort_values(ascending=False).head(25).to_string())
    print(m[(m.level == "bureau") & (m.eval_unit != "")].eval_unit.value_counts().to_string())


if __name__ == "__main__":
    main()
