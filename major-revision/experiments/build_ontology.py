"""
Plan B: parse the verbatim 분장사무 sources into versioned ontology JSON and
map each raw operational label to an official unit by NAME ONLY.

Sources : major-revision/ontology/sources/<gov>_saumubunjang[_<ruleNo>].md
Outputs : major-revision/ontology/versions/<gov>_<ruleNo>.json
            {"gov","rule_no","effective_from","effective_to","units":[{"id","name","parent","clauses"}]}
          major-revision/ontology/label_map.csv   raw label (+ version) -> unit id / unmapped reason

No complaint text is read here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ONT = ROOT / "major-revision" / "ontology"
SRC = ONT / "sources"
VER = ONT / "versions"

ITEM = re.compile(r"^\s+- (\d+)\.?\s*(.+)$")
PARENT = re.compile(r"^- 상위 (?:국소|기관)[^:]*:\s*(.+?)(?:\s{2,}\(원문.*)?$")


def parse_md(path: Path) -> list:
    units, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            cur = {"name": re.sub(r"\s+", " ", line[4:].strip()), "parent": "", "clauses": []}
            units.append(cur)
        elif cur is not None:
            m = PARENT.match(line)
            if m and not cur["parent"]:
                cur["parent"] = m.group(1).strip()
                continue
            m = ITEM.match(line)
            if m:
                cur["clauses"].append(m.group(2).strip())
    units = [u for u in units if u["clauses"]]
    for u in units:
        u["id"] = f"{u['parent']}|{u['name']}" if u["parent"] else u["name"]
    return units


def core(name: str) -> str:
    """Last token of a unit or label name, e.g. '천안서북소방서 재난대응과' -> '재난대응과'."""
    name = re.sub(r"\(.*?\)", "", name).strip()
    return name.split()[-1] if name.split() else name


def map_label(raw: str, units: list) -> tuple:
    """Match a raw label to a unit by name only. Returns (unit_id or '', reason)."""
    s = re.sub(r"^(충청남도|경기도\s*광명시|광명시|경기도)\s*", "", str(raw).strip())
    toks = s.split()
    if not toks:
        return "", "empty"
    last = toks[-1]
    cands = [u for u in units if core(u["name"]) == last or u["name"] == s]
    if not cands:
        return "", "no_unit_with_this_name"
    if len(cands) == 1:
        return cands[0]["id"], "exact_name"
    # disambiguate by any other label token appearing in the unit name or parent
    ctx = [t for t in toks[:-1]]
    scored = []
    for u in cands:
        hay = u["name"] + " " + u["parent"]
        hit = sum(1 for t in ctx if t and (t in hay or t.replace("소방서", "") in hay))
        scored.append((hit, u))
    scored.sort(key=lambda x: -x[0])
    if scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]["id"], "name+parent"
    return "", "ambiguous_name"


def main() -> None:
    VER.mkdir(parents=True, exist_ok=True)
    meta = json.loads((SRC / "sources.json").read_text(encoding="utf-8"))
    for p in sorted(SRC.glob("*_saumubunjang*.md")):
        gov = p.stem.split("_")[0]
        units = parse_md(p)
        rule_no = (re.findall(r"_(\d+)$", p.stem) or [""])[0]
        out = {"gov": gov, "source_file": p.name, "rule_no": rule_no, "units": units}
        name = f"{gov}_{rule_no or 'base'}.json"
        (VER / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, "units", len(units), "clauses", sum(len(u["clauses"]) for u in units))


if __name__ == "__main__":
    main()
