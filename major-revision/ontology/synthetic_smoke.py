"""Smoke test on hand-written complaints only (no evaluation data). Expected units are the authors' a-priori reading of the 분장사무."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.argv = ["x"]
import route_v2 as R
CASES = {
 "gwangmyeong_base.json": [
  ("아파트 앞 도로에 포트홀이 생겨서 차량 파손 위험이 있습니다. 보수 부탁드립니다.", "도로과"),
  ("밤마다 공사장 소음이 너무 심해서 잠을 못 잡니다.", "환경관리과"),
  ("불법 현수막이 사거리에 잔뜩 걸려 있어요. 철거해 주세요.", "가로정비과"),
  ("공무원이 민원 처리 중 금품을 요구했습니다. 조사해 주세요.", "감사담당관"),
  ("맨홀에서 하수가 역류해서 악취가 납니다.", "하수과"),
  ("버스 배차 간격이 너무 깁니다. 노선 증편 바랍니다.", "도시교통과"),
  ("음식물 쓰레기 수거가 일주일째 안 되고 있습니다.", "자원순환과"),
  ("수돗물에서 녹물이 나옵니다.", "수도과"),
 ],
 "chungnam_base.json": [
  ("국도 옆 지방도에 포트홀이 커서 사고 위험이 큽니다.", "도로"),
  ("도청 공무원의 부당한 업무처리를 신고합니다.", "감사위원회"),
  ("하천 제방이 무너질 것 같습니다. 정비해 주세요.", "하천"),
  ("공장 굴뚝에서 매연이 나와 대기오염이 심각합니다.", "대기환경과"),
 ]}
print("THINKING", R.THINKING, flush=True)
for ver, cases in CASES.items():
    units = R.load_units(ver); ret = R.OntologyRetriever(units); by = {u["id"]: u for u in units}
    for text, exp in cases:
        sc = ret.scores(text); top = [units[i]["id"] for i in np.argsort(-sc)[:R.TOP_K]]
        s3 = R.pick(R.ask(R.prompt_s3(text, units)).get("unit"), units)
        ids = ([s3] if s3 in by else []) + [i for i in top if i != s3]
        o4 = R.ask(R.prompt_s4(text, [by[i] for i in ids]))
        s4 = R.pick(o4.get("unit"), [by[i] for i in ids])
        hit = lambda x: exp in x
        print(f"{text[:22]:24s} exp={exp:8s} S2={top[0].split('|')[-1]:12s}{'O' if hit(top[0]) else 'x'} "
              f"top5={'O' if any(hit(t) for t in top) else 'x'} S3={s3.split('|')[-1]:12s}{'O' if hit(s3) else 'x'} "
              f"S4={s4.split('|')[-1]:12s}{'O' if hit(s4) else 'x'} clause={o4.get("clause")} err={o4.get("_error","")[:60]}", flush=True)
