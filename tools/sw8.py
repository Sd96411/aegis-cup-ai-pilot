# -*- coding: utf-8 -*-
"""三級漏斗參數掃描（官方開局，同種子配對）：S1 10 場 → S2 40 場 → S3 80 場，逐級剪枝，結果落快取。
用法：sw8.py <變體 json 絕對路徑> [off=350000] [pool]；{} 為基準，只跑到 S2。
環境：PILOT 檔名、MAX_STEPS 截斷步數、S1=.3 S2=.6 門檻。"""
import hashlib, json, sys
import ev2, evalx
from ev2 import *
PILOT = R + "/" + os.environ.get("PILOT", "challenger_v8.py")
S1, S2 = float(os.environ.get("S1", .3)), float(os.environ.get("S2", .6))
STAGES = [5, 20, 40]  # 種子數（雙座位 ×2）
OPP = os.environ.get("OPP", "apex")  # apex/ace/sac（sac 用 pool 3）
if __name__ == "__main__":
    V = json.load(open(sys.argv[1], encoding="utf8"))
    offs = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [350000]  # 多種子區交錯，降低對單一區過擬合
    ids = lambda n: [offs[j % len(offs)] + j // len(offs) for j in range(n)]
    pool = int(sys.argv[3]) if len(sys.argv) > 3 else POOL
    opk = evalx.oppkey() if OPP == "apex" else OPP; m = evalx.fmd5(PILOT); ms = evalx.MAX_STEPS
    done = {}
    if os.path.exists(evalx.CACHE):
        for l in open(evalx.CACHE, encoding="utf8"):
            k, v = json.loads(l); done[k] = v
    t0 = time.time(); games = 0; tally = Counter()
    with mp.Pool(pool, init) as P:
        for name, pr in V.items():
            tag = hashlib.md5(json.dumps(pr, sort_keys=True).encode()).hexdigest()[:6]
            suf = "" if ms == 18000 else f"@{ms}"
            isbase = not pr or name == os.environ.get("REF"); stage = 0  # 參考組不剪枝、只跑到 S2
            for st, n in enumerate(STAGES, 1):
                S = [(evalx.official(i, "D"), i) for i in ids(n)]
                keys = [(f"{m}/{tag}{suf}|{opk}|{s[0]}|{seat}|{i}", s, seat, i) for s, i in S for seat in (1, 2)]
                todo = [(k, (PILOT, pr, OPP, s, seat, sd)) for k, s, seat, sd in keys if k not in done]
                t = time.time()
                for k, r in P.imap_unordered(evalx.jobx, todo, chunksize=1):
                    done[k] = r
                    with open(evalx.CACHE, "a", encoding="utf8") as f:
                        f.write(json.dumps([k, r], ensure_ascii=False) + "\n")
                games += len(todo)
                RR = [done[k[0]] for k in keys]; w = sum(r["res"] == 1 for r in RR); rate = w / len(RR); stage = st
                L = Counter(r["reason"] for r in RR if r["res"] == -1)
                print(f"{name:22} S{st} {w:3}/{len(RR)} crash {sum(r['reason']=='me_crash' for r in RR)} 擊落 {sum(r['reason']=='me_gun_kill' for r in RR)} 被殺 {L['op_gun_kill']} 撞 {L['collision']} 分 {L['advantage_points']} 幀 {sum(r['gun'] for r in RR)*60:.0f}/{sum(r['egun'] for r in RR)*60:.0f} ({time.time()-t:.0f}s)", flush=True)
                if isbase and st == 2: break
                if not isbase and ((st == 1 and rate < S1) or (st == 2 and rate < S2)):
                    print(f"{'':22} 剪枝於 S{st}", flush=True); break
            tally[stage] += 1
    print(f"總 {games} 場 {time.time()-t0:.0f}s，{games/max(time.time()-t0,1):.2f} 場/秒，停在各級 {dict(tally)}", flush=True)
