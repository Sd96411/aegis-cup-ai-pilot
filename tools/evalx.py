# -*- coding: utf-8 -*-
"""快評估：逐場落地快取（同版本同對手同種子不重打）、邊跑邊回報、可與基準同種子配對。
鍵 = 飛行員md5|對手md5|場景|座位|隨機種子。對手一更新，鍵自動失效。
用法：
  evalx.py <pilot.py> --fixed                       固定 14 場（約 1~2 分鐘）
  evalx.py <pilot.py> --off 300000 --n 20 --seed0 301000 [--base <base.py>]   新種子，配對基準
"""
import argparse, hashlib, json, sys
import ev2
from ev2 import *

CACHE = os.path.join(os.path.dirname(HERE), "logs", "cache.jsonl")
os.makedirs(os.path.dirname(CACHE), exist_ok=True)
fmd5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]


def oppkey():
    import inspect, hybrid_apex_pilot as h
    base = next(c for c in h.HybridApexPilot.__mro__[1:] if c is not object)
    return fmd5(inspect.getsourcefile(base)) + "+" + fmd5("hybrid_apex_pilot.py")


class Fake:
    """arena 隨機開局固定成指定 bearing/航向；不動 arena.py。"""
    def __init__(self, v): self.v = list(v)
    def uniform(self, a, b): return self.v.pop(0)
    def __getattr__(self, k): return getattr(random, k)


ALT_T, V_T = (10000, 12500, 15000, 17500, 20000), (451.72, 467.38, 483.72, 500.68, 518.37)


def official(i, tag="O"):
    """主辦方實測開局：同高度、340 KCAS、航向差 180、敵在雙方正左 90 度，距離 3k/6k/9k。"""
    r = random.Random(i * 13 + 7)
    return (f"{tag}{i}", r.choice([3000, 6000, 9000]), (a := r.uniform(10000, 20000)), a, "off:%.1f" % r.uniform(0, 360))


MAX_STEPS = int(os.environ.get("MAX_STEPS", 18000))  # 探索期可截斷；鍵帶步數，不混快取


def jobx(a):
    key, j = a
    sc = j[3]
    if MAX_STEPS != 18000:
        rm0 = ev2.A.run_match
        ev2.A.run_match = lambda *x, **k: rm0(*x, **{"max_steps": MAX_STEPS, **k})
        try:
            return _jobx(a)
        finally:
            ev2.A.run_match = rm0
    return _jobx(a)


def _jobx(a):
    key, j = a
    sc = j[3]
    if sc[4].startswith("off:"):
        psi = float(sc[4][4:])
        ev2.A.random = Fake([(psi + 90) % 360, psi, (psi + 180) % 360])
        rm = ev2.A.run_match
        v = float(np.interp(sc[2], ALT_T, V_T))
        ev2.A.run_match = lambda *x, **k: rm(*x, init_speed_kts=v, **k)
        j = (*j[:3], (*sc[:4], "random"), *j[4:])
        try:
            return key, ev2.job(j)
        finally:
            ev2.A.random = random
            ev2.A.run_match = rm
    if sc[4].startswith("sep:"):
        th = float(sc[4][4:])
        ev2.A.random = Fake([th, (th + 45) % 360, (th + 225) % 360])
        j = (*j[:3], (*sc[:4], "random"), *j[4:])
    try:
        return key, ev2.job(j)
    finally:
        ev2.A.random = random


OPP = "apex"


def evaluate(P, path, scs, seed0, opk, label):
    """回傳 {(場景,座位): 結果}；已快取的不重打。"""
    m = fmd5(path)
    done = {}
    if os.path.exists(CACHE):
        for line in open(CACHE, encoding="utf8"):
            k, v = json.loads(line)
            done[k] = v
    todo, out = [], {}
    for i, sc in enumerate(scs):
        for seat in (1, 2):
            k = f"{m}|{opk}|{sc[0]}|{seat}|{seed0 + i}"
            if k in done:
                out[(sc[0], seat)] = done[k]
            else:
                todo.append((k, (path, {}, OPP, sc, seat, seed0 + i)))
    t0 = time.time()
    print(f"[{label}] 快取 {len(out)} 場，要打 {len(todo)} 場", flush=True)
    w = sum(v["res"] == 1 for v in out.values())
    for n, (k, r) in enumerate(P.imap_unordered(jobx, todo, chunksize=1), 1):
        with open(CACHE, "a", encoding="utf8") as f:
            f.write(json.dumps([k, r], ensure_ascii=False) + "\n")
        out[(r["n"], r["seat"])] = r
        w += r["res"] == 1
        if n % 20 == 0 or n == len(todo):
            print(f"[{label}] {len(out)}/{len(scs) * 2} 勝 {w}（{time.time() - t0:.0f}s）", flush=True)
    return out


def summary(label, R):
    w = sum(r["res"] == 1 for r in R.values())
    cr = sum(r["reason"] == "me_crash" for r in R.values())
    L = Counter(r["reason"] for r in R.values() if r["res"] == -1)
    W = Counter(r["reason"] for r in R.values() if r["res"] == 1)
    print(f"== {label}: {w}/{len(R)} crash {cr} G {max(r['g'] for r in R.values()):.2f} W:{dict(W)} L:{dict(L)}", flush=True)
    return w, cr


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("pilot")
    a.add_argument("--base")
    a.add_argument("--fixed", action="store_true")
    a.add_argument("--off", type=int, default=0)
    a.add_argument("--n", type=int, default=0)
    a.add_argument("--seed0", type=int, default=0)
    a.add_argument("--tag", default="N")
    a.add_argument("--pool", type=int, default=POOL)
    a.add_argument("--samealt", action="store_true", help="官方 10/08 公告：兩機同高度開局")
    a.add_argument("--official", action="store_true", help="主辦方實測開局")
    a.add_argument("--sep", action="store_true", help="公告圖 3：同高度、反向背對開局（各偏離視線 135 度）")
    a.add_argument("--opp", default="apex", help="apex/ace/sac")
    x = a.parse_args()
    OPP = x.opp
    opk = oppkey() if x.opp == "apex" else x.opp
    so = sys.stdout
    with mp.Pool(x.pool, init) as P:
        if x.fixed:
            for tag, path in [("cand", x.pilot)] + ([("base", x.base)] if x.base else []):
                R = evaluate(P, path, SC, 0, opk, tag + " fixed")
                print(tag, "fixed", sum(r["res"] == 1 for r in R.values()), "/14 輸:", sorted(f"{k[0]}s{k[1]}" for k, v in R.items() if v["res"] != 1), flush=True)
        if x.n:
            S = [rnd(x.off + i, x.tag) for i in range(x.n)]
            if x.official:
                S = [official(x.off + i, x.tag) for i in range(x.n)]
            if x.samealt or x.sep:
                S = [(n, d, a1, a1, sc) for n, d, a1, a2, sc in S]
            if x.sep:
                S = [(n, d, a1, a2, "sep:%.1f" % random.Random(i + 77).uniform(0, 360)) for i, (n, d, a1, a2, _) in enumerate(S)]
            A = evaluate(P, x.pilot, S, x.seed0, opk, "cand")
            wa, _ = summary("cand", A)
            if x.base:
                B = evaluate(P, x.base, S, x.seed0, opk, "base")
                wb, _ = summary("base", B)
                d = [(A[k]["res"] == 1) - (B[k]["res"] == 1) for k in A]
                print(f"配對差 {wa - wb:+d}/{len(d)}（贏基準 {d.count(1)}、輸基準 {d.count(-1)}、同 {d.count(0)}；SE≈{(np.std(d) * len(d) ** .5):.1f} 場）", flush=True)
    print("wall done", flush=True)
