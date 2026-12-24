# -*- coding: utf-8 -*-
"""前兆分析：雙方各自 obs 的真值遙測（KCAS、G=obs14、高度、TA/AA），
找出每段「有效幀」（TA<=2°、500~3000 ft）開始前 10 秒雙方在做什麼。
用法：telem.py <pilot> <off1,off2> <n> [opp]  → 印摘要，逐段資料存 logs\telem_<tag>.json"""
import evalx, ev2, sys, json, os
from collections import defaultdict, Counter
from ev2 import *

HZ = 60


def dg(a):
    path, sc, seat, oppn, sd, PR = a
    CP = load(path, "cur"); A = ev2.A
    class W:
        def __init__(s, p): s.p = p; s.o = None; s.a = [0, 0, 0, 1]
        def reset(s): s.p.reset()
        def get_action(s, ob):
            s.o = ob.copy(); s.a = s.p.get_action(ob); return s.a
    me = W(CP(**PR)); ot = W(ev2.opp(oppn)); p1, p2 = (me, ot) if seat == 1 else (ot, me)
    T = []
    class X(W):
        def get_action(s, ob):
            a = W.get_action(s, ob)
            m, o = me.o, ot.o
            dm, t1, a1, t2, a2 = A.compute_geometry(p1.o, p2.o)
            mt, ma, et, ea = (t1, a1, t2, a2) if seat == 1 else (t2, a2, t1, a1)
            T.append((dm / .3048, mt, ma, et, ea, m[12] * .5925, o[12] * .5925, -m[14], -o[14], m[2], o[2], m[3], o[3], me.p.mode, float(me.a[3]), float(ot.a[3])))
            return a
    p2.__class__ = X
    r = None; orig = A.run_match
    def rm(*x, **k):
        nonlocal r
        r = orig(p1, p2, **k); return r
    A.run_match = rm
    try:
        evalx.jobx(("k", (path, PR, oppn, sc, seat, sd)))
    finally:
        A.run_match = orig
    # 有效幀段
    def eps(ti):
        out, st = [], None
        for k, f in enumerate(T):
            on = f[ti] <= 2.0 and 500 <= f[0] <= 3000
            if on and st is None: st = k
            if not on and st is not None: out.append((st, k - st)); st = None
        if st is not None: out.append((st, len(T) - st))
        return out
    def pre(k):
        g = lambda j: T[max(k - j * HZ, 0)]
        w = T[max(k - 10 * HZ, 0):k + 1]
        modes = Counter(f[13] for f in w).most_common(2)
        early = Counter(f[13] for f in T[max(k - 30 * HZ, 0):max(k - 10 * HZ, 0)])
        J = (30, 20, 10, 5, 0)
        return dict(t=k / HZ, rng=[g(j)[0] for j in J], my_ta=[g(j)[1] for j in J], en_ta=[g(j)[3] for j in J],
                    kcas=[(g(j)[5], g(j)[6]) for j in J], G=[(g(j)[7], g(j)[8]) for j in J],
                    dalt=[g(j)[9] - g(j)[10] for j in J], alt=[(g(j)[9], g(j)[10]) for j in J], thr=[(g(j)[14], g(j)[15]) for j in J], modes=modes, mode0=T[k][13], early=dict(early))
    mine = [dict(pre(k), n=n) for k, n in eps(1)]
    his = [dict(pre(k), n=n) for k, n in eps(3)]
    # 全局：雙方 G、速度均值（距離 1640~9843 ft 繞圈段）
    circ = [f for f in T if 1640 <= f[0] <= 9843]
    avg = lambda i: sum(f[i] for f in circ) / max(len(circ), 1)
    return dict(sd=sd, seat=seat, win=r["winner"] == seat, reason=r["reason"], mine=mine, his=his,
                circ=dict(s=len(circ) / HZ, kcas=(avg(5), avg(6)), G=(avg(7), avg(8)), dalt=avg(9) - avg(10)))


if __name__ == "__main__":
    path = sys.argv[1]; offs = [int(x) for x in sys.argv[2].split(",")]; n = int(sys.argv[3])
    oppn = sys.argv[4] if len(sys.argv) > 4 else "apex"
    PR = json.loads(os.environ.get("PARAMS", "{}"))
    ids = [offs[j % len(offs)] + j // len(offs) for j in range(n)]
    with mp.Pool(POOL, init) as P:
        R = P.map(dg, [(path, evalx.official(i, "D"), seat, oppn, i, PR) for i in ids for seat in (1, 2)], chunksize=1)
    sys.stdout = sys.__stdout__
    tag = os.environ.get("TAG", "x")
    json.dump(R, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", f"telem_{tag}.json"), "w"), default=str)
    print("勝", sum(r["win"] for r in R), "/", len(R), Counter(r["reason"] for r in R).most_common())
    c = [r["circ"] for r in R if r["circ"]["s"] > 0]
    f = lambda k, i: sum(x[k][i] for x in c) / len(c)
    print(f"繞圈段(1640~9843ft) 平均 {sum(x['s'] for x in c)/len(c):.0f}s | KCAS 我 {f('kcas',0):.0f} 敵 {f('kcas',1):.0f} | G(obs14) 我 {f('G',0):.2f} 敵 {f('G',1):.2f} | 高度差 {sum(x['dalt'] for x in c)/len(c):+.0f} ft")
    for nm, key in (("我方有效幀段", "mine"), ("敵方有效幀段", "his")):
        E = [e for r in R for e in r[key]]
        print(f"\n[{nm}] {len(E)} 段，總幀 {sum(e['n'] for e in E)}，每段中位 {sorted(e['n'] for e in E)[len(E)//2] if E else 0} 幀")
        if not E: continue
        for lab, j in (("T-30s", 0), ("T-20s", 1), ("T-10s", 2), ("T-5s", 3), ("T0", 4)):
            m = lambda fn: sorted(fn(e) for e in E)[len(E) // 2]
            print(f"  {lab}: 距離 {m(lambda e:e['rng'][j]):6.0f} | 我TA {m(lambda e:e['my_ta'][j]):5.1f} 敵TA {m(lambda e:e['en_ta'][j]):5.1f} | KCAS 我 {m(lambda e:e['kcas'][j][0]):.0f} 敵 {m(lambda e:e['kcas'][j][1]):.0f} | G 我 {m(lambda e:e['G'][j][0]):.1f} 敵 {m(lambda e:e['G'][j][1]):.1f} | 高差 {m(lambda e:e['dalt'][j]):+.0f} | 高度 我 {m(lambda e:e['alt'][j][0]):.0f} 敵 {m(lambda e:e['alt'][j][1]):.0f} | 油門均 我 {sum(e['thr'][j][0] for e in E)/len(E):.2f} 敵 {sum(e['thr'][j][1] for e in E)/len(E):.2f}")
        print("  T0 我方模式:", Counter(e["mode0"] for e in E).most_common(6))
        tot = Counter()
        for e in E: tot.update(e["early"])
        S = sum(tot.values()) or 1
        print("  T-30~T-10 模式占比:", [(k, round(v / S, 2)) for k, v in tot.most_common(8)])
        print("  前10s 主模式:", Counter(e["modes"][0][0] for e in E).most_common(6))
        print("  開始時間分布(s):", Counter(int(e["t"] // 30) * 30 for e in E).most_common(10))
