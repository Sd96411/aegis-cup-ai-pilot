import os, time, sys, numpy as np
sys.path.insert(0, os.environ["AIRCOMBAT_ROOT"])  # 主辦方套件目錄（未隨附）
import arena
from challenger_v22 import ChallengerPilotV22
from hybrid_apex_pilot import HybridApexPilot
T = []
class W:
    def __init__(s): s.p = ChallengerPilotV22()
    def reset(s): s.p.reset()
    def get_action(s, o):
        t = time.perf_counter(); a = s.p.get_action(o); T.append(time.perf_counter() - t); return a
r = arena.run_match(W(), HybridApexPilot(), scenario="head_on", max_steps=18000)
T = np.array(T) * 1000
print(r["winner"], r["reason"], len(T), "frames  mean %.3f ms  p99 %.3f ms  max %.3f ms" % (T.mean(), np.percentile(T, 99), T.max()))
