# -*- coding: utf-8 -*-
"""
ChallengerPilot 驗收腳本。

用法（在本目錄執行）：
    python test_challenger.py
    python test_challenger.py --full   # 加跑對 SAC / AcePilot 全場景

檢查項目全過 exit 0，否則 exit 1。
"""

import argparse
import sys
import time

import numpy as np

from arena import OfficialSACAgent, run_match
from challenger_pilot import ChallengerPilot
from hybrid_apex_pilot import HybridApexPilot


class StraightTarget:
    """近似定速平飛靶機：保持高度與航向，低油門巡航。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ref_alt = None

    def get_action(self, obs):
        if self.ref_alt is None:
            self.ref_alt = obs[2]
        pitch_cmd = np.clip((self.ref_alt - obs[2]) * 0.01, -3.0, 3.0) + 2.0
        elevator = np.clip((obs[4] - pitch_cmd) * 0.05 + obs[10] * 0.3, -1, 1)
        return np.array([-obs[3] * 0.02, elevator, 0.0, 0.35], dtype=np.float32)


class Recorder:
    """錄下真實對戰的 obs 與飛行員模式，給重現性與模式覆蓋檢查用。"""

    def __init__(self, pilot):
        self.pilot = pilot
        self.obs = []
        self.modes = set()

    def reset(self):
        self.pilot.reset()

    def get_action(self, obs):
        self.obs.append(np.array(obs, dtype=np.float64))
        action = self.pilot.get_action(obs)
        self.modes.add(self.pilot.mode)
        return action


results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def synthetic_obs(rng):
    obs = np.zeros(26, dtype=np.float64)
    obs[0], obs[1] = 23.06 + rng.uniform(-0.1, 0.1), 121.95 + rng.uniform(-0.1, 0.1)
    obs[2] = rng.uniform(1000, 20000)
    obs[3:6] = rng.uniform(-180, 180), rng.uniform(-80, 80), rng.uniform(0, 360)
    obs[6:9] = rng.uniform(-900, 900, 3)
    obs[9:12] = rng.uniform(-1, 1, 3)
    obs[12], obs[13] = rng.uniform(250, 1000), rng.uniform(400, 1200)
    obs[14] = rng.uniform(-9, 2)
    obs[15:18] = rng.uniform(-900, 900, 3)
    obs[18:20] = rng.uniform(-20, 20, 2)
    obs[20], obs[21] = obs[0] + rng.uniform(-0.05, 0.05), obs[1] + rng.uniform(-0.05, 0.05)
    obs[22] = rng.uniform(1000, 20000)
    obs[23:26] = rng.uniform(-900, 900, 3)
    return obs


def test_interface():
    pilot = ChallengerPilot()
    pilot.reset()
    rng = np.random.default_rng(0)
    actions = np.array([pilot.get_action(synthetic_obs(rng)) for _ in range(5000)])

    sample = pilot.get_action(synthetic_obs(rng))
    check("輸出為 4 維 float32", sample.shape == (4,) and sample.dtype == np.float32)
    check("舵面在 [-1, 1]", np.abs(actions[:, :3]).max() <= 1.0)
    check("油門在 [0, 1]", actions[:, 3].min() >= 0.0 and actions[:, 3].max() <= 1.0)
    check("無 NaN/Inf", np.isfinite(actions).all())

    # 兩機重合、速度為零等退化輸入不能炸
    degenerate = np.zeros(26)
    degenerate[2] = degenerate[22] = 10000.0
    check("退化輸入仍輸出有限值", np.isfinite(pilot.get_action(degenerate)).all())

    # 非有限輸入不能污染內部狀態
    pilot.reset()
    clean = synthetic_obs(rng)
    expected = pilot.get_action(clean).copy()
    pilot.reset()
    bad = clean.copy()
    bad[23] = float("nan")
    guarded = pilot.get_action(bad)
    check("NaN 輸入輸出有限值", np.isfinite(guarded).all())
    check("NaN 輸入後狀態未被污染", np.array_equal(pilot.get_action(clean), expected))

    observations = [synthetic_obs(rng) for _ in range(300)]
    t0 = time.perf_counter()
    for o in observations * 10:
        pilot.get_action(o)
    latency_ms = (time.perf_counter() - t0) / (len(observations) * 10) * 1000.0
    check("單步延遲 < 1 ms", latency_ms < 1.0, f"{latency_ms:.3f} ms")


def test_break_direction():
    # 低空、Mach 已到破轉門檻，追兵在正後方略偏一側：要朝追兵那側破轉
    for side, name in ((1.0, "右"), (-1.0, "左")):
        obs = np.zeros(26, dtype=np.float64)
        obs[0], obs[1], obs[2] = 23.0, 121.0, 3000.0
        obs[6], obs[12], obs[13] = 1100.0, 1100.0, 1100.0
        ft_per_deg = 6378137.0 / 0.3048 * np.pi / 180.0
        obs[20] = 23.0 - 4000.0 / ft_per_deg
        obs[21] = 121.0 + side * 500.0 / (ft_per_deg * np.cos(np.radians(23.0)))
        obs[22], obs[23] = 3000.0, 1100.0
        pilot = ChallengerPilot()
        state = pilot._perceive(obs)
        plan = pilot._defend(state)
        check(f"追兵偏{name}時朝{name}破轉", pilot.mode == "defend" and plan["aim"][1] * side > 0.1, f"east={plan['aim'][1]:+.2f}")


def test_run_match():
    # 對頭不閃的靶機：雙座位都要機砲擊落，撞機或靠座位平手都算失敗
    for dist in (6000.0, 9000.0):
        for seat in (1, 2):
            pair = (ChallengerPilot(), StraightTarget()) if seat == 1 else (StraightTarget(), ChallengerPilot())
            res = run_match(*pair, init_dist_ft=dist, scenario="head_on")
            check(
                f"對頭 {dist:.0f} ft 座位 {seat} 機砲擊落靶機",
                res["reason"] == f"p{seat}_gun_kill" and res["sim_time_s"] <= 120.0,
                f"{res['reason']} @ {res['sim_time_s']:.1f}s, gun {res[f'p{seat}_att_s']:.2f}s",
            )

    res = run_match(ChallengerPilot(), StraightTarget(), init_dist_ft=6000.0, scenario="beam")
    check(
        "120 秒內機砲擊落橫切靶機",
        res["reason"] == "p1_gun_kill" and res["sim_time_s"] <= 120.0,
        f"{res['reason']} @ {res['sim_time_s']:.1f}s, gun {res['p1_att_s']:.2f}s",
    )

    # 這條只驗 run 階段：3000 ft 被 Apex 咬，留在射程外至少撐 20 秒（收油或轉向的版本約 5 秒被打完）。
    # 開局距離只比射程多約 15 ft，2900 ft 開局就撐不住；破轉方向另由 test_break_direction 驗
    res = run_match(ChallengerPilot(), HybridApexPilot(), init_dist_ft=3000.0, init_alt1_ft=14000.0, init_alt2_ft=14000.0, scenario="perch_defensive")
    check("被 Apex 咬 3000 ft 撐過 20 秒", res["sim_time_s"] >= 20.0, f"{res['reason']} @ {res['sim_time_s']:.1f}s")
    check("被 Apex 咬未墜毀且 G 超限 0 秒", res["reason"] != "p1_crash" and res["p1_g_s"] == 0.0, f"{res['reason']}")

    # 真實對戰：reset 重現性必須走過實戰模式，隨機 obs 碰不到 defend/merge/run
    recorders = []
    for scenario, dist in (("head_on", 6000.0), ("perch_defensive", 3000.0), ("beam", 6000.0)):
        rec = Recorder(ChallengerPilot())
        opponent = OfficialSACAgent("model/jsbsim_sac_140800000_steps.zip")
        res = run_match(rec, opponent, init_dist_ft=dist, scenario=scenario)
        recorders.append(rec)
        check(f"對 SAC {scenario} 無墜毀", res["reason"] != "p1_crash", f"{res['reason']} @ {res['sim_time_s']:.1f}s")
        check(f"對 SAC {scenario} G 超限 0 秒", res["p1_g_s"] == 0.0, f"{res['p1_g_s']:.2f}s")

    # SAC 咬不住人；2000 ft 被咬開局距離小於 run_range，跑不掉才會進 defend
    rec = Recorder(ChallengerPilot())
    res = run_match(rec, ChallengerPilot(), init_dist_ft=2000.0, scenario="perch_defensive")
    recorders.append(rec)
    check("自我對戰無墜毀", "crash" not in res["reason"], f"{res['reason']} @ {res['sim_time_s']:.1f}s")
    check("自我對戰 G 超限 0 秒", res["p1_g_s"] == 0.0 and res["p2_g_s"] == 0.0, f"{res['p1_g_s']:.2f}/{res['p2_g_s']:.2f}s")

    modes = set().union(*(r.modes for r in recorders))
    required = {"lead", "gun", "merge", "defend", "run"}
    check("實戰覆蓋主要模式", required <= modes, f"走過 {sorted(modes)}")

    pilot = ChallengerPilot()
    replay = [o for r in recorders for o in r.obs[:3000]]
    pilot.reset()
    first = np.array([pilot.get_action(o).copy() for o in replay])
    pilot.reset()
    second = np.array([pilot.get_action(o).copy() for o in replay])
    check("reset 後實戰序列完全重現", np.array_equal(first, second), f"{len(replay)} frames")


def test_full():
    from ace_pilot import AcePilot

    scenarios = [
        ("Head-On 3000", 3000.0, 15000.0, 15000.0, "head_on"),
        ("Head-On 6000", 6000.0, 15000.0, 15000.0, "head_on"),
        ("Head-On 9000", 9000.0, 15000.0, 15000.0, "head_on"),
        ("Offset 6000", 6000.0, 12000.0, 16000.0, "offset_merge"),
        ("Beam 6000", 6000.0, 15000.0, 15000.0, "beam"),
        ("Perch Off 3000", 3000.0, 14000.0, 14000.0, "perch_offensive"),
        ("Perch Def 3000", 3000.0, 14000.0, 14000.0, "perch_defensive"),
    ]
    opponents = [
        ("Official SAC", OfficialSACAgent("model/jsbsim_sac_140800000_steps.zip", fix_elevator_bug=False)),
        ("AcePilot", AcePilot()),
    ]
    for opp_name, opp in opponents:
        wins = 0
        for name, dist, alt1, alt2, scenario in scenarios:
            res = run_match(ChallengerPilot(), opp, init_dist_ft=dist, init_alt1_ft=alt1, init_alt2_ft=alt2, scenario=scenario)
            wins += res["winner"] == 1
            check(f"{opp_name} {name} 無墜毀", res["reason"] != "p1_crash", res["reason"])
            check(f"{opp_name} {name} G 超限 0 秒", res["p1_g_s"] == 0.0, f"{res['p1_g_s']:.2f}s")
            print(
                f"  {opp_name:12s} {name:15s} winner=P{res['winner']} {res['reason']:17s} "
                f"{res['sim_time_s']:5.1f}s gun {res['p1_att_s']:.2f}/{res['p2_att_s']:.2f} "
                f"score {res['p1_total_score']:.0f}/{res['p2_total_score']:.0f}"
            )
        print(f"  --> {opp_name}: {wins}/{len(scenarios)} wins")
        if opp_name == "Official SAC":
            check("固定場景全勝 Official SAC", wins == len(scenarios), f"{wins}/{len(scenarios)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="加跑對 SAC / AcePilot 全場景")
    args = parser.parse_args()

    test_interface()
    test_break_direction()
    test_run_match()
    if args.full:
        test_full()

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)
