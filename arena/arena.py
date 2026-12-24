# -*- coding: utf-8 -*-
"""
Official 2026 AI Air Combat Competition 1v1 Arena & Scoring Simulator.
Implements the exact 60Hz JSBSim F-16 6-DOF simulation, 26-double UDP observation ICD,
and official competition rules from `AI空戰飛行競賽公告文件_1008.pdf`:
  - Match duration: 5 minutes (300s = 18,000 steps at 60Hz)
  - Initial distances: 3,000 / 6,000 / 9,000 ft (random altitude 10,000-20,000 ft, speed 340 kts)
  - Effective gun attack range: Nose 3D Track Angle (TA) <= 2.0 deg AND distance 500~3000 ft
  - Instant Kill: Accumulated attack time T_att >= 3.0s (180 frames)
  - Instant Crash: Altitude < 50m (164.04 ft)
  - Mid-Air Collision: Distance < 15m (winner decided by S_advantage)
  - Scoring formulas:
      S_kill = 30000 * (1 + (300 - T_kill) / 300)
      S_advantage = 10000 * T_att - 100 * T_G + 1 * sum(P_t)
      P_t = (TA_norm + AA_norm) * Distance_Factor
"""

import math
import random
import time
import numpy as np
try:
    from stable_baselines3 import SAC
except ImportError:
    SAC = None
from envs.jsbsimEnv.jsbsimFdm import JsbsimFdm as Fdm
from envs.jsbsimEnv.utils.utils import CalculateCoordinates
from ace_pilot import AcePilot


def extract_obs_26(own_fdm: Fdm, enm_fdm: Fdm) -> np.ndarray:
    """
    Build the exact 26-element double observation vector defined in Table 1 of the official ICD.
    """
    f1 = own_fdm.fdm
    f2 = enm_fdm.fdm
    return np.array(
        [
            f1["position/lat-gc-deg"],           # 0: own lat (deg)
            f1["position/long-gc-deg"],          # 1: own lon (deg)
            f1["position/h-sl-ft"],              # 2: own alt (ft)
            f1["attitude/phi-deg"],              # 3: own roll (deg)
            f1["attitude/theta-deg"],            # 4: own pitch (deg)
            f1["attitude/psi-deg"],              # 5: own yaw (deg)
            f1["velocities/v-north-fps"],        # 6: own vn (fps)
            f1["velocities/v-east-fps"],         # 7: own ve (fps)
            f1["velocities/v-down-fps"],         # 8: own vd (fps)
            f1["velocities/p-rad_sec"],          # 9: own p (rad/s)
            f1["velocities/q-rad_sec"],          # 10: own q (rad/s)
            f1["velocities/r-rad_sec"],          # 11: own r (rad/s)
            f1["velocities/vc-fps"],             # 12: own vc (fps)
            f1["velocities/vt-fps"],             # 13: own vt (fps)
            f1["accelerations/n-pilot-z-norm"],  # 14: own G-load (G)
            f1["velocities/u-fps"],              # 15: own u (fps)
            f1["velocities/v-fps"],              # 16: own v (fps)
            f1["velocities/w-fps"],              # 17: own w (fps)
            f1["aero/alpha-deg"],                # 18: own alpha (deg)
            f1["aero/beta-deg"],                 # 19: own beta (deg)
            f2["position/lat-gc-deg"],           # 20: enemy lat (deg)
            f2["position/long-gc-deg"],          # 21: enemy lon (deg)
            f2["position/h-sl-ft"],              # 22: enemy alt (ft)
            f2["velocities/v-north-fps"],        # 23: enemy vn (fps)
            f2["velocities/v-east-fps"],         # 24: enemy ve (fps)
            f2["velocities/v-down-fps"],         # 25: enemy vd (fps)
        ],
        dtype=np.float64,
    )


class OfficialSACAgent:
    """
    Wraps the official pre-trained SAC model (`player1_Loadmodel.py` logic).
    Can run either in exact official mode (`fix_elevator_bug=False`) or bug-fixed mode (`fix_elevator_bug=True`).
    """

    def __init__(self, model_path: str = "model/jsbsim_sac_140800000_steps.zip", fix_elevator_bug: bool = False):
        if SAC is None:
            raise ImportError("OfficialSACAgent 需要 stable_baselines3，請先 pip install stable_baselines3")
        self.model = SAC.load(model_path, device="cpu")
        self.fix_elevator_bug = fix_elevator_bug
        self.reset()

    def reset(self):
        self.prev_distance_m = None
        self.last_actual_action = np.array([0.0, 0.0, 0.0, 0.8], dtype=np.float64)

    def _get_state(self, obs: np.ndarray) -> np.ndarray:
        earth_radius_m = 6378137.0
        lat1_rad = math.radians(obs[0])
        lon1_rad = math.radians(obs[1])
        alt1_m = obs[2] * 0.3048

        lat2_rad = math.radians(obs[20])
        lon2_rad = math.radians(obs[21])
        alt2_m = obs[22] * 0.3048

        dn_m = (lat2_rad - lat1_rad) * earth_radius_m
        de_m = (lon2_rad - lon1_rad) * earth_radius_m * math.cos(lat1_rad)
        dd_m = -(alt2_m - alt1_m)
        pos_rel_ned_m = np.array([dn_m, de_m, dd_m], dtype=np.float64)

        enemy_vel_ned_mps = np.array([obs[23], obs[24], obs[25]], dtype=np.float64) * 0.3048
        distance_m = float(np.linalg.norm(pos_rel_ned_m))

        if self.prev_distance_m is None:
            self.prev_distance_m = distance_m
        vc_mps = (self.prev_distance_m - distance_m) * 60.0
        self.prev_distance_m = distance_m

        v_los_m = -pos_rel_ned_m
        norm_v2 = float(np.linalg.norm(enemy_vel_ned_mps))
        norm_los = float(np.linalg.norm(v_los_m))
        if norm_v2 < 1e-5 or norm_los < 1e-5:
            enemy_3d_angle_deg = 180.0
        else:
            cos_theta = np.clip(np.dot(enemy_vel_ned_mps, v_los_m) / (norm_v2 * norm_los), -1.0, 1.0)
            enemy_3d_angle_deg = float(np.degrees(np.arccos(cos_theta)))

        phi_rad = math.radians(obs[3])
        theta_rad = math.radians(obs[4])
        psi_rad = math.radians(obs[5])

        rx = np.array([[1, 0, 0], [0, np.cos(phi_rad), np.sin(phi_rad)], [0, -np.sin(phi_rad), np.cos(phi_rad)]])
        ry = np.array([[np.cos(theta_rad), 0, -np.sin(theta_rad)], [0, 1, 0], [np.sin(theta_rad), 0, np.cos(theta_rad)]])
        rz = np.array([[np.cos(psi_rad), np.sin(psi_rad), 0], [-np.sin(psi_rad), np.cos(psi_rad), 0], [0, 0, 1]])
        v_body_m = (rx @ ry @ rz) @ pos_rel_ned_m
        xb_m, yb_m, zb_m = v_body_m

        own_azimuth_deg = np.degrees(np.arctan2(yb_m, xb_m))
        own_elevation_deg = np.degrees(np.arctan2(-zb_m, np.sqrt(xb_m ** 2 + yb_m ** 2)))

        state = np.zeros(20, dtype=np.float32)
        state[0] = distance_m / 5000.0
        state[1] = (alt2_m - alt1_m) / 5000.0
        state[2] = own_elevation_deg / 90.0
        state[3] = own_azimuth_deg / 180.0
        state[4] = enemy_3d_angle_deg / 180.0
        state[5] = np.sin(phi_rad)
        state[6] = np.cos(phi_rad)
        state[7] = np.sin(theta_rad)
        state[8] = np.cos(theta_rad)
        state[9] = obs[18] / 30.0
        state[10] = obs[19] / 30.0
        state[11] = alt1_m / 5000.0
        state[12] = obs[13] * 0.3048 / 340.0
        state[13] = vc_mps / 340.0
        state[14] = obs[15] * 0.3048 / 340.0
        state[15] = obs[16] * 0.3048 / 340.0
        state[16] = obs[17] * 0.3048 / 340.0
        state[17] = obs[9]
        state[18] = obs[10]
        state[19] = obs[11]
        return state

    def _process_joystick_action(self, rl_action: np.ndarray, obs: np.ndarray) -> np.ndarray:
        processed_action = np.zeros(4, dtype=np.float64)
        deadbands = np.array([0.01, 0.03, 0.06])
        exponents = np.array([1.0, 3.0, 3.0])
        max_change_per_step = np.array([0.050, 0.026, 0.013])

        current_mach = obs[13] * 0.3048 / 340.0
        if self.fix_elevator_bug:
            elevator_limit = 1.0
        else:
            elevator_limit = 0.4 if current_mach > 0.8 else 1.0

        action_limits = np.array([1.0, elevator_limit, 0.2])

        for i in range(3):
            act = float(rl_action[i])
            if abs(act) < deadbands[i]:
                act = 0.0
            act = np.sign(act) * (abs(act) ** exponents[i])
            act = np.clip(act, -action_limits[i], action_limits[i])
            last_act = self.last_actual_action[i]
            change = np.clip(act - last_act, -max_change_per_step[i], max_change_per_step[i])
            processed_action[i] = last_act + change

        target_throttle = np.clip(float(rl_action[3]), 0.0, 1.0)
        throttle_rate_limit = 0.004
        last_throttle = self.last_actual_action[3]
        throttle_change = np.clip(target_throttle - last_throttle, -throttle_rate_limit, throttle_rate_limit)
        processed_action[3] = last_throttle + throttle_change
        self.last_actual_action = processed_action
        return processed_action.astype(np.float32)

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        state = self._get_state(obs)
        action, _ = self.model.predict(state, deterministic=True)
        return self._process_joystick_action(action, obs)


def distance_factor(dist_m: float) -> float:
    """Table 4 of official competition rules."""
    if dist_m < 150.0:
        return 0.1
    elif dist_m < 500.0:
        return 1.2
    elif dist_m < 1500.0:
        return 1.0
    elif dist_m <= 3000.0:
        return 0.5
    else:
        return 0.1


def compute_geometry(obs1: np.ndarray, obs2: np.ndarray):
    """
    Compute distance (m), Player1 TA/AA (deg), and Player2 TA/AA (deg).
    TA: Track Angle (angle between ownship nose vector and LOS vector to enemy).
    AA: Aspect Angle (angle between LOS vector from enemy to ownship and enemy tail vector).
    """
    earth_radius_m = 6378137.0
    ft_to_m = 0.3048

    lat1 = math.radians(obs1[0])
    lon1 = math.radians(obs1[1])
    alt1 = obs1[2] * ft_to_m

    lat2 = math.radians(obs2[0])
    lon2 = math.radians(obs2[1])
    alt2 = obs2[2] * ft_to_m

    # Relative vector from 1 to 2 in NED (m)
    dn = (lat2 - lat1) * earth_radius_m
    de = (lon2 - lon1) * earth_radius_m * math.cos(lat1)
    dd = -(alt2 - alt1)
    r_1to2_ned = np.array([dn, de, dd], dtype=np.float64)
    r_2to1_ned = -r_1to2_ned
    dist_m = float(np.linalg.norm(r_1to2_ned))

    def nose_vector_ned(obs):
        phi = math.radians(obs[3])
        theta = math.radians(obs[4])
        psi = math.radians(obs[5])
        # Nose vector in body frame is [1, 0, 0]. First column of R_body_to_ned = (R_ned_to_body)^T:
        return np.array(
            [
                math.cos(theta) * math.cos(psi),
                math.cos(theta) * math.sin(psi),
                -math.sin(theta),
            ],
            dtype=np.float64,
        )

    nose1_ned = nose_vector_ned(obs1)
    nose2_ned = nose_vector_ned(obs2)

    u_1to2 = r_1to2_ned / max(dist_m, 1e-5)
    u_2to1 = -u_1to2

    # TA1: angle between nose1 and u_1to2
    ta1_deg = math.degrees(math.acos(np.clip(np.dot(nose1_ned, u_1to2), -1.0, 1.0)))
    # TA2: angle between nose2 and u_2to1
    ta2_deg = math.degrees(math.acos(np.clip(np.dot(nose2_ned, u_2to1), -1.0, 1.0)))

    # AA1: angle between P1's position relative to P2 (u_2to1) and P2's tail (-nose2_ned)
    tail2_ned = -nose2_ned
    aa1_deg = math.degrees(math.acos(np.clip(np.dot(u_2to1, tail2_ned), -1.0, 1.0)))

    # AA2: angle between P2's position relative to P1 (u_1to2) and P1's tail (-nose1_ned)
    tail1_ned = -nose1_ned
    aa2_deg = math.degrees(math.acos(np.clip(np.dot(u_1to2, tail1_ned), -1.0, 1.0)))

    return dist_m, ta1_deg, aa1_deg, ta2_deg, aa2_deg


def run_match(
    agent1,
    agent2,
    init_dist_ft: float = 6000.0,
    init_alt1_ft: float = 15000.0,
    init_alt2_ft: float = 15000.0,
    init_speed_kts: float = 340.0,
    scenario: str = "head_on",
    max_steps: int = 18000,
    acmi_path: str = None,
):
    """
    Run a single 1v1 match up to 18,000 steps (300s at 60Hz) and return detailed results.
    """
    agent1.reset()
    agent2.reset()

    base_lon = 121.948555
    base_lat = 23.060552
    dist_m = init_dist_ft * 0.3048

    if scenario == "head_on":
        brg = 0.0
        psi1 = 180.0  # P1 is North of P2, facing South (180)
        psi2 = 0.0    # P2 is at base, facing North (0)
    elif scenario == "offset_merge":
        brg = 15.0
        psi1 = 180.0
        psi2 = 0.0
    elif scenario == "perch_offensive":
        # P1 starts behind P2
        brg = 180.0
        psi1 = 0.0
        psi2 = 0.0
    elif scenario == "perch_defensive":
        # P1 starts in front of P2 (P2 is right on P1's tail.)
        brg = 0.0
        psi1 = 0.0
        psi2 = 0.0
    elif scenario == "beam":
        brg = 90.0
        psi1 = 270.0
        psi2 = 0.0
    else:
        brg = random.uniform(0.0, 360.0)
        psi1 = random.uniform(0.0, 360.0)
        psi2 = random.uniform(0.0, 360.0)

    p1_lon, p1_lat = CalculateCoordinates(base_lon, base_lat, brg, dist_m)

    fdm1 = Fdm(
        fdm_id=1,
        fdm_aircraft="f16",
        fdm_ic_v=init_speed_kts,
        fdm_ic_lat=p1_lat,
        fdm_ic_long=p1_lon,
        fdm_ic_h=init_alt1_ft,
        fdm_ic_psi=psi1,
        fdm_ic_theta=0.0,
        fdm_ic_phi=0.0,
    )
    fdm2 = Fdm(
        fdm_id=2,
        fdm_aircraft="f16",
        fdm_ic_v=init_speed_kts,
        fdm_ic_lat=base_lat,
        fdm_ic_long=base_lon,
        fdm_ic_h=init_alt2_ft,
        fdm_ic_psi=psi2,
        fdm_ic_theta=0.0,
        fdm_ic_phi=0.0,
    )

    dt = 1.0 / 60.0
    att_frames_1 = 0
    att_frames_2 = 0
    g_frames_1 = 0
    g_frames_2 = 0
    sum_pos_1 = 0.0
    sum_pos_2 = 0.0

    winner = 0
    reason = "time_up"

    if acmi_path:
        with open(acmi_path, "w", encoding="utf-8-sig") as f:
            f.write("FileType=text/acmi/tacview\nFileVersion=2.1\n0,ReferenceTime=2026-11-07T00:00:00Z\n")

    for step in range(1, max_steps + 1):
        obs1 = extract_obs_26(fdm1, fdm2)
        obs2 = extract_obs_26(fdm2, fdm1)

        act1 = agent1.get_action(obs1)
        act2 = agent2.get_action(obs2)

        fdm1.sendAction(act1)
        fdm2.sendAction(act2)
        fdm1.step()
        fdm2.step()

        # Re-read post-step states for scoring
        obs1_post = extract_obs_26(fdm1, fdm2)
        obs2_post = extract_obs_26(fdm2, fdm1)

        alt1_m = obs1_post[2] * 0.3048
        alt2_m = obs2_post[2] * 0.3048
        dist_m, ta1_deg, aa1_deg, ta2_deg, aa2_deg = compute_geometry(obs1_post, obs2_post)
        dist_ft = dist_m / 0.3048

        # Position advantage indicator P(t)
        df = distance_factor(dist_m)
        ta1_norm = max(0.0, (90.0 - abs(ta1_deg)) / 90.0) if ta1_deg < 90.0 else 0.0
        aa1_norm = max(0.0, (90.0 - abs(aa1_deg)) / 90.0) if aa1_deg < 90.0 else 0.0
        sum_pos_1 += (ta1_norm + aa1_norm) * df

        ta2_norm = max(0.0, (90.0 - abs(ta2_deg)) / 90.0) if ta2_deg < 90.0 else 0.0
        aa2_norm = max(0.0, (90.0 - abs(aa2_deg)) / 90.0) if aa2_deg < 90.0 else 0.0
        sum_pos_2 += (ta2_norm + aa2_norm) * df

        # G-load > 9G check
        if abs(obs1_post[14]) > 9.0:
            g_frames_1 += 1
        if abs(obs2_post[14]) > 9.0:
            g_frames_2 += 1

        # Effective gun attack check: TA <= 2.0 deg and 500 <= dist_ft <= 3000
        if 500.0 <= dist_ft <= 3000.0:
            if ta1_deg <= 2.0:
                att_frames_1 += 1
            if ta2_deg <= 2.0:
                att_frames_2 += 1

        if acmi_path and (step % 2 == 0):
            with open(acmi_path, "a", encoding="utf-8-sig") as f:
                t_sec = step * dt
                f.write(f"#{t_sec:.2f}\n")
                f.write(
                    f"A0001,T={obs1_post[1]}|{obs1_post[0]}|{alt1_m}|{obs1_post[3]}|{obs1_post[4]}|{obs1_post[5]},Name=F16_P1,Color=Blue\n"
                )
                f.write(
                    f"B0001,T={obs2_post[1]}|{obs2_post[0]}|{alt2_m}|{obs2_post[3]}|{obs2_post[4]}|{obs2_post[5]},Name=F16_P2,Color=Red\n"
                )

        # Compute current S_advantage for both players
        s_adv_1 = 10000.0 * (att_frames_1 * dt) - 100.0 * (g_frames_1 * dt) + sum_pos_1
        s_adv_2 = 10000.0 * (att_frames_2 * dt) - 100.0 * (g_frames_2 * dt) + sum_pos_2

        # Check termination conditions (Table 3 of official rules)
        # 1. Crash (< 50m altitude)
        if alt1_m < 50.0 and alt2_m < 50.0:
            winner = 1 if s_adv_1 >= s_adv_2 else 2
            reason = "both_crash"
            break
        elif alt1_m < 50.0:
            winner = 2
            reason = "p1_crash"
            break
        elif alt2_m < 50.0:
            winner = 1
            reason = "p2_crash"
            break

        # 2. Mid-air collision (< 15m distance)
        if dist_m < 15.0:
            winner = 1 if s_adv_1 >= s_adv_2 else 2
            reason = "collision"
            break

        # 3. Gun Kill (180 frames = 3.0 seconds)
        if att_frames_1 >= 180 and att_frames_2 >= 180:
            winner = 1 if s_adv_1 >= s_adv_2 else 2
            reason = "simultaneous_kill"
            break
        elif att_frames_1 >= 180:
            winner = 1
            reason = "p1_gun_kill"
            break
        elif att_frames_2 >= 180:
            winner = 2
            reason = "p2_gun_kill"
            break

    t_sim = step * dt
    s_adv_1 = 10000.0 * (att_frames_1 * dt) - 100.0 * (g_frames_1 * dt) + sum_pos_1
    s_adv_2 = 10000.0 * (att_frames_2 * dt) - 100.0 * (g_frames_2 * dt) + sum_pos_2

    s_kill_1 = 30000.0 * (1.0 + (300.0 - t_sim) / 300.0) if att_frames_1 >= 180 else 0.0
    s_kill_2 = 30000.0 * (1.0 + (300.0 - t_sim) / 300.0) if att_frames_2 >= 180 else 0.0

    total_score_1 = s_adv_1 + s_kill_1
    total_score_2 = s_adv_2 + s_kill_2

    if winner == 0:
        winner = 1 if s_adv_1 > s_adv_2 else (2 if s_adv_2 > s_adv_1 else 0)
        reason = "advantage_points"

    return {
        "winner": winner,
        "reason": reason,
        "sim_time_s": t_sim,
        "steps": step,
        "p1_att_s": att_frames_1 * dt,
        "p2_att_s": att_frames_2 * dt,
        "p1_g_s": g_frames_1 * dt,
        "p2_g_s": g_frames_2 * dt,
        "p1_pos_score": sum_pos_1,
        "p2_pos_score": sum_pos_2,
        "p1_total_score": total_score_1,
        "p2_total_score": total_score_2,
    }


if __name__ == "__main__":
    print("=== Loading Agents for 1v1 Official Competition Arena Benchmark ===")
    ace = AcePilot()
    sac_official = OfficialSACAgent("model/jsbsim_sac_140800000_steps.zip", fix_elevator_bug=False)
    sac_fixed = OfficialSACAgent("model/jsbsim_sac_140800000_steps.zip", fix_elevator_bug=True)

    scenarios = [
        ("Head-On 3000ft", 3000.0, 15000.0, 15000.0, "head_on"),
        ("Head-On 6000ft", 6000.0, 15000.0, 15000.0, "head_on"),
        ("Head-On 9000ft", 9000.0, 15000.0, 15000.0, "head_on"),
        ("Offset Merge 6000ft (Alt Diff)", 6000.0, 12000.0, 16000.0, "offset_merge"),
        ("Beam Aspect 6000ft", 6000.0, 15000.0, 15000.0, "beam"),
        ("Perch Offensive 3000ft", 3000.0, 14000.0, 14000.0, "perch_offensive"),
        ("Perch Defensive 3000ft (Enemy on our 6!)", 3000.0, 14000.0, 14000.0, "perch_defensive"),
    ]

    for opp_name, opp_agent in [("Official SAC (Default)", sac_official), ("Official SAC (Fixed Elevator)", sac_fixed)]:
        print(f"\n======================================================================")
        print(f" MATCHUP: AcePilot (P1)  vs  {opp_name} (P2)")
        print(f"======================================================================")
        wins = 0
        for name, d_ft, a1, a2, scen in scenarios:
            t0 = time.time()
            res = run_match(ace, opp_agent, init_dist_ft=d_ft, init_alt1_ft=a1, init_alt2_ft=a2, scenario=scen)
            dt_wall = time.time() - t0
            if res["winner"] == 1:
                wins += 1
            win_str = "ACE WIN" if res["winner"] == 1 else ("OPP WIN" if res["winner"] == 2 else "DRAW")
            print(
                f"[{win_str:7s}] {name:38s} | {res['reason']:16s} in {res['sim_time_s']:5.1f}s | "
                f"Gun: {res['p1_att_s']:4.2f}s vs {res['p2_att_s']:4.2f}s | "
                f"Score: {res['p1_total_score']:8.0f} vs {res['p2_total_score']:8.0f} ({dt_wall:.2f}s)"
            )
        print(f"--> Summary vs {opp_name}: {wins}/{len(scenarios)} Wins ({wins/len(scenarios)*100:.1f}%)")
