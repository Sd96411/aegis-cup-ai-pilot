# -*- coding: utf-8 -*-
"""ApexPilotV10：陪練對手 Apex 第 10 版。
開發 Challenger 期間只當黑箱對打，未讀原始碼。"""

import math
import numpy as np

EARTH_RADIUS_M = 6378137.0
FT_TO_M = 0.3048
M_TO_FT = 1.0 / 0.3048
DT = 1.0 / 60.0
GUN_MAX_FT = 3000.0
GUN_MIN_FT = 500.0


class ApexPilotV10:
    def __init__(self, params: dict = None):
        self.dt = DT
        self.params = {
            # 追蹤與控制增益 (承襲 AcePilot 頂級機砲鎖定)
            "k_pos_far": 2.65,
            "k_pos_near": 3.40,
            "kp_roll_far": 2.10,
            "kp_roll_near": 1.25,
            "kd_roll": 0.16,
            "kp_el_fine": 0.108,
            "kp_el_coarse": 0.075,
            "ki_el": 0.050,
            "kd_el": 0.0075,
            "k_ff_q": 2.10,
            "kp_yaw_fine": 0.125,
            "kp_yaw_coarse": 0.070,
            "ki_yaw": 0.042,
            "kd_yaw": 0.0068,
            "k_ff_r": 1.75,
            
            # 角點速度與能量管理 (融合 Challenger v2 實測包線)
            "target_mach": 0.805,       # 角點最高轉彎率 Mach (17 deg/s)
            "bleed_mach": 0.815,        # 破轉時控速點
            "energy_kcas": 225.0,       # 能量下限 (低於此值卸載加速)
            "sustain_n_per_kcas": 0.016,
            
            # 防禦突破
            "defend_run_ft": 2550.0,    # 敵機在後方且大於此距離時：俯衝全油門衝刺，拉出 3000ft 射程外
            "defend_break_ft": 2500.0,  # 敵機近身時：極限角點破轉
            "break_plane_deg": -10.0,   # 破轉仰角
            
            # 對頭最後錯開
            "head_on_dodge_ft": 480.0,  # 500ft 內機砲已失效，進行側向脫離防撞
        }
        if params:
            self.params.update(params)
        self.reset()

    def reset(self):
        self.prev_raw_obs = None
        self.extrapolated_steps = 0
        self.prev_enemy_vel_ned = None
        self.enemy_acc_ned = np.zeros(3, dtype=np.float64)
        self.int_pitch_err = 0.0
        self.int_yaw_err = 0.0
        self.prev_e_pitch_deg = None
        self.prev_e_yaw_deg = None
        self.last_cmd = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.step_count = 0
        self.break_side = 0.0

        # 比分感知狀態
        self.own_att_frames = 0
        self.enm_att_frames_est = 0
        self.own_g_frames = 0
        self.own_pos_score = 0.0
        self.enm_pos_score_est = 0.0

    @property
    def score_diff_est(self) -> float:
        own_adv = (
            10000.0 * (self.own_att_frames * self.dt)
            - 100.0 * (self.own_g_frames * self.dt)
            + self.own_pos_score
        )
        enm_adv = (
            10000.0 * (self.enm_att_frames_est * self.dt)
            + self.enm_pos_score_est
        )
        return own_adv - enm_adv

    @staticmethod
    def _ned_to_body_matrix(phi_rad: float, theta_rad: float, psi_rad: float) -> np.ndarray:
        cp, sp = math.cos(phi_rad), math.sin(phi_rad)
        ct, st = math.cos(theta_rad), math.sin(theta_rad)
        cy, sy = math.cos(psi_rad), math.sin(psi_rad)

        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=np.float64)
        ry = np.array([[ct, 0.0, -st], [0.0, 1.0, 0.0], [st, 0.0, ct]], dtype=np.float64)
        rz = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return rx @ ry @ rz

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        self.step_count += 1
        P = self.params
        g_acc = 9.80665
        obs_arr = np.asarray(obs, dtype=np.float64)

        # 0. CTRA 封包遺失/重複保護
        is_duplicate = False
        if (
            self.prev_raw_obs is not None
            and self.step_count > 5
            and np.allclose(obs_arr, self.prev_raw_obs, atol=1e-12)
        ):
            self.extrapolated_steps = min(self.extrapolated_steps + 1, 5)
            is_duplicate = True
        else:
            self.prev_raw_obs = obs_arr.copy()
            self.extrapolated_steps = 0

        # 1. 狀態解算
        lat1_deg, lon1_deg, alt1_ft = float(obs_arr[0]), float(obs_arr[1]), float(obs_arr[2])
        roll_deg, pitch_deg, yaw_deg = float(obs_arr[3]), float(obs_arr[4]), float(obs_arr[5])
        vn1_fps, ve1_fps, vd1_fps = float(obs_arr[6]), float(obs_arr[7]), float(obs_arr[8])
        p_radps, q_radps, r_radps = float(obs_arr[9]), float(obs_arr[10]), float(obs_arr[11])
        vc_fps, vt_fps, g_load_raw = float(obs_arr[12]), float(obs_arr[13]), float(obs_arr[14])
        u_fps, v_fps, w_fps = float(obs_arr[15]), float(obs_arr[16]), float(obs_arr[17])
        alpha_deg, beta_deg = float(obs_arr[18]), float(obs_arr[19])

        lat2_deg, lon2_deg, alt2_ft = float(obs_arr[20]), float(obs_arr[21]), float(obs_arr[22])
        vn2_fps, ve2_fps, vd2_fps = float(obs_arr[23]), float(obs_arr[24]), float(obs_arr[25])

        abs_g = abs(g_load_raw)
        alt1_m = alt1_ft * FT_TO_M
        alt2_m = alt2_ft * FT_TO_M

        lat1_rad = math.radians(lat1_deg)
        lon1_rad = math.radians(lon1_deg)
        lat2_rad = math.radians(lat2_deg)
        lon2_rad = math.radians(lon2_deg)

        dn_m = (lat2_rad - lat1_rad) * EARTH_RADIUS_M
        de_m = (lon2_rad - lon1_rad) * EARTH_RADIUS_M * math.cos(lat1_rad)
        dd_m = -(alt2_m - alt1_m)
        pos_rel_ned = np.array([dn_m, de_m, dd_m], dtype=np.float64)

        own_vel_ned = np.array([vn1_fps, ve1_fps, vd1_fps], dtype=np.float64) * FT_TO_M
        enm_vel_ned = np.array([vn2_fps, ve2_fps, vd2_fps], dtype=np.float64) * FT_TO_M
        rel_vel_ned = enm_vel_ned - own_vel_ned

        if is_duplicate:
            dt_ext = self.extrapolated_steps * self.dt
            pos_rel_ned += rel_vel_ned * dt_ext + 0.5 * self.enemy_acc_ned * (dt_ext ** 2)
            enm_vel_ned += self.enemy_acc_ned * dt_ext
            rel_vel_ned = enm_vel_ned - own_vel_ned
            roll_deg += math.degrees(p_radps * dt_ext)
            pitch_deg += math.degrees(q_radps * dt_ext)
            yaw_deg += math.degrees(r_radps * dt_ext)

        dist_m = float(np.linalg.norm(pos_rel_ned))
        dist_ft = dist_m * M_TO_FT

        own_speed_mps = max(float(np.linalg.norm(own_vel_ned)), 40.0)
        enm_speed_mps = max(float(np.linalg.norm(enm_vel_ned)), 40.0)
        vt_kts = vt_fps * 0.5924838
        vc_kts = vc_fps * 0.5924838
        mach = vt_fps / (1116.5 * math.sqrt(max(1.0 - 6.875e-6 * alt1_ft, 0.7519)))

        if not is_duplicate:
            if self.prev_enemy_vel_ned is not None:
                raw_acc = (enm_vel_ned - self.prev_enemy_vel_ned) / self.dt
                raw_acc = np.clip(raw_acc, -90.0, 90.0)
                self.enemy_acc_ned = 0.82 * self.enemy_acc_ned + 0.18 * raw_acc
            self.prev_enemy_vel_ned = enm_vel_ned.copy()

        unit_los_ned = pos_rel_ned / max(dist_m, 1e-3)
        closure_mps = -float(np.dot(rel_vel_ned, unit_los_ned))

        phi_rad = math.radians(roll_deg)
        theta_rad = math.radians(pitch_deg)
        psi_rad = math.radians(yaw_deg)
        alpha_rad = math.radians(alpha_deg)
        r_ned_to_body = self._ned_to_body_matrix(phi_rad, theta_rad, psi_rad)

        true_los_body = r_ned_to_body @ pos_rel_ned
        true_ta_deg = math.degrees(math.acos(np.clip(float(true_los_body[0]) / max(dist_m, 1e-5), -1.0, 1.0)))

        los_enm_to_own = -pos_rel_ned
        cos_aa = np.clip(
            np.dot(-enm_vel_ned, los_enm_to_own) / (enm_speed_mps * max(dist_m, 1e-5)),
            -1.0,
            1.0,
        )
        aa_deg = math.degrees(math.acos(cos_aa))
        enm_ta_est_deg = 180.0 - aa_deg

        # 計分感知
        in_gun_dist = (GUN_MIN_FT <= dist_ft <= GUN_MAX_FT)
        if in_gun_dist and true_ta_deg <= 2.0:
            self.own_att_frames += 1
        if in_gun_dist and enm_ta_est_deg <= 3.8:
            self.enm_att_frames_est += 1
        if abs_g > 9.0:
            self.own_g_frames += 1

        df = 0.1 if dist_m < 150.0 else (1.2 if dist_m < 500.0 else (1.0 if dist_m < 1500.0 else (0.5 if dist_m <= 3000.0 else 0.1)))
        ta_norm_own = max(0.0, (90.0 - true_ta_deg) / 90.0) if true_ta_deg < 90.0 else 0.0
        aa_norm_own = max(0.0, (90.0 - aa_deg) / 90.0) if aa_deg < 90.0 else 0.0
        self.own_pos_score += (ta_norm_own + aa_norm_own) * df

        score_diff = self.score_diff_est

        # 2. 地形硬防護 (Hard Deck Floor)
        descent_mps = float(own_vel_ned[2])
        abs_bank_rad = abs(phi_rad)
        roll_time_to_level = abs_bank_rad / 2.2
        stopping_dist_m = descent_mps * (roll_time_to_level + 0.35) + (descent_mps ** 2) / (2.0 * 38.0) if descent_mps > 0.0 else 0.0
        safety_floor_m = 155.0 + stopping_dist_m

        if alt1_m < safety_floor_m or alt1_m < 135.0:
            roll_err = -phi_rad
            aileron_cmd = float(np.clip(2.4 * roll_err - 0.25 * p_radps, -1.0, 1.0))
            if abs_bank_rad > math.radians(80.0):
                elevator_cmd = 0.15
            else:
                pitch_err = math.radians(22.0) - theta_rad
                elevator_cmd = float(np.clip(-2.8 * pitch_err + 0.35 * q_radps, -0.95, 0.2))
                if abs_g > 8.4:
                    elevator_cmd *= 0.75
            rudder_cmd = float(np.clip(0.02 * beta_deg, -0.3, 0.3))
            throttle_cmd = 1.0 if vt_kts < 450.0 else 0.5
            return np.array([aileron_cmd, elevator_cmd, rudder_cmd, throttle_cmd], dtype=np.float32)

        # 3. 戰術瞄準點與戰鬥模式切換
        is_rear_threat = (true_ta_deg > 105.0 and enm_ta_est_deg < 35.0 and dist_ft < 4500.0)
        is_head_on = (aa_deg > 140.0 and true_ta_deg < 25.0 and closure_mps > 50.0)
        is_gun_lock = (true_ta_deg <= 25.0 and dist_ft <= GUN_MAX_FT)

        pos_rel_bfm = pos_rel_ned.copy()
        throttle_cmd = 1.0

        # 防禦模式（破除 Perch Defensive 被 12.4s 擊落的弱點）
        if is_rear_threat and not is_gun_lock:
            # 情況 A：距離尚在 2500ft 外且敵機未達鎖定 -> 俯衝直線加速脫離 3000ft 射程
            if dist_ft > P["defend_run_ft"] and alt1_ft > 3500.0 and closure_mps < 100.0:
                self.break_side = 0.0
                flat_dir = np.array([own_vel_ned[0], own_vel_ned[1], 0.0])
                flat_norm = float(np.linalg.norm(flat_dir))
                if flat_norm > 1.0:
                    flat_dir /= flat_norm
                dive_down = 0.10 * float(np.linalg.norm(pos_rel_ned)) if alt1_ft > 4500.0 else 0.0
                aim_ned = flat_dir * dist_m + np.array([0.0, 0.0, dive_down])
                throttle_cmd = 1.0
            else:
                # 情況 B：近距離被咬 (< 2500ft) -> 極限角點破轉 (Break Turn)
                if self.break_side == 0.0:
                    body_right = r_ned_to_body[1, :]
                    proj_right = float(np.dot(pos_rel_ned, body_right))
                    self.break_side = 1.0 if proj_right >= 0.0 else -1.0
                
                # 破轉平面：側向拉起（低空嚴禁下俯，避免撞地）
                body_right = r_ned_to_body[1, :]
                body_up = -r_ned_to_body[2, :]
                plane_pitch = P["break_plane_deg"] if alt1_ft > 5000.0 else max(P["break_plane_deg"], 5.0)
                plane_rad = math.radians(plane_pitch)
                break_dir = self.break_side * body_right * math.cos(plane_rad) + body_up * math.sin(plane_rad)
                aim_ned = own_vel_ned * 1.2 + break_dir * dist_m
                
                # 破轉控速：收油降至 Mach 0.815 角點速度，轉得比滿油追兵更快
                if mach > P["bleed_mach"]:
                    throttle_cmd = float(np.clip(1.0 - (mach - P["bleed_mach"]) * 14.0, 0.0, 1.0))
                else:
                    throttle_cmd = 1.0
        else:
            self.break_side = 0.0
            
            # 對頭交會模式 (Head-on)
            if is_head_on:
                if dist_ft < P["head_on_dodge_ft"]:
                    # 500ft 內機砲已失效：側向錯開防撞
                    side_vector = r_ned_to_body.T @ np.array([0.0, 90.0, -30.0], dtype=np.float64)
                    aim_ned = pos_rel_bfm + side_vector
                    throttle_cmd = 0.85
                else:
                    # 500ft 以上：全程純指向持續鎖定（承襲 AcePilot 優勢，絕無仰角偏差）
                    aim_ned = pos_rel_bfm.copy()
                    throttle_cmd = 1.0 if dist_ft > GUN_MAX_FT else 0.58
            elif dist_ft > GUN_MAX_FT:
                # 遠距前置攔截
                t_lead = np.clip((dist_m - 850.0) / 700.0, 0.0, 1.4)
                if aa_deg > 130.0:
                    t_lead *= 0.12
                aim_ned = pos_rel_bfm + enm_vel_ned * t_lead + 0.15 * self.enemy_acc_ned * (t_lead ** 2)
                
                # 角點空速巡航：若 Mach > 0.82 則收油，維持最高瞬時轉彎潛力
                if mach > P["target_mach"]:
                    throttle_cmd = float(np.clip(1.0 - (mach - P["target_mach"]) * 12.0, 0.0, 1.0))
                else:
                    throttle_cmd = 1.0
            elif true_ta_deg <= 25.0:
                # 進入射程且指向良好：純指向機砲鎖定
                aim_ned = pos_rel_bfm.copy()
                if aa_deg < 60.0 and closure_mps > 50.0 and dist_m < 500.0:
                    throttle_cmd = max(0.20, 1.0 - closure_mps / 120.0)
                else:
                    throttle_cmd = 1.0
            else:
                # 機動纏鬥 (ACM Maneuvering)
                lead_sec = np.clip((true_ta_deg - 25.0) * 0.025, 0.0, 0.45)
                aim_ned = pos_rel_bfm + enm_vel_ned * lead_sec
                if mach > P["target_mach"]:
                    throttle_cmd = float(np.clip(1.0 - (mach - P["target_mach"]) * 12.0, 0.0, 1.0))
                else:
                    throttle_cmd = 1.0

        # 低空高度保護
        if alt1_m < 420.0 and aim_ned[2] > -20.0:
            floor_bias = np.clip((420.0 - alt1_m) / 220.0, 0.0, 1.0)
            aim_ned = aim_ned.copy()
            aim_ned[2] = min(aim_ned[2], -floor_bias * 0.25 * dist_m)

        # 4. S^2 測地線誤差計算
        aim_dist = max(float(np.linalg.norm(aim_ned)), 1.0)
        aim_body = r_ned_to_body @ aim_ned
        ax_b, ay_b, az_b = float(aim_body[0]), float(aim_body[1]), float(aim_body[2])

        ux = np.clip(ax_b / aim_dist, -1.0, 1.0)
        uy = ay_b / aim_dist
        uz = az_b / aim_dist

        aim_ta_rad = math.acos(ux)
        aim_ta_deg = math.degrees(aim_ta_rad)

        yz_norm = math.hypot(uy, uz)
        if yz_norm > 1e-6:
            dir_yaw = uy / yz_norm
            dir_pitch = -uz / yz_norm
        else:
            dir_yaw = 1.0 if aim_ta_deg > 90.0 else 0.0
            dir_pitch = 0.0 if aim_ta_deg > 90.0 else 1.0

        e_pitch_rad = aim_ta_rad * dir_pitch
        e_yaw_rad = aim_ta_rad * dir_yaw
        e_pitch_deg = math.degrees(e_pitch_rad)
        e_yaw_deg = math.degrees(e_yaw_rad)

        # 視線角速度與前饋
        omega_los_ned = np.cross(pos_rel_ned, rel_vel_ned) / max(dist_m * dist_m, 100.0)
        omega_los_body = r_ned_to_body @ omega_los_ned
        q_los = float(omega_los_body[1])
        r_los = float(omega_los_body[2])

        acc_los_ned = np.cross(pos_rel_ned, self.enemy_acc_ned) / max(dist_m * dist_m, 200.0)
        acc_los_body = r_ned_to_body @ acc_los_ned
        q_acc_ff = float(acc_los_body[1]) * 0.15
        r_acc_ff = float(acc_los_body[2]) * 0.15

        grav_rate = g_acc / own_speed_mps
        q_grav = grav_rate * math.cos(theta_rad) * math.cos(phi_rad)
        r_grav = grav_rate * math.cos(theta_rad) * math.sin(phi_rad)

        k_pos = P["k_pos_near"] if aim_ta_deg < 15.0 else P["k_pos_far"]
        q_des = k_pos * e_pitch_rad + q_los + q_acc_ff + 0.4 * q_grav
        r_des = k_pos * e_yaw_rad + r_los + r_acc_ff + 0.4 * r_grav

        # 5. 副翼 (Aileron) 滾轉控制
        if aim_ta_deg <= 4.0:
            rate_norm = math.hypot(r_los, q_los)
            if rate_norm > 0.04:
                desired_roll_err = math.atan2(r_los, max(q_los + 0.5 * q_grav, 0.03))
            else:
                desired_roll_err = e_yaw_rad * 1.5
            kp_roll = P["kp_roll_near"]
        elif aim_ta_deg <= 14.0 and e_pitch_deg < -1.0 and abs(e_yaw_deg) < 5.5:
            desired_roll_err = e_yaw_rad * 2.2
            kp_roll = 1.35
        else:
            desired_roll_err = math.atan2(r_des, q_des + 1e-6)
            kp_roll = P["kp_roll_far"] if aim_ta_deg > 20.0 else 1.65

        aileron_cmd = float(np.clip(kp_roll * desired_roll_err - P["kd_roll"] * p_radps, -1.0, 1.0))

        # 6. 升降舵 (Elevator) 俯仰控制
        if self.prev_e_pitch_deg is None:
            self.prev_e_pitch_deg = e_pitch_deg
        el_rate_degps = (e_pitch_deg - self.prev_e_pitch_deg) / self.dt
        self.prev_e_pitch_deg = e_pitch_deg

        if aim_ta_deg < 6.0:
            self.int_pitch_err = float(np.clip(self.int_pitch_err + e_pitch_deg * self.dt, -4.0, 4.0))
        else:
            self.int_pitch_err *= 0.85

        if aim_ta_deg > 18.0:
            align_cos = math.cos(desired_roll_err)
            if align_cos > 0.0:
                pull_cmd = 0.30 + 0.70 * (align_cos ** 1.1)
                elevator_cmd = -pull_cmd
            else:
                elevator_cmd = 0.04
        else:
            kp_el = P["kp_el_fine"] if aim_ta_deg < 4.0 else P["kp_el_coarse"]
            ki_el = P["ki_el"] if aim_ta_deg < 3.5 else 0.012
            kd_el = P["kd_el"]
            k_ff_q = P["k_ff_q"]

            grav_trim = -0.046 / max(math.cos(phi_rad), 0.35) if abs(phi_rad) < 1.3 else -0.055
            pitch_drive = (
                kp_el * e_pitch_deg
                + ki_el * self.int_pitch_err
                + kd_el * el_rate_degps
                + k_ff_q * (q_los + q_acc_ff)
            )
            elevator_cmd = -pitch_drive + grav_trim

        # 低速失速預防
        max_alpha = 16.5 if (aim_ta_deg > 45.0 and vt_kts < 255.0) else 22.5
        if alpha_deg > max_alpha:
            alpha_excess = np.clip((alpha_deg - max_alpha) / 5.0, 0.0, 1.0)
            elevator_cmd = max(elevator_cmd, -0.35 * (1.0 - alpha_excess))

        # G 值限制 (避免扣分)
        g_soft_limit = 8.60 if score_diff < -1500.0 else 8.35
        if abs_g > g_soft_limit:
            g_excess = np.clip((abs_g - g_soft_limit) / 0.45, 0.0, 1.0)
            elevator_cmd = elevator_cmd * (1.0 - 0.72 * g_excess) + 0.05 * g_excess

        elevator_cmd = float(np.clip(elevator_cmd, -1.0, 0.44))

        # 7. 方向舵 (Rudder) 機鼻微調鎖定
        if self.prev_e_yaw_deg is None:
            self.prev_e_yaw_deg = e_yaw_deg
        az_rate_degps = (e_yaw_deg - self.prev_e_yaw_deg) / self.dt
        self.prev_e_yaw_deg = e_yaw_deg

        roll_yaw_comp = -0.12 * p_radps * math.tan(np.clip(alpha_rad, -0.3, 0.45))
        if aim_ta_deg < 14.0:
            self.int_yaw_err = float(np.clip(self.int_yaw_err + e_yaw_deg * self.dt, -3.5, 3.5))
            kp_yaw = P["kp_yaw_fine"] if aim_ta_deg < 4.0 else P["kp_yaw_coarse"]
            ki_yaw = P["ki_yaw"] if aim_ta_deg < 3.5 else 0.0
            kd_yaw = P["kd_yaw"]
            k_ff_r = P["k_ff_r"]

            yaw_drive = (
                kp_yaw * e_yaw_deg
                + ki_yaw * self.int_yaw_err
                + kd_yaw * az_rate_degps
                + k_ff_r * (r_los + r_acc_ff)
            )
            rudder_cmd = -yaw_drive + roll_yaw_comp
        else:
            self.int_yaw_err = 0.0
            rudder_cmd = 0.025 * beta_deg + roll_yaw_comp

        rudder_cmd = float(np.clip(rudder_cmd, -0.6, 0.6))
        throttle_cmd = float(np.clip(throttle_cmd, 0.0, 1.0))

        cmd = np.array([aileron_cmd, elevator_cmd, rudder_cmd, throttle_cmd], dtype=np.float32)
        self.last_cmd = cmd
        return cmd
