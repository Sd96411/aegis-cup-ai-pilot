# -*- coding: utf-8 -*-
"""ApexPilotV14：陪練對手 Apex 第 14 版。
開發 Challenger 期間只當黑箱對打，未讀原始碼。"""

import math
import numpy as np
from apex_pilot_v13 import ApexPilotV13, DT, GRAVITY_FPS2


class ApexPilotV14(ApexPilotV13):
    """ApexPilotV14：見檔頭說明。"""

    DEFAULTS = {
        **ApexPilotV13.DEFAULTS,
        "init_trim": -0.03,
        # 二階精細指向增益 (V14 強化版：奪回 Head-on 迎頭優勢)
        "merge_ki": 240.0,
        "merge_kii": 450.0,
        "merge_k": 14.7734,
        "merge_kq": 3.957,
        "merge_cap": 3.378,
        "merge_deg": 1.5,
        "merge_thr": 0.5,
    }

    def _fly(self, s, plan):
        p = self.p
        nose, right, down = s["nose"], s["right"], s["down"]
        aim = plan["aim"]

        axis = np.cross(nose, aim)
        sin_off = float(np.linalg.norm(axis))
        off = math.atan2(sin_off, float(np.dot(nose, aim)))
        axis_hat = axis / sin_off if sin_off > 1e-7 else np.zeros(3)
        w_cmd = axis_hat * min(p["k_ang"] * off, math.radians(p["w_max_deg"])) + plan["ff"] * s["los_rate"]

        a_cmd = s["speed"] * np.cross(w_cmd, nose)
        a_lift = a_cmd - np.array([0.0, 0.0, GRAVITY_FPS2])
        a_up = -float(np.dot(a_lift, down))
        a_side = float(np.dot(a_lift, right))

        if a_up < 0.0 and off < math.radians(15.0) and abs(s["phi"]) < math.radians(100.0):
            d_phi = float(np.clip(math.atan2(a_side, GRAVITY_FPS2), -1.05, 1.05))
            if abs(a_side) > -a_up * 0.5:
                n_cmd = max(a_up / GRAVITY_FPS2, 0.1)
            else:
                n_cmd = a_up / GRAVITY_FPS2
        else:
            d_phi = math.atan2(a_side, a_up)
            n_cmd = math.hypot(a_side, a_up) / GRAVITY_FPS2

        if n_cmd > 0.0:
            n_cmd *= max(math.cos(min(abs(d_phi), math.radians(80.0))), 0.25)
        n_cmd = float(np.clip(n_cmd, -1.0, plan["n_max"]))

        # 滾轉副翼
        p_cmd = np.clip(math.degrees(d_phi) * p["k_phi"], -p["p_max_deg"], p["p_max_deg"])
        p_now = math.degrees(s["p"])
        aileron = float(p_cmd) * p["ail_per_dps"] + p["k_p"] * (float(p_cmd) - p_now)

        # 俯仰升降舵
        err_n = n_cmd - s["g_now"]
        sched = min((450.0 / max(s["kcas"], 150.0)) ** 2, 3.0)
        self.elev_integ = float(np.clip(self.elev_integ + p["k_n_i"] * sched * err_n * DT, -0.6, 1.0))
        elevator = -(self.elev_integ + p["k_n"] * sched * err_n) + p["k_q"] * s["q"]

        # 精細指向閉迴路 (V14 修正型阻尼與增益)
        gains = plan.get("ki")
        fine_deg_limit = gains[5] if gains else p["fine_deg"]
        if plan.get("fine", False) and off < math.radians(fine_deg_limit):
            err_up = -math.atan2(float(np.dot(aim, down)), float(np.dot(aim, nose)))
            q_ff = plan["ff"] * float(np.dot(s["los_rate"], right))
            ki, kii, k, kq, cap = gains[:5] if gains else (p["fine_ki"], 0.0, p["fine_k"], p["fine_kq"], p["fine_cap"])
            self.trim_rate = float(np.clip(self.trim_rate + kii * sched * err_up * DT, -0.5, 0.5)) if kii else 0.0
            self.elev_integ = float(np.clip(self.elev_integ + (ki * sched * err_up + self.trim_rate) * DT, -0.6, 1.0))
            elevator = -self.elev_integ + kq * min(sched, cap) * (s["q"] - q_ff - k * err_up)

        # G 限保護
        g_now = abs(s["g_now"])
        g_rate = (g_now - self.prev_g) / DT
        self.prev_g = g_now
        self.g_rate += 0.25 * (g_rate - self.g_rate)
        if g_now + 0.15 * max(self.g_rate, 0.0) > 8.65:
            elevator = max(elevator, -self.elev_integ * 0.6)
            self.elev_integ *= 0.90

        # 方向舵機鼻微調
        rudder = 0.0
        if off < math.radians(4.0):
            err_side = math.atan2(float(np.dot(aim, right)), float(np.dot(aim, nose)))
            rudder = -float(np.clip(math.degrees(err_side) * 0.04, -0.3, 0.3))

        throttle = float(np.clip(plan["throttle"], 0.0, 1.0))
        elevator = float(np.clip(elevator, -1.0, 0.60))
        aileron = float(np.clip(aileron, -1.0, 1.0))

        return np.array([aileron, elevator, rudder, throttle], dtype=np.float32)
