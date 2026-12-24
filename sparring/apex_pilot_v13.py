# -*- coding: utf-8 -*-
"""ApexPilotV13：陪練對手 Apex 第 13 版。
開發 Challenger 期間只當黑箱對打，未讀原始碼。"""

import math
import numpy as np

EARTH_RADIUS_FT = 6378137.0 / 0.3048
GRAVITY_FPS2 = 32.174
DT = 1.0 / 60.0
GUN_MAX_FT = 3000.0
CRASH_ALT_FT = 50.0 / 0.3048
KTS_PER_FPS = 1.0 / 1.68781


def _angle_between(a, b):
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b)))


def _unit(v, fallback=None):
    norm = float(np.linalg.norm(v))
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0]) if fallback is None else fallback
    return v / norm


def _density_ratio(alt_ft):
    return max(0.05, 1.0 - 6.875e-6 * alt_ft) ** 4.256


class ApexPilotV13:
    """ApexPilotV13：見檔頭說明。"""

    DEFAULTS = {
        # 控制層
        "k_ang": 3.25,
        "w_max_deg": 32.0,
        "k_los_ff": 0.95,
        "k_phi": 1.85,
        "p_max_deg": 78.0,
        "k_p": 0.012,
        "ail_per_dps": 1.0 / 134.0,
        "n_limit": 8.35,
        "k_n": 0.115,
        "k_n_i": 0.185,
        "k_q": 0.635,
        "init_trim": -0.073,

        # 戰術層
        "target_mach": 0.800,
        "bleed_mach": 0.835,
        "fight_alt_ft": 9500.0,
        "hard_deck_ft": 700.0,
        "lead_max_s": 0.50,
        "track_off_deg": 12.0,
        "defend_range_ft": 3600.0,
        "defend_ta_deg": 6.0,
        "rear_ta_deg": 16.0,
        "run_range_ft": 2550.0,
        "run_closure": 25.0,
        "run_dive": 0.116,
        "run_level_ft": 3900.0,
        "break_mach": 0.825,
        "break_plane_deg": -15.5,
        "stick_ta_deg": 30.0,
        "stick_ft": 3700.0,
        "tail_max_ft": 5600.0,

        # 二階精細指向增益 (對頭 vs 追擊模式自適應切換)
        "merge_ki": 90.0,
        "merge_kii": 110.0,
        "merge_k": 36.0,
        "merge_kq": 3.2,
        "merge_cap": 2.328,
        "merge_deg": 2.2,
        "merge_thr": 0.7546,
        "merge_lift_ft": 324.8,

        "fine_ki": 24.0,
        "fine_kii": 0.0,
        "fine_k": 10.6,
        "fine_kq": 1.91,
        "fine_cap": 1.5,
        "fine_deg": 2.75,

        # 脫離與反脫離
        "dis_ft": 3200.0,
        "dis_kcas": 260.0,
        "dis_ta_deg": 100.0,
        "dis_eta_deg": 50.0,
        "ext_ft": 14000.0,
        "vmax_kcas": 650.0,
    }

    def __init__(self, **params):
        self.p = {**self.DEFAULTS, **params}
        self.reset()

    def reset(self):
        self.prev_enemy_vel = None
        self.enemy_acc = np.zeros(3)
        self.elev_integ = self.p["init_trim"]
        self.trim_rate = 0.0
        self.merge_frames = 0
        self.merge_v0 = 0.0
        self.break_side = 0.0
        self.extending = False
        self.lock_dis = False
        self.frames = 0
        self.prev_g = 0.0
        self.g_rate = 0.0
        self.mode = "init"

    def _perceive(self, obs):
        s = {}
        lat0 = math.radians(obs[0])
        dn = math.radians(obs[20] - obs[0]) * EARTH_RADIUS_FT
        de = math.radians(obs[21] - obs[1]) * EARTH_RADIUS_FT * math.cos(lat0)
        dd = -(obs[22] - obs[2])
        r = np.array([dn, de, dd])
        rng = max(float(np.linalg.norm(r)), 1.0)
        u_los = r / rng

        phi, theta, psi = map(math.radians, (obs[3], obs[4], obs[5]))
        cphi, sphi = math.cos(phi), math.sin(phi)
        cth, sth = math.cos(theta), math.sin(theta)
        cpsi, spsi = math.cos(psi), math.sin(psi)
        nose = np.array([cth * cpsi, cth * spsi, -sth])
        right = np.array([
            sphi * sth * cpsi - cphi * spsi,
            sphi * sth * spsi + cphi * cpsi,
            sphi * cth,
        ])
        down = np.array([
            cphi * sth * cpsi + sphi * spsi,
            cphi * sth * spsi - sphi * cpsi,
            cphi * cth,
        ])

        v_own = np.array([obs[6], obs[7], obs[8]], dtype=np.float64)
        v_enemy = np.array([obs[23], obs[24], obs[25]], dtype=np.float64)
        speed_enemy = max(float(np.linalg.norm(v_enemy)), 1.0)

        # 敵機加速度反推
        if self.prev_enemy_vel is not None:
            raw_acc = (v_enemy - self.prev_enemy_vel) / DT
            self.enemy_acc += 0.08 * (raw_acc - self.enemy_acc)
        self.prev_enemy_vel = v_enemy.copy()

        specific = self.enemy_acc - np.array([0.0, 0.0, GRAVITY_FPS2])
        v_hat = v_enemy / speed_enemy
        lift = specific - float(np.dot(specific, v_hat)) * v_hat
        lift_mag = float(np.linalg.norm(lift))
        n_enemy = lift_mag / GRAVITY_FPS2
        enemy_vc_kts = speed_enemy * KTS_PER_FPS * math.sqrt(_density_ratio(obs[22]))
        alpha_e = min(math.radians(21.0), math.radians(1.0 + 4.5e5 * n_enemy / max(enemy_vc_kts, 120.0) ** 2))
        lift_hat = lift / lift_mag if lift_mag > 1e-3 else -np.array([0.0, 0.0, 1.0])
        enemy_nose = _unit(v_hat + math.tan(alpha_e) * lift_hat, v_hat)

        v_rel = v_enemy - v_own
        closure = -float(np.dot(r, v_rel)) / rng
        los_rate = np.cross(r, v_rel) / (rng * rng)

        s.update(
            r=r,
            rng=rng,
            u_los=u_los,
            nose=nose,
            right=right,
            down=down,
            v_own=v_own,
            v_enemy=v_enemy,
            speed=max(float(np.linalg.norm(v_own)), 1.0),
            speed_enemy=speed_enemy,
            v_hat_enemy=v_hat,
            enemy_nose=enemy_nose,
            n_enemy=n_enemy,
            closure=closure,
            los_rate=los_rate,
            ta=_angle_between(nose, u_los),
            enemy_ta=_angle_between(enemy_nose, -u_los),
            aa=_angle_between(-u_los, -enemy_nose),
            alt=float(obs[2]),
            vd=float(obs[8]),
            kcas=float(obs[12]) * KTS_PER_FPS,
            mach=float(obs[13]) / (1116.5 * math.sqrt(max(1.0 - 6.875e-6 * float(obs[2]), 0.7519))),
            p=float(obs[9]),
            q=float(obs[10]),
            g_now=-float(obs[14]),
            phi=phi,
        )
        return s

    def _deck_override(self, s):
        v = s["speed"]
        sink = max(s["vd"], 0.0)
        sin_gamma = min(sink / v, 1.0)
        cos_gamma = math.sqrt(max(1.0 - sin_gamma * sin_gamma, 0.0))
        pull_n = max(min(s["kcas"] / 75.0, 7.0), 2.0)
        pitch_rate = math.radians(10.0) * min((600.0 / max(s["kcas"], 1.0)) ** 3, 1.0)
        radius = max(v * v / (GRAVITY_FPS2 * (pull_n - 1.0)), v / pitch_rate)
        recover_loss = radius * (1.0 - cos_gamma)
        roll_time = abs(s["phi"]) / math.radians(60.0)
        need = CRASH_ALT_FT + self.p["hard_deck_ft"] + recover_loss + sink * (roll_time + 0.5)
        if s["alt"] < need:
            up = _unit(np.array([s["v_own"][0], s["v_own"][1], 0.0])) * 0.8 + np.array([0.0, 0.0, -0.6])
            return _unit(up)
        return None

    def _lead_point(self, s, t_lead):
        acc = np.clip(self.enemy_acc, -120.0, 120.0)
        return s["r"] + s["v_enemy"] * t_lead + 0.5 * acc * t_lead * abs(t_lead)

    def _defend(self, s):
        p = self.p
        flat = _unit(np.array([s["v_own"][0], s["v_own"][1], 0.0]), s["nose"])
        lateral = np.array([-flat[1], flat[0], 0.0])

        if self.break_side == 0.0:
            low = s["alt"] < p["run_level_ft"] + 300.0
            ready = s["mach"] >= p["break_mach"] and low and (s["rng"] >= p["ext_ft"] or s["closure"] > -5.0)
            # 在 3000 ft 被咬尾：先直線全推力小角度俯衝卸載加速，嚴禁盲目轉彎掉速。
            if s["rng"] > p["run_range_ft"] and not ready and s["closure"] < p["run_closure"]:
                self.mode = "run"
                self.extending = True
                dive = 0.0 if s["alt"] < p["run_level_ft"] else p["run_dive"]
                aim = _unit(flat + dive * np.array([0.0, 0.0, 1.0]))
                return dict(aim=aim, ff=0.0, throttle=1.0, n_max=p["n_limit"] if low else 1.0)
            bias = float(np.dot(lateral, s["u_los"]))
            self.break_side = (1.0 if bias > 0.0 else -1.0) if abs(bias) > 0.02 else (1.0 if s["phi"] >= 0.0 else -1.0)

        self.mode = "defend"
        self.extending = False
        slow = float(np.clip((400.0 - s["kcas"]) / 120.0, 0.0, 1.0))
        plane = math.radians(p["break_plane_deg"] + slow * (40.0 - p["break_plane_deg"]))
        lift = lateral * self.break_side * math.cos(plane) + np.array([0.0, 0.0, math.sin(plane)])
        aim = _unit(s["nose"] + 0.8 * lift)

        # 控速在最大轉彎角點 Mach (0.80~0.83)
        over = s["mach"] - p["bleed_mach"]
        throttle = float(np.clip(1.0 - over * 15.0, 0.0, 1.0))
        return dict(aim=aim, ff=0.0, throttle=throttle, n_max=p["n_limit"])

    def _extend(self, s):
        p = self.p
        self.mode = "extend"
        away = _unit(np.array([-s["u_los"][0], -s["u_los"][1], 0.0]), s["nose"])
        dive = 0.0 if s["alt"] < p["run_level_ft"] or s["kcas"] > p["vmax_kcas"] - 100.0 else p["run_dive"]
        return dict(aim=_unit(away + dive * np.array([0.0, 0.0, 1.0])), ff=0.0, throttle=1.0, n_max=p["n_limit"])

    def _decide(self, s):
        p = self.p
        rng = s["rng"]
        ta = s["ta"]
        enemy_ta = s["enemy_ta"]
        closure = s["closure"]
        track_off = math.radians(p["track_off_deg"])
        defend_ta = math.radians(p["defend_ta_deg"])

        throttle = 1.0
        # 目標拉開或正在追擊時保持全推力
        tail_chase = s["aa"] < math.radians(65.0) and rng > 2400.0 and closure < max(250.0, (rng - 2400.0) * 0.15)
        chased = ta > math.radians(100.0) and enemy_ta < math.radians(40.0) and rng < 9000.0
        chasing = tail_chase or chased or (rng > 4500.0 and closure < 120.0)

        if s["mach"] > p["target_mach"] and not chasing:
            throttle = max(0.0, 1.0 - (s["mach"] - p["target_mach"]) * 12.0)

        deck = self._deck_override(s)
        if deck is not None:
            self.mode = "deck"
            self.merge_frames = 0
            return dict(aim=deck, ff=0.0, throttle=1.0, n_max=p["n_limit"], recover=True)

        head_on = ta < math.radians(25.0) and enemy_ta < math.radians(25.0) and closure > 280.0

        # 被黏住脫離重設
        if self.lock_dis and (ta < math.radians(60.0) or rng < p["dis_ft"]):
            self.lock_dis = False
        stuck = ta > math.radians(p["dis_ta_deg"]) and enemy_ta < math.radians(p["dis_eta_deg"])
        gaining = s["mach"] < p["break_mach"] or closure < -5.0
        if p["dis_ft"] > 0.0 and not self.lock_dis and stuck and gaining and s["kcas"] > p["dis_kcas"]:
            if not self.extending and rng > p["dis_ft"]:
                self.extending = True
            if self.extending:
                if rng < p["ext_ft"] and rng > GUN_MAX_FT and closure < p["run_closure"]:
                    return self._extend(s)
                if rng >= p["ext_ft"]:
                    self.lock_dis = True
                self.extending = False

        # 1. 對頭交會 (Head-on Merge)：二階雙積分鎖定純視線
        if head_on and rng < 10000.0:
            self.mode = "merge"
            aim = s["u_los"]
            if rng < p["merge_lift_ft"]:
                # 500ft 內機砲已無效，最後 325ft 拉起錯開避免撞機
                aim = _unit(aim - 0.15 * s["down"])
            
            # 開局前 15s 等高對頭啟用二階雙積分最高增益
            hi = self.frames < 15.0 * 60.0 and abs(float(s["r"][2])) < 800.0
            gains = (
                (p["merge_ki"], p["merge_kii"], p["merge_k"], p["merge_kq"], p["merge_cap"], p["merge_deg"])
                if hi
                else (p["fine_ki"], 0.0, p["fine_k"], p["fine_kq"], p["fine_cap"], p["fine_deg"])
            )
            thr = p["merge_thr"] if (hi and rng < GUN_MAX_FT * 1.15) else throttle
            return dict(aim=aim, ff=1.0, throttle=thr, n_max=p["n_limit"], fine=True, ki=gains)

        self.merge_frames = 0

        # 2. 被咬防禦
        rear_threat = ta > math.radians(120.0) and enemy_ta < math.radians(p["rear_ta_deg"])
        in_range = rng < p["defend_range_ft"] and ta > math.radians(25.0) and (enemy_ta < defend_ta or rear_threat)
        sticky = (
            self.break_side != 0.0
            and ta > math.radians(60.0)
            and enemy_ta < math.radians(p["stick_ta_deg"])
            and rng < p["stick_ft"]
        )
        keep_run = self.extending and rng < p["ext_ft"] and ta > math.radians(100.0) and closure < p["run_closure"]
        if in_range or (rear_threat and rng < p["tail_max_ft"]) or sticky or keep_run:
            return self._defend(s)
        self.break_side = 0.0
        self.extending = False

        # 3. 開火段：純幾何視線指向 (Pure Pursuit Gun Lock)，吃滿每一幀分數。
        if ta < track_off and rng < GUN_MAX_FT * 1.6:
            self.mode = "gun"
            thr = throttle
            if s["aa"] < math.radians(60.0) and closure > 160.0 and rng < 2200.0:
                thr = max(0.35, 1.0 - closure / 480.0)
            gains = (p["fine_ki"], 0.0, p["fine_k"], p["fine_kq"], p["fine_cap"], p["fine_deg"])
            return dict(aim=s["u_los"], ff=p["k_los_ff"], throttle=thr, n_max=p["n_limit"], fine=True, ki=gains)

        # 4. 中遠距前置追擊 / 纏鬥
        t_go = rng / max(closure, 200.0) if closure > 0.0 else rng / 400.0
        t_lead = min(t_go, p["lead_max_s"])
        aim = _unit(self._lead_point(s, t_lead), s["u_los"])

        # 位能優勢保持 (High Yo-Yo & Energy Maintenance)
        if s["alt"] > p["fight_alt_ft"] and s["aa"] > math.radians(60.0) and rng > 4000.0:
            excess = min((s["alt"] - p["fight_alt_ft"]) / 4000.0, 1.0)
            slow = max(min((0.75 - s["mach"]) / 0.3, 1.0), 0.1)
            bias = excess * slow
            if bias > 0.05:
                aim = _unit(aim + np.array([0.0, 0.0, math.tan(math.radians(18.0)) * bias]))

        # 低速禁止抬頭：245 KCAS 以下禁止機鼻仰角高於地平線，避免垂直爬升失速白送位置分。
        if s["kcas"] < 245.0 and aim[2] < 0.05:
            aim = _unit(np.array([aim[0], aim[1], 0.05]), s["nose"])

        n_max = p["n_limit"]
        if s["kcas"] < 218.0 and s["enemy_ta"] > math.radians(30.0):
            n_avail = (s["kcas"] / 177.0) ** 2
            n_max = min(n_max, max(0.8, n_avail * 0.65))

        return dict(aim=aim, ff=0.0, throttle=throttle, n_max=n_max)

    def _turn_plane(self, s, aim):
        nose = s["nose"]
        orth = aim - float(np.dot(aim, nose)) * nose
        slow = max(min((0.55 - s["mach"]) / 0.2, 1.0), 0.0)
        if slow > 0.0:
            heading = _unit(np.array([nose[0], nose[1], 0.0]), s["right"])
            lateral = np.array([-heading[1], heading[0], 0.0])
            bias = float(np.dot(lateral, s["u_los"]))
            side = 1.0 if bias > 0.0 else -1.0
            flat_turn = lateral * side + np.array([0.0, 0.0, 0.35])
            orth = orth * (1.0 - slow) + _unit(flat_turn) * slow
            orth = orth - float(np.dot(orth, nose)) * nose
        orth = _unit(orth, s["right"])
        step = math.radians(60.0)
        return _unit(nose * math.cos(step) + orth * math.sin(step))

    def _fly(self, s, plan):
        p = self.p
        nose, right, down = s["nose"], s["right"], s["down"]
        aim = plan["aim"]
        if _angle_between(nose, aim) > math.radians(60.0) and not plan.get("recover", False):
            aim = self._turn_plane(s, aim)

        # 指向誤差
        axis = np.cross(nose, aim)
        sin_off = float(np.linalg.norm(axis))
        off = math.atan2(sin_off, float(np.dot(nose, aim)))
        axis_hat = axis / sin_off if sin_off > 1e-7 else np.zeros(3)
        w_cmd = axis_hat * min(p["k_ang"] * off, math.radians(p["w_max_deg"])) + plan["ff"] * s["los_rate"]

        # 升力向量分解 (Lift Vector Allocation)
        a_cmd = s["speed"] * np.cross(w_cmd, nose)
        a_lift = a_cmd - np.array([0.0, 0.0, GRAVITY_FPS2])
        a_up = -float(np.dot(a_lift, down))
        a_side = float(np.dot(a_lift, right))

        # 【核心修正】：向下俯衝與負 G 卸載控制，消滅誤拉 8G 缺陷。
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

        # 精細指向閉迴路
        gains = plan.get("ki")
        fine_deg_limit = gains[5] if gains else p["fine_deg"]
        if plan.get("fine", False) and off < math.radians(fine_deg_limit):
            err_up = -math.atan2(float(np.dot(aim, down)), float(np.dot(aim, nose)))
            q_ff = plan["ff"] * float(np.dot(s["los_rate"], right))
            ki, kii, k, kq, cap = gains[:5] if gains else (p["fine_ki"], 0.0, p["fine_k"], p["fine_kq"], p["fine_cap"])
            self.trim_rate = float(np.clip(self.trim_rate + kii * sched * err_up * DT, -0.5, 0.5)) if kii else 0.0
            self.elev_integ = float(np.clip(self.elev_integ + (ki * sched * err_up + self.trim_rate) * DT, -0.6, 1.0))
            elevator = -(self.elev_integ + min(sched, cap) * k * err_up) + kq * (s["q"] - q_ff)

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

    def step(self, obs):
        self.frames += 1
        s = self._perceive(obs)
        plan = self._decide(s)
        return self._fly(s, plan)

    def get_action(self, obs):
        return self.step(obs)
