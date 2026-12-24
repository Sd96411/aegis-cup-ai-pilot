# -*- coding: utf-8 -*-
"""
ChallengerPilotV18 —— 2026 神盾盃紅軍挑戰者（純 numpy，無模型檔）。

戰術依據是對本地 JSBSim F-16 實測的包線，而不是真實 F-16 的經驗值：
  * 瞬時轉彎率峰值在 Mach 0.75~0.85 且越低空越高（1500ft 17 deg/s，14000ft 13 deg/s）；
    過 Mach 0.9 攻角掉到 8 deg，轉彎率反降 → 速度管理用 Mach，戰鬥往低空帶。
  * 持續盤旋約 10 deg/s（400~480 KCAS）；開局實際僅約 234 KCAS，要先換能量。
  * 攻角上限約 20 deg、負 G 能力弱、低速滾轉率約 70 deg/s → 大角度「先滾再拉」；
    小於 15 度的下壓需求不翻機，改卸載 + 小坡度。
  * 方向舵幾乎無效（滿舵 < 1 deg 側滑）→ 只用於機鼻誤差 5 度內的微調。
  * 機砲判定只看「機鼻 vs 視線」，沒有彈道前置 → 開火段用純指向，而非前置追蹤。
  * T_att 可累積 → 對頭交會也要吃滿，每次交會都算數。
  * 雙方都純指向時對頭必撞，勝負看撞機當下的分數。對手也在指向我時，AA≈180 使 aa_norm=0、有效幀又相同，
    分差只剩 Σ(敵 TA - 我 TA)·df/90，所以全程不偏置、比指向精度（見 v3）。
    這只適用等高對稱對頭；不等高時有效幀不相等。開局 3000 ft 就在射程內，對不閃的目標來不及錯開，會撞機。
    對頭段敵機加速度低時，射程外把機鼻偏上錯開航跡（對不閃的目標純指向只會撞上去）。這是粗略啟發式：
    低油門的真實對手會被誤判，高油門的直飛靶機判不出來，所以射程內一律不偏置，誤判時不丟有效幀。

v2 新增（對 HybridApexPilot 黑箱實測得來）：
  * 1G 失速約 177 KCAS、可用 G ≈ (KCAS/177)² → 低能量時卸載、機鼻下壓換速度，不掛在攻角極限上爬升。
  * 被咬時留在 3000 ft 外就一幀都不會被打 → 不收油直線跑到低空再破轉（run_range_ft 設在射程內，
    開局 3000 ft 貼尾才能先跑）。
  * 跨音速陷阱：過 Mach 0.9 俯仰率只剩 10 deg/s。破轉中收油回角點，轉進滿油追兵的內側翻盤。
  * 500 ft 內機砲無效 → 對頭最後拉起延到 500 ft 內，有效幀不損失。

v3 新增（對 ApexPilotV10 黑箱實測得來）：
  * 精細指向：機鼻誤差小時俯仰直接閉迴路。配平隨加速持續漂移，積分增益不夠就有約 0.1~0.2 度俯仰誤差。
    fine_ki 與 fine_k、fine_kq、開局配平的組合讓等高對頭六場由全輸變全勝，優勢只有不到 0.5 分，換對手要重新驗證。
    低速時比例項增益封頂，否則迴路一受擾動就進入升降舵 ±1 的極限環。
  * 高 Yo-Yo：快衝過頭時收油、機鼻放到對方後上方，把速度差換成高度。最終版消融看不出勝率差異。
  * 追擊時不被 target_mach 收油（chase_mach 現值實質無上限），遠距接近率隨距離放寬。
  * 低空改出先卸載滾正：倒飛拉滿桿時滾轉率只剩約 20 deg/s，會滾不正直接撞地。
  * 已在敵機後半球就不為換能量壓機鼻（offense_ft）；否則連直飛靶機都打不到。
  * 補能量的 G 下限低於高空低速的可用 G，避免桿拉死掛在攻角極限上一路爬升。
實測淘汰：對頭 600~800 ft 升降舵微動、大離軸提早 0.5 秒滾轉，兩者對 V10 都沒有可量測的效果，未納入。

v4 新增（對 ApexPilotV11 黑箱實測得來）：
  * 被黏住就脫離：V11 過 Mach 0.8 開始收油，脫離中穩在 Mach 0.82~0.85（油門約 0.5），全油門直線跑拉得到 14000 ft，
    到了再高能量回頭。14000 ft 內位置分權重多為 0.5~1.0，跑一趟有位置分代價，但淨賺：
    消融 100 場 v4 60、無脫離 38、v3 30。對 Ace、v3 沒看到傷害，也不顯著。
    低空已到破轉速度卻拉不開距離時不跑，照舊破轉；高空仍會繼續下滑跑。
  * 開局等高對頭用高增益 + 第二級積分追配平漂移，消掉 1.5~4 秒的穩態誤差。領先只有約 0.04~0.1 分。
    高增益只用在開局等高且對手非被動：拿到一般交會會不穩（同種子 160 場勝場 81 掉到 67，且墜毀增加）。
  * 速度上限：850 KCAS 時俯仰率只剩約 4 deg/s，改出半徑要隨速度放大，否則俯衝改不出來。
實測淘汰：對頭 1000~1500 ft 切出（270 KCAS 可用 G 約 2.3，拉不開 15 m，V11 又追指向，照撞且少 10~40 幀）；
  2000 ft 以上切出（少 60 幀以上，之後常被補滿 180 幀）；落後時最近接近點避撞（撞機敗只是換成位置分敗）；
  領先就跑（差異不顯著）；提高補能量門檻救 Beam（只增加墜毀）。

v5（對 ApexPilotV12 黑箱實測）：脫離距離由 14000 ft 放長到 25000 ft。回頭太近會在對手有效範圍內轉身：
  同種子 160 場 6000 ft 52 勝、8000 ft 60、14000 ft 92、25000 ft 100。
實測淘汰：脫離收縮到 6000~8000 ft；轉彎時把速度維持在 300~350 KCAS 以上（101 勝掉到 84~90，位置分敗增加）。

v6（對 ApexPilotV13 黑箱實測）：V13 複製了對頭雙積分增益，開局等高對頭增益重新搜尋（領先約 0.03 分，參數多頂搜尋邊界）。
實測淘汰：合併切換門檻放寬、精細範圍與增益、動態交會全油門、不減 G，對 V13 都在雜訊內。
V13 不再收油，脫離距離 8000~35000 ft 差異消失；輸局 60% 有效幀來自動態互咬，尚未解決。

v7（對 ApexPilotV14 黑箱實測）：對頭增益再次重搜，領先只剩約 0.01 分，參數全頂搜尋邊界，雙方都逼近指向精度極限。
對 V13 跑 3 代 ES 的戰術參數換到 V14 全在雜訊內，未採用。

v8（對 ApexPilotV15 黑箱實測）：對頭增益第三次重搜（放寬邊界，自家搜尋）。HO6k/9k 翻回，領先僅約 0.003 分；HO3k 仍差 0.027 分。
實測淘汰（開發 80 場，基準 30~31）：大角度轉彎下切保速 7~20、完全關脫離 25、脫離 6000 ft 27、挨打 G 突變閃避 26~29，敵有效幀都沒降。

v9（主辦方實測開局：同高度、340 KCAS、反向並肩、敵在左 90 度）：雙方對稱螺旋下降到低空，誰先觸發地形保護誰破對稱挨打。
地形裕度 684 ft → 100 ft，官方開局對 V16 由 1/40 升到 37/40。

已知限制：對頭勝負靠不到 0.02 分的指向精度，對手再調增益就會翻盤。動態互咬仍輸（全新種子約 40%）。

DEFAULTS 內的戰術參數由 ES 搜尋後手調，訓練對手是 ApexPilotV10、AcePilot、v2（皆黑箱），
v4 新增參數對 ApexPilotV11 調整；換對手或環境要重新驗證。

三層結構：
  _perceive  量測 + 敵機狀態估計（由速度微分反推升力向量與敵機鼻向）
  _decide    戰術層：輸出「機鼻要指哪、油門多少、要多積極」
  _fly       控制層：把指向需求換成升力向量，再換成滾轉 + 法向 G 指令
"""

import math

import numpy as np

EARTH_RADIUS_FT = 6378137.0 / 0.3048
GRAVITY_FPS2 = 32.174
DT = 1.0 / 60.0
GUN_MAX_FT = 3000.0
CRASH_ALT_FT = 50.0 / 0.3048
KTS_PER_FPS = 1.0 / 1.68781


def _angle_between(a, b):
    """兩個單位向量的夾角 (rad)，小角度比 acos 準。"""
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b)))


def _unit(v, fallback=None):
    norm = float(np.linalg.norm(v))
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0]) if fallback is None else fallback
    return v / norm


def _density_ratio(alt_ft):
    return max(0.05, 1.0 - 6.875e-6 * alt_ft) ** 4.256


class ChallengerPilotV22:
    """能量壓制 + 精準指向 + 反推敵鼻向的 3-9 線獵手。"""

    DEFAULTS = {
        # 控制層
        "k_ang": 3.22379,            # 指向誤差 → 角速度 (1/s)
        "w_max_deg": 30.0,       # 指向角速度上限 (deg/s)
        "k_los_ff": 0.926,         # 視線角速率前饋比例
        "k_phi": 1.8122,            # 滾轉角誤差 → 滾轉率 (1/s)
        "p_max_deg": 75.0,       # 滾轉率指令上限 (deg/s)
        "k_p": 0.012,            # 滾轉率誤差 → 副翼 (per deg/s)
        "ail_per_dps": 1.0 / 134.0,
        "n_limit": 8.3,          # 法向 G 指令上限（9G 以下留餘裕）
        "k_n": 0.11564,             # 法向 G 比例
        "k_n_i": 0.18488,           # 法向 G 積分 (1/s)
        "k_q": 0.63539,             # 俯仰阻尼 (per rad/s)
        # 戰術層
        "lead_max_s": 0.5,       # 前置追蹤最長預測時間
        "lag_range_ft": 3490.83196,  # 小於此距離且快衝過頭時改落後追蹤
        "track_off_deg": 12.0208,   # 小於此機鼻誤差進入純指向
        "merge_lift_ft": 324.81382,    # >0：交會最後這段距離拉起錯開（0 = 咬到底）
        "merge_bias_in_deg": 0.0,   # 判定為被動時射程內機鼻偏上量：判定會誤觸，非 0 會白丟有效幀
        "merge_bias_out_deg": 3.0,  # 被動目標：射程外機鼻偏上量（先把航跡墊高）
        "rear_ta_deg": 15.81743,     # 後半球時放寬被瞄準判定
        "merge_thr": 0.2,        # 對頭段油門（低閉合率 = 多幾幀有效射擊）
        "defend_range_ft": 3622.78208,
        "defend_ta_deg": 5.40434,    # 估計敵鼻向落在此角內視為被瞄準
        "hard_deck_ft": 100.0,   # 地形防護裕度
        "target_mach": 0.79614,     # 超過此 Mach 轉彎率反降，收油
        "fight_alt_ft": 9800.2431,  # 想把纏鬥帶到的高度
        "dive_deg": 22.26412,        # 換能量時機鼻下壓上限
        "offense_ft": 8000.0,  # 在敵機後半球且小於此距離時，不為換能量壓機鼻
        "sustain_n_per_kcas": 0.0158,  # 遠距接敵不燒能量的 G 上限
        "run_range_ft": 2598.94508,  # 被咬時大於此距離且對方追不上 → 直接跑（刻意設在射程內）
        "run_closure": 25.69529,
        "brake_range_ft": 1844.44622,  # 被咬且小於此距離：收油猛拉，逼他衝過頭
        "min_kcas": 244.60965,       # 低於此速度禁止抬頭
        "slow_mach": 0.55455,       # 低於此 Mach 大角度轉向改走水平偏下的斜面
        # 能量管理（v2）
        "energy_kcas": 217.4747,      # 低於此速度且沒有射擊機會：優先補能量
        "energy_dive_deg": 11.41376,    # 補能量時航跡下壓角（隨速度缺口比例縮放，此為上限）
        "energy_n_frac": 0.33726,     # 速度缺口滿額時 G 上限 = 此比例 × 當前可用 G（不低於 energy_n_floor）
        "energy_n_floor": 0.8,  # 補能量時的 G 下限；高空低速可用 G 不到 1，下限太高會把桿拉死掛在攻角極限
        "energy_min_alt_ft": 6159.53092,  # 低於此高度不再靠俯衝補能量
        "energy_clear_ft": 3325.88982, # 敵機鼻向對著我且小於此距離時，保命優先於補能量
        # 被咬破解（v2）
        "break_mach": 0.82803,        # 到達 run_level_ft 附近且達此 Mach 才破轉；高空跑時不受此限
        "break_plane_deg": -15.61861,   # 破轉平面下傾角（0 = 水平，負 = 上仰）
        "init_trim": -0.0035,          # 開局 G 迴路積分預填（負 = 略推桿）；封頂前 -0.21 以下對頭會掉進極限環
        "stick_ta_deg": 30.8172,      # 追兵鼻向在此角內才維持破轉
        "stick_ft": 3697.67693,        # 距離小於此才維持破轉
        "tail_max_ft": 5659.00522,     # 敵機貼在 6 點鐘且小於此距離都算被咬
        # v3
        "fine_deg": 2.794,           # 機鼻誤差小於此進入精細指向（俯仰直接閉迴路，繞過 G 迴路）
        "fine_k": 10.613,             # 精細指向 俯仰誤差 → 俯仰率 (1/s)
        "fine_kq": 1.911,            # 精細指向 俯仰率誤差 → 升降舵
        "fine_ki": 24.0,            # 精細指向 積分 (1/s)
        "passive_wait_s": 1.0,  # 對頭觀察多久才判定對手被動
        "passive_accel": 10.0,  # 對頭段敵機平均加速度低於此值 (ft/s²) 視為被動（啟發式，會誤判）
        "unload_phi_deg": 119.21249,  # 低空改出時坡度差大於此值先卸載滾正
        "merge_bias_range_ft": 3100.0,  # 小於此距離停止墊高，進射程前回到判定錐
        "chase_mach": 1.39247,        # 追擊收油門檻；現值高於實測最高 Mach，等於不設限
        "over_closure": 305.64388,     # 閉合率超過此值視為要衝過頭
        "over_range_ft": 2869.72562,   # 小於此距離才判定衝過頭
        "yoyo": 0.28228,              # 衝過頭時機鼻往上的比例（高 Yo-Yo，把速度差換成高度）
        "defend_slow_plane_deg": 40.73813,  # 破轉時能量低要改走的下傾平面
        "bleed_mach": 0.86153,        # 破轉中收油到此 Mach（ES 值，略高於轉彎率峰值 0.75~0.85）
        "run_dive": 0.11614,          # 直線跑時的下壓斜率
        "run_level_ft": 3938.7811,    # 跑到此高度改平
        # v4
        "merge_ki": 591.4817,  # 開局等高對頭：精細積分
        "merge_kii": 1350.2773,  # 對頭第二級積分：追配平漂移（斜坡擾動）
        "dis_ft": 3200.0,   # 被黏住時，距離大於此才脫離（完全關閉要連 ext_ft 一起設 0）
        "dis_kcas": 260.0,  # 速度高於此才脫離
        "dis_ta_deg": 100.0,  # 我的機鼻偏離敵機超過此角才算被黏住
        "dis_eta_deg": 50.0,  # 敵鼻向在此角內才算被黏住
        "merge_deg": 1.9186,  # 對頭精細指向範圍
        "hi_s": 15.0,       # 高增益只用在開局此秒數內的等高對頭
        "hi_dalt_ft": 800.0,
        "merge_ta_deg": 25.0,  # 敵已對頭時，我方離軸角小於此就提早改純指向（假說 D 首交會點射：先對準再進射程）
        "push_deg": 15.0,  # 機鼻要往下時，誤差小於此才用推桿（負 G 上限 -1），否則滾轉反拉（假說 G：交會時我在敵上方 600 ft，推桿指不下去）
        "sl_kcas": 0.0,  # >0：lead 段速度低於此就把指向往下壓（0 = 關）
        "sl_deg": 10.0,
        "sl_alt_ft": 2000.0,  # 低於此高度不下切
        "sl_dalt_ft": 1e9,  # 敵機高於我超過此值就不下切（Ace 打垂直：往下切＝把高度優勢送給在上方的敵機）
        "sl_ta_deg": 0.0,  # 我方離軸角大於此才下切（正在輸角度；機鼻已對著敵時不壓）
        "sl_eta_deg": 180.0,  # 只在敵機鼻向離我小於此角度（被瞄準）時下切；180 = 一律
        "lt_ft": 0.0,  # >0：交會中距離小於此且我方離軸角 > lt_ta_deg 就提前轉向（0 = 關）
        "lt_ta_deg": 4.0,
        "jk_deg": 0.0,  # >0：交會中我方離軸角大於此且敵已對準（<3°）就閃離他的瞄準線（0 = 關）
        "jk_rng_ft": 4000.0,
        "rud_deg": 5.0,  # 方向舵介入的指向誤差上限
        "rud_k": 0.5,  # 方向舵每度誤差的舵量  # 高度差小於此才算等高
        "lo_ki": 60.0,      # 其他對頭交會用的增益：高增益在非對稱交會不穩
        "lo_kii": 30.0,
        "lo_k": 10.613,
        "lo_kq": 1.911,
        "lo_cap": 1.5,
        "lo_deg": 2.794,
        "lo_thr": 0.783,  # 其他對頭交會的油門
        "merge_k": 14.4638,   # 開局等高對頭：俯仰誤差 → 俯仰率
        "merge_kq": 7.3297,      # 開局等高對頭：俯仰率誤差 → 升降舵
        "merge_cap": 1.3794,   # 開局等高對頭：比例項增益排程上限
        "vmax_kcas": 650.0,  # 超過此速度收油；再快俯仰率掉到約 4 deg/s，改不出來
        "ext_ft": 25000.0,     # 被咬直線跑到此距離才回頭（0 = 舊行為）
        # v9 破對稱 MVP（官方開局雙方對稱螺旋，250 秒 0 有效幀）
        "open_s": 0.0,      # 開局機動秒數（0 = 關閉）
        "open_mode": 0,     # 0 反向轉（遠離敵機）、1 拉高、2 下切、3 朝敵機轉
        "deck_look_s": 0.5,  # 地形防護：下沉率前瞻秒數
        "coll_rng_ft": 0.0,  # 假說 E：距離小於此且接近中就錯開避撞（0 = 關）
        "ext_floor_ft": 0.0, # 直線脫離低於此高度改微爬（0 = 關）
        "ext_climb": 0.1,     # 微爬斜率（tan）
        "deck_look_v": 0.0, # 450 KCAS 以上每多 100 KCAS 加的前瞻秒數（只在高速時保守；Ace 低速纏鬥不受影響）
        "deck_hold_kcas": 0.0,  # deck_hold 只在高於此速度時生效（高速俯衝改出半徑大；低速纏鬥不撐）
        "deck_hold": 0,    # 1 = 地形防護觸發後撐到轉為爬升才放手（防拉起/俯衝來回切）
        "auto_open": 1,      # V16 預設開；1 = 第一幀依開局幾何自動選參數組（OFFICIAL / LEGACY）
        "floor_look_s": 0.0,  # floor 加下沉率前瞻：高度 < floor_ft + 沉率×此秒數 就不准往下指（高速俯衝追擊提早收）
        "nz_k": 0.0,  # 假說 Z：G 指令上限 = max(nz_floor, KCAS×nz_k)（0 = 關）
        "nz_floor": 3.0,
        "nz_modes": ("lead", "merge"),
        "tp_kcas": 0.0,  # tp_floor 只在高於此速度時生效（高速改出半徑大；低速低空纏鬥要能往下轉）
        "tp_floor_ft": 0.0,  # 低於此高度（含 floor_look_s 沉率前瞻）大角度轉向面不准往下（0 = 關）
        "floor_ft": 0.0,    # 低於此高度時非改出指向不准低於水平（0 = 關）
        "br_rate_dps": 0.0,  # 假說 A 防禦滾筒：升力方向旋轉速率（0 = 關）
        "br_rng_ft": 2500.0,  # 追兵距離小於此且仍在接近才滾
        "br_thr": 0.0,       # 滾筒中油門
        "hi_keep_ft": 0.0,  # 射程外的高度位置要求（0 = 關）
        "hi_bias": 0.2,     # >0：要比敵機高 hi_keep_ft，不夠就上抬；<0：要比敵機低 hi_keep_ft，不夠就下壓（tan 值）
        "mc_mode": 0,       # 交會後選圈：0 關、1 單圈（反旋向＋收油）、2 雙圈（同旋向＋全油）
        "mc_s": 6.0,        # 選圈轉向持續秒數
        "mc_thr": 0.3,      # 單圈收油量
        "mc_rng_ft": 4000.0,  # 距離小於此的對向通過才算交會
        "open_lat": 0.8,    # 開局側轉的側向分量（越大轉越急）
        "open_thr": 1.0,    # 開局機動油門
        "open_n": 0.0,      # 開局 G 上限（0 = n_limit）
        "stale_s": 0.0,     # 雙方都指不到對方持續此秒數視為僵持（0 = 關閉）
        "stale_deg": 30.0,  # 雙方機鼻誤差都大於此才算僵持
        "rev_s": 4.0,       # 破僵持機動秒數
        "rev_mode": 0,      # 0 反向轉、1 拉高、2 下切
        "luf_thr": 1.0,     # 雙方都指不到對方時的油門（<1 = 收油縮圈）
    }

    def __init__(self, **params):
        unknown = set(params) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"unknown params: {sorted(unknown)}")
        self.p = {**self.DEFAULTS, **params}
        self.p0 = dict(self.p)
        self.kw = dict(params)  # 建構子參數優先於 OFFICIAL/LEGACY（掃描才能覆蓋官方組鍵）
        self.reset()

    def reset(self):
        self.p = dict(self.p0)  # auto_open 會在第一幀改參數，每局還原
        self.opening = None
        self.prev_enemy_vel = None
        self.enemy_acc = np.zeros(3)
        self.elev_integ = self.p["init_trim"]
        self.merge_frames = 0
        self.merge_v0 = 0.0
        self.break_side = 0.0
        self.extending = False
        self.trim_rate = 0.0
        self.lock_dis = False
        self.frames = 0
        self.prev_g = 0.0
        self.g_rate = 0.0
        self.mode = "init"
        self.stale = 0
        self.rev = 0
        self.rev_side = 0.0
        self.br_ang = 0.0    # 防禦滾筒相位
        self.mc = 0          # 交會後轉向剩餘幀數
        self.mc_side = 0.0
        self.prev_closure = 0.0

    # ------------------------------------------------------------------ 感知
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
        right = np.array(
            [
                sphi * sth * cpsi - cphi * spsi,
                sphi * sth * spsi + cphi * cpsi,
                sphi * cth,
            ]
        )
        down = np.array(
            [
                cphi * sth * cpsi + sphi * spsi,
                cphi * sth * spsi - sphi * cpsi,
                cphi * cth,
            ]
        )

        v_own = np.array([obs[6], obs[7], obs[8]], dtype=np.float64)
        v_enemy = np.array([obs[23], obs[24], obs[25]], dtype=np.float64)
        speed_enemy = max(float(np.linalg.norm(v_enemy)), 1.0)

        # 敵機加速度：速度差分 + 一階濾波（約 0.2s）
        if self.prev_enemy_vel is not None:
            raw_acc = (v_enemy - self.prev_enemy_vel) / DT
            self.enemy_acc += 0.08 * (raw_acc - self.enemy_acc)
        self.prev_enemy_vel = v_enemy.copy()

        # 由比力方向反推敵機升力向量，再用 alpha ≈ c·n/Vc² 估機鼻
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

    # ------------------------------------------------------------------ 戰術
    def _deck_override(self, s):
        """地形防護：把「俯衝改出半徑 + 滾正時間」算進去，比固定高度硬線更早反應。"""
        v = s["speed"]
        sink = max(s["vd"], 0.0)
        sin_gamma = min(sink / v, 1.0)
        cos_gamma = math.sqrt(max(1.0 - sin_gamma * sin_gamma, 0.0))
        pull_n = max(min(s["kcas"] / 75.0, 7.0), 2.0)
        # 跨音速段受攻角限制，俯仰率只有約 10 deg/s，半徑要取兩者較大
        pitch_rate = math.radians(10.0) * min((600.0 / max(s["kcas"], 1.0)) ** 3, 1.0)
        radius = max(v * v / (GRAVITY_FPS2 * (pull_n - 1.0)), v / pitch_rate)
        recover_loss = radius * (1.0 - cos_gamma)
        roll_time = abs(s["phi"]) / math.radians(60.0)
        look = self.p["deck_look_s"] + self.p["deck_look_v"] * max(s["kcas"] - 450.0, 0.0) / 100.0
        need = CRASH_ALT_FT + self.p["hard_deck_ft"] + recover_loss + sink * (roll_time + look)
        hold = self.p["deck_hold"] and self.mode == "deck" and s["vd"] > 0.0 and s["kcas"] > self.p["deck_hold_kcas"]
        if s["alt"] < need or hold:
            up = _unit(np.array([s["v_own"][0], s["v_own"][1], 0.0])) * 0.8 + np.array([0.0, 0.0, -0.6])
            return _unit(up)
        return None

    def _lead_point(self, s, t_lead):
        """用估出的敵機加速度做二階外插，t_lead 為負時就是落後點。"""
        t = t_lead
        acc = np.clip(self.enemy_acc, -120.0, 120.0)
        return s["r"] + s["v_enemy"] * t + 0.5 * acc * t * abs(t)

    def _energy_bias(self, s, aim):
        """高於戰鬥高度時把指向往下壓，速度越低壓越多：位能換動能。"""
        p = self.p
        # 已經在敵機後半球就別壓機鼻：下壓會把機鼻壓離目標，連直飛靶機都打不下來
        if s["aa"] < math.radians(90.0) and s["rng"] < p["offense_ft"]:
            return aim
        excess = (s["alt"] - p["fight_alt_ft"]) / 4000.0
        slow = (0.7 - s["mach"]) / 0.3
        bias = max(min(excess, 1.0), 0.0) * max(min(slow, 1.0), 0.15)
        if bias <= 0.0:
            return aim
        return _unit(aim + np.array([0.0, 0.0, math.tan(math.radians(p["dive_deg"])) * bias]))

    def _energy_manage(self, s, aim, n_max):
        """
        1G 失速約 177 KCAS、可用 G ≈ (KCAS/177)²：234 KCAS 只拉得出 1.75G。觸發門檻由 energy_kcas 決定。
        低能量時硬拉只會掛在攻角極限上越飛越慢，所以先卸載、機鼻往地平線下換速度，
        方位照舊追敵機。不被瞄準才這麼做，被瞄準時由防禦邏輯接手。
        """
        p = self.p
        threat = s["enemy_ta"] < math.radians(30.0) and s["rng"] < p["energy_clear_ft"]
        if s["kcas"] >= p["energy_kcas"] or threat or s["alt"] < p["energy_min_alt_ft"]:
            return aim, n_max
        lack = min((p["energy_kcas"] - s["kcas"]) / 60.0, 1.0)
        n_avail = (s["kcas"] / 177.0) ** 2
        n_max = min(n_max, max(p["energy_n_floor"], n_avail * (1.0 - lack * (1.0 - p["energy_n_frac"]))))
        floor = math.tan(math.radians(p["energy_dive_deg"])) * lack
        horiz = math.hypot(aim[0], aim[1])
        if aim[2] / max(horiz, 1e-3) < floor:
            base = _unit(np.array([aim[0], aim[1], 0.0]), s["nose"])
            aim = _unit(base + np.array([0.0, 0.0, floor]))
        return aim, n_max

    def _break_aim(self, s, mode):
        """破對稱指向：mode 0 朝遠離敵機的一側轉，1 拉高，2 下切。"""
        flat = _unit(np.array([s["v_own"][0], s["v_own"][1], 0.0]), s["nose"])
        lateral = np.array([-flat[1], flat[0], 0.0])
        if mode == 1:
            return _unit(s["nose"] + np.array([0.0, 0.0, -1.0]))
        if mode == 2:
            return _unit(s["nose"] + np.array([0.0, 0.0, 0.8]))
        if self.rev_side == 0.0:
            self.rev_side = -1.0 if float(np.dot(lateral, s["u_los"])) > 0.0 else 1.0
            if mode == 3:  # 朝敵機側轉
                self.rev_side = -self.rev_side
        return _unit(s["nose"] + self.p["open_lat"] * lateral * self.rev_side)

    def _merge_circle(self, s):
        """
        交會後的轉向幾何。對向通過後，與敵機同旋向轉＝雙圈（比轉彎率，全油門），
        反旋向＝單圈（比轉彎半徑，收油縮圈）。對稱螺旋就是雙方都隨純追蹤自然轉、沒人主動選圈。
        """
        p = self.p
        mode = int(p["mc_mode"])
        closure = s["closure"]
        passed = self.prev_closure > 0.0 and closure <= 0.0 and s["rng"] < p["mc_rng_ft"]
        self.prev_closure = closure
        if mode == 0:
            return None
        if passed and self.mc == 0:
            v_e = s["v_enemy"]
            acc = self.enemy_acc
            sense = float(v_e[0] * acc[1] - v_e[1] * acc[0])
            if abs(sense) > 1e-6:
                sense = 1.0 if sense > 0.0 else -1.0
                self.mc_side = sense if mode == 2 else -sense
                self.mc = int(p["mc_s"] * 60.0)
        if self.mc > 0:
            self.mc -= 1
            self.mode = "circle"
            flat = _unit(np.array([s["v_own"][0], s["v_own"][1], 0.0]), s["nose"])
            lateral = np.array([-flat[1], flat[0], 0.0])
            aim = _unit(s["nose"] + 1.5 * lateral * self.mc_side)
            thr = 1.0 if mode == 2 else p["mc_thr"]
            return dict(aim=aim, ff=0.0, throttle=thr, n_max=p["n_limit"])
        return None

    def _symmetry(self, s):
        """開局與僵持的破對稱機動；回傳 None 表示照常。"""
        p = self.p
        if p["open_s"] > 0.0 and self.frames < p["open_s"] * 60.0:
            self.mode = "open"
            return dict(aim=self._break_aim(s, int(p["open_mode"])), ff=0.0, throttle=p["open_thr"], n_max=p["open_n"] or p["n_limit"])
        if p["open_s"] > 0.0 and self.frames == int(p["open_s"] * 60.0) and int(p["open_mode"]) in (0, 3):
            self.rev_side = 0.0
        plan = self._merge_circle(s)
        if plan is not None:
            return plan
        if p["stale_s"] <= 0.0:
            return None
        if self.rev > 0:
            self.rev -= 1
            self.mode = "rev"
            if self.rev == 0:
                self.rev_side = 0.0
            return dict(aim=self._break_aim(s, int(p["rev_mode"])), ff=0.0, throttle=1.0, n_max=p["n_limit"])
        th = math.radians(p["stale_deg"])
        self.stale = self.stale + 1 if s["ta"] > th and s["enemy_ta"] > th and s["rng"] > GUN_MAX_FT else 0
        if self.stale >= p["stale_s"] * 60.0:
            self.stale = 0
            self.rev = int(p["rev_s"] * 60.0)
        return None

    def _defend(self, s):
        """
        被咬：先在射程外跑到轉彎率夠的速度，再朝同一方向持續破轉。
        純指向的追兵要維持 TA<=2 需要 V·sinθ/R 的視線角速率，離軸約 50 度就超過它的極限；
        週期性換方向（滾筒/剪刀）實測更差：追兵不用重新擺升力，反而讓離軸角歸零。
        """
        p = self.p
        flat = _unit(np.array([s["v_own"][0], s["v_own"][1], 0.0]), s["nose"])
        lateral = np.array([-flat[1], flat[0], 0.0])
        if self.break_side == 0.0:
            low = s["alt"] < p["run_level_ft"] + 300.0
            ready = s["mach"] >= p["break_mach"] and low and (s["rng"] >= p["ext_ft"] or s["closure"] > -5.0)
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
        # 能量低時別再往上轉：攻角極限上爬升只會掉到失速邊緣，白送位置分
        slow = float(np.clip((400.0 - s["kcas"]) / 120.0, 0.0, 1.0))
        plane = math.radians(p["break_plane_deg"] + slow * (p["defend_slow_plane_deg"] - p["break_plane_deg"]))
        lift = lateral * self.break_side * math.cos(plane) + np.array([0.0, 0.0, math.sin(plane)])
        aim = _unit(s["nose"] + 0.8 * lift)
        # 跨音速陷阱：過 Mach 0.9 俯仰率只剩 10 deg/s，角點 Mach 0.8 有 17 deg/s。
        # 追兵滿油卡在跨音速，我收油掉回角點就能轉進它內側。
        over = s["mach"] - p["bleed_mach"]
        throttle = float(np.clip(1.0 - over * 15.0, 0.0, 1.0))
        if s["rng"] < p["brake_range_ft"] and s["closure"] > -50.0:
            throttle = 0.0
        if p["br_rate_dps"] > 0.0 and s["rng"] < p["br_rng_ft"] and s["closure"] > 0.0:
            # 假說 A 防禦滾筒：升力方向繞速度軸連續旋轉（軌跡變長＋收油減速），逼高速逼近的追兵衝過 3/9 線
            self.mode = "barrel"
            self.br_ang += math.radians(p["br_rate_dps"]) * DT
            v_hat = _unit(s["v_own"], s["nose"])
            e2 = _unit(np.cross(v_hat, lateral), np.array([0.0, 0.0, -1.0]))
            lift = math.cos(self.br_ang) * lateral * self.break_side + math.sin(self.br_ang) * e2
            aim = _unit(s["nose"] + 0.8 * lift)
            throttle = p["br_thr"]
        else:
            self.br_ang = 0.0
        return dict(aim=aim, ff=0.0, throttle=throttle, n_max=p["n_limit"])

    def _extend(self, s):
        """直線脫離：對手控速在 Mach 0.8 附近，全油門跑得掉；遠距的位置分權重只有 0.1。"""
        p = self.p
        self.mode = "extend"
        away = _unit(np.array([-s["u_los"][0], -s["u_los"][1], 0.0]), s["nose"])
        dive = 0.0 if s["alt"] < p["run_level_ft"] or s["kcas"] > p["vmax_kcas"] - 100.0 else p["run_dive"]
        if s["alt"] < p["ext_floor_ft"]:
            dive = -p["ext_climb"]  # 低空脫離帶坡度會下沉（390036 實例），改微爬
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
        # 超過 target_mach 轉彎率反降；但目標正在拉開時，追上比轉得快重要
        tail_chase = s["aa"] < math.radians(50.0) and rng > 2500.0 and closure < max(250.0, (rng - 2500.0) * 0.15)
        # 被追時同理：收油只會把對方送進射程
        chased = ta > math.radians(100.0) and enemy_ta < math.radians(40.0) and rng < 9000.0
        chasing = tail_chase or chased or (rng > 5000.0 and closure < 100.0)
        if s["mach"] > p["target_mach"] and not chasing:
            throttle = max(0.0, 1.0 - (s["mach"] - p["target_mach"]) * 12.0)
        elif tail_chase and s["mach"] > p["chase_mach"]:
            throttle = max(0.0, 1.0 - (s["mach"] - p["chase_mach"]) * 12.0)

        deck = self._deck_override(s)
        if deck is not None:
            self.mode = "deck"
            self.merge_frames = 0
            return dict(aim=deck, ff=0.0, throttle=1.0, n_max=p["n_limit"], recover=True)

        head_on = ta < math.radians(p["merge_ta_deg"]) and enemy_ta < math.radians(25.0) and closure > 300.0

        # 脫離：被黏在六點鐘又沒有射擊機會，留著只是白送位置分
        if self.lock_dis and (ta < math.radians(60.0) or rng < p["dis_ft"]):
            self.lock_dis = False
        stuck = ta > math.radians(p["dis_ta_deg"]) and enemy_ta < math.radians(p["dis_eta_deg"])
        # 已到破轉速度卻拉不開距離，代表對手跟得上，跑也沒用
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

        plan = self._symmetry(s)
        if plan is not None:
            return plan

        # 1. 對頭交會：雙方純指向時幾何完全對稱，一定撞在同一條線上，勝負看撞機時的分數。
        if head_on and rng < 10000.0:
            self.mode = "merge"
            # 假說 L：近距離打不到就先往敵方要經過的一側轉，下一次交會先拿到角度
            if p["lt_ft"] > 0.0 and rng < p["lt_ft"] and ta > math.radians(p["lt_ta_deg"]):
                self.mode = "leadturn"
                v_hat = _unit(s["v_own"], s["nose"])
                lat = s["u_los"] - float(np.dot(s["u_los"], v_hat)) * v_hat
                aim = _unit(v_hat + 2.0 * _unit(lat, s["right"]))
                return dict(aim=aim, ff=0.0, throttle=1.0, n_max=p["n_limit"])
            # 假說 J：轉彎率已打滿仍落後、對方已對準 → 繼續硬對準只是送幀，改沿現有偏差方向拉離他的瞄準線
            if p["jk_deg"] > 0.0 and ta > math.radians(p["jk_deg"]) and enemy_ta < math.radians(3.0) and rng < p["jk_rng_ft"]:
                self.mode = "jink"
                off_dir = s["nose"] - float(np.dot(s["nose"], s["u_los"])) * s["u_los"]
                aim = _unit(s["nose"] + 1.0 * _unit(off_dir, s["right"]))
                return dict(aim=aim, ff=0.0, throttle=1.0, n_max=p["n_limit"])
            # 全程精準指向是在搶幀數與位置分；對手不加速時可能是不閃的目標，只在射程外偏置，誤判也不丟幀
            enemy_speed = float(np.linalg.norm(s["v_enemy"]))
            if self.merge_frames == 0:
                self.merge_v0 = enemy_speed
                self.trim_rate = 0.0
            self.merge_frames += 1
            elapsed = self.merge_frames * DT
            passive = elapsed >= p["passive_wait_s"] and (enemy_speed - self.merge_v0) / elapsed < p["passive_accel"]
            bias_deg = 0.0
            if passive:
                bias_deg = p["merge_bias_in_deg"] if rng < p["merge_bias_range_ft"] else p["merge_bias_out_deg"]
            up = np.array([0.0, 0.0, -1.0])
            up = _unit(up - float(np.dot(up, s["u_los"])) * s["u_los"])
            aim = _unit(s["u_los"] + math.tan(math.radians(bias_deg)) * up)
            # 500 ft 以內機砲已無效，這時才拉起不損失任何有效幀
            if rng < p["merge_lift_ft"]:
                aim = _unit(aim - 0.15 * s["down"])
            hi = not passive and self.frames < p["hi_s"] * 60.0 and abs(float(s["r"][2])) < p["hi_dalt_ft"]
            gains = (
                (p["merge_ki"], p["merge_kii"], p["merge_k"], p["merge_kq"], p["merge_cap"], p["merge_deg"])
                if hi
                else (p["lo_ki"], p["lo_kii"], p["lo_k"], p["lo_kq"], p["lo_cap"], p["lo_deg"])
            )
            thr = (p["merge_thr"] if hi else p["lo_thr"]) if rng < GUN_MAX_FT * 1.15 else throttle
            return dict(aim=aim, ff=1.0, throttle=thr, n_max=p["n_limit"], fine=True, ki=gains)

        self.merge_frames = 0

        # 2. 被咬：敵鼻向對準我、而我指不到他
        rear_threat = ta > math.radians(120.0) and enemy_ta < math.radians(p["rear_ta_deg"])
        in_range = rng < p["defend_range_ft"] and ta > math.radians(25.0) and (enemy_ta < defend_ta or rear_threat)
        # 破轉中追兵還對著我才續轉；對方已經指不到我就該回頭搶位置，否則白送位置分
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

        # 3. 快衝過頭：收油，機鼻放到對方後方上空，把速度差換成高度，等他轉完再切回來
        rushing = rng < p["over_range_ft"] and closure > p["over_closure"] and s["aa"] < math.radians(100.0)
        if rushing and ta > math.radians(2.0):
            self.mode = "lag"
            aim = _unit(_unit(self._lead_point(s, -0.8), s["u_los"]) + np.array([0.0, 0.0, -p["yoyo"]]))
            return dict(aim=aim, ff=0.0, throttle=0.0, n_max=p["n_limit"])

        # 4. 開火段：純指向，視線角速率全前饋
        if ta < track_off and rng < GUN_MAX_FT * 1.6:
            self.mode = "gun"
            if s["aa"] < math.radians(60.0) and closure > 150.0 and rng < 2200.0:
                throttle = max(0.25, 1.0 - closure / 500.0)
            return dict(aim=s["u_los"], ff=p["k_los_ff"], throttle=throttle, n_max=p["n_limit"], fine=True)

        # 5. 接敵 / 纏鬥：前置 or 落後
        t_go = rng / max(closure, 200.0) if closure > 0.0 else rng / 400.0
        overshoot = rng < p["lag_range_ft"] and closure > 350.0 and s["aa"] < math.radians(100.0)
        if overshoot:
            self.mode = "lag"
            t_lead = -0.8
        else:
            self.mode = "lead"
            t_lead = min(t_go, p["lead_max_s"])
        aim = _unit(self._lead_point(s, t_lead), s["u_los"])
        n_max = p["n_limit"]
        if rng > 6000.0:
            # 遠距不急著拉滿：把能量留到纏鬥
            n_max = max(2.5, min(p["n_limit"], s["kcas"] * p["sustain_n_per_kcas"]))
        if not overshoot:
            aim = self._energy_bias(s, aim)
        if s["kcas"] < p["min_kcas"] and aim[2] < 0.05:
            aim = _unit(np.array([aim[0], aim[1], 0.05]), s["nose"])
        aim, n_max = self._energy_manage(s, aim, n_max)
        # 假說 S：可用 G ∝ KCAS²、轉彎率 ∝ KCAS（遠低於角點速度時）；被瞄準時能量管理關閉，硬拉到攻角極限掉到 309 vs 敵 340。下切借重力保速
        if p["sl_kcas"] > 0.0 and not overshoot and s["kcas"] < p["sl_kcas"] and s["alt"] > p["sl_alt_ft"] and enemy_ta < math.radians(p["sl_eta_deg"]) and ta > math.radians(p["sl_ta_deg"]) and -float(s["r"][2]) < p["sl_dalt_ft"]:
            lack = min((p["sl_kcas"] - s["kcas"]) / 40.0, 1.0)
            aim = _unit(aim + np.array([0.0, 0.0, math.tan(math.radians(p["sl_deg"])) * lack]))
        if p["luf_thr"] < 1.0 and ta > math.radians(p["stale_deg"]) and enemy_ta > math.radians(p["stale_deg"]):
            throttle = min(throttle, p["luf_thr"])
        return dict(aim=aim, ff=0.0, throttle=throttle, n_max=n_max)

    # ------------------------------------------------------------------ 控制
    def _turn_plane(self, s, aim):
        """
        大角度轉向時自己挑轉向平面。最短大圓在目標正後方時會選到垂直面，
        低速拉筋斗實測從 250 kt 掉到 90 kt；速度不夠時改走水平偏下的斜面。
        """
        nose = s["nose"]
        orth = aim - float(np.dot(aim, nose)) * nose
        slow = max(min((self.p["slow_mach"] - s["mach"]) / 0.2, 1.0), 0.0)
        if slow > 0.0:
            # 目標在正後方時水平投影只會指向後方，所以要明確選航向的左或右
            heading = _unit(np.array([nose[0], nose[1], 0.0]), s["right"])
            lateral = np.array([-heading[1], heading[0], 0.0])
            bias = float(np.dot(lateral, s["u_los"]))
            if abs(bias) > 0.15:
                side = 1.0 if bias > 0.0 else -1.0
            else:
                side = 1.0 if s["phi"] >= 0.0 else -1.0
            flat_turn = lateral * side + np.array([0.0, 0.0, 0.35])
            orth = orth * (1.0 - slow) + _unit(flat_turn) * slow
            orth = orth - float(np.dot(orth, nose)) * nose
        tf = self.p["tp_floor_ft"]
        if tf > 0.0 and s["kcas"] > self.p["tp_kcas"] and s["alt"] < tf + self.p["floor_look_s"] * max(s["vd"], 0.0) and orth[2] > 0.0:
            # 低空大角度轉向：機鼻已朝下時最短大圓會經過正下方（低空 split-S，430015 實例），轉向面不准往下
            orth = orth - np.array([0.0, 0.0, orth[2]])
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

        # 指向誤差 → 角速度指令
        axis = np.cross(nose, aim)
        sin_off = float(np.linalg.norm(axis))
        off = math.atan2(sin_off, float(np.dot(nose, aim)))
        axis_hat = axis / sin_off if sin_off > 1e-7 else np.zeros(3)
        w_cmd = axis_hat * min(p["k_ang"] * off, math.radians(p["w_max_deg"]))
        w_cmd = w_cmd + plan["ff"] * s["los_rate"]

        # 角速度 → 需要的加速度 → 減去重力得到升力向量
        a_cmd = s["speed"] * np.cross(w_cmd, nose)
        a_lift = a_cmd - np.array([0.0, 0.0, GRAVITY_FPS2])
        a_up = -float(np.dot(a_lift, down))
        a_side = float(np.dot(a_lift, right))

        if a_up < 0.0 and off < math.radians(p["push_deg"]) and abs(s["phi"]) < math.radians(100.0):
            # 小角度下壓：不翻機。負 G 會讓側向力反向，所以側向修正靠小坡度正升力
            d_phi = float(np.clip(math.atan2(a_side, GRAVITY_FPS2), -1.05, 1.05))
            if abs(a_side) > -a_up * 0.5:
                n_cmd = max(a_up / GRAVITY_FPS2, 0.1)
            else:
                n_cmd = a_up / GRAVITY_FPS2
        else:
            d_phi = math.atan2(a_side, a_up)
            n_cmd = math.hypot(a_side, a_up) / GRAVITY_FPS2

        # 升力向量沒擺正前別拉滿，免得白白燒能量
        if n_cmd > 0.0:
            n_cmd *= max(math.cos(min(abs(d_phi), math.radians(80.0))), 0.25)
        n_cmd = float(np.clip(n_cmd, -1.0, plan["n_max"]))
        # 假說 Z：交會／前置段 n 指令 8.3 但只拉出 4.7 G、升降舵飽和 77%＝掛在攻角極限燒能量（我 309 vs 敵 340 KCAS）；依速度設 G 上限
        if p["nz_k"] > 0.0 and self.mode in p["nz_modes"]:
            n_cmd = min(n_cmd, max(p["nz_floor"], s["kcas"] * p["nz_k"]))
        self.dbg = (off, d_phi, n_cmd, float(np.linalg.norm(s["los_rate"])), s["g_now"], s["kcas"])

        # 滾轉
        p_cmd = np.clip(math.degrees(d_phi) * p["k_phi"], -p["p_max_deg"], p["p_max_deg"])
        p_now = math.degrees(s["p"])
        aileron = float(p_cmd) * p["ail_per_dps"] + p["k_p"] * (float(p_cmd) - p_now)

        # 俯仰：G 迴路 PI + 俯仰阻尼；回路增益隨動壓變化，以 Vc² 排程
        err_n = n_cmd - s["g_now"]
        sched = min((450.0 / max(s["kcas"], 150.0)) ** 2, 3.0)
        self.elev_integ = float(np.clip(self.elev_integ + p["k_n_i"] * sched * err_n * DT, -0.6, 1.0))
        elevator = -(self.elev_integ + p["k_n"] * sched * err_n) + p["k_q"] * s["q"]

        # 精細指向：小誤差時 G 迴路太鈍，俯仰直接閉迴路把誤差壓到零點幾度
        gains = plan.get("ki")
        if plan.get("fine", False) and off < math.radians(gains[5] if gains else p["fine_deg"]):
            err_up = -math.atan2(float(np.dot(aim, down)), float(np.dot(aim, nose)))
            q_ff = plan["ff"] * float(np.dot(s["los_rate"], right))
            ki, kii, k, kq, cap = gains[:5] if gains else (p["fine_ki"], 0.0, p["fine_k"], p["fine_kq"], 1.5)
            self.trim_rate = float(np.clip(self.trim_rate + kii * sched * err_up * DT, -0.5, 0.5)) if kii else 0.0
            self.elev_integ = float(np.clip(self.elev_integ + (ki * sched * err_up + self.trim_rate) * DT, -0.6, 1.0))
            elevator = -self.elev_integ + kq * min(sched, cap) * (s["q"] - q_ff - k * err_up)

        # 低空改出：高攻角下滾轉率只剩約 20 deg/s，桿拉滿會滾不正、把機鼻繼續往地面拉。先卸載滾正，再拉
        if plan.get("recover", False) and abs(d_phi) > math.radians(p["unload_phi_deg"]):
            elevator = max(elevator, 0.0)
            self.elev_integ = min(self.elev_integ, 0.0)

        # 硬限制：用 G 變化率往前看 0.15s，超限發生前就鬆桿
        g_rate = (s["g_now"] - self.prev_g) / DT
        self.prev_g = s["g_now"]
        self.g_rate += 0.25 * (g_rate - self.g_rate)
        if s["g_now"] + 0.15 * max(self.g_rate, 0.0) > 8.6:
            elevator = max(elevator, -self.elev_integ * 0.6)
            self.elev_integ *= 0.9

        # 方向舵：只有最後幾度派得上用場（+ 舵 = 機鼻向左）
        rudder = 0.0
        if off < math.radians(p["rud_deg"]):
            side_err = math.atan2(float(np.dot(aim, right)), float(np.dot(aim, nose)))
            rudder = -float(np.clip(math.degrees(side_err) * p["rud_k"], -1.0, 1.0))

        return np.array(
            [
                float(np.clip(aileron, -1.0, 1.0)),
                float(np.clip(elevator, -1.0, 1.0)),
                float(np.clip(rudder, -1.0, 1.0)),
                float(np.clip(plan["throttle"], 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    # 主辦方實測開局（host_probe 11/03）：同高度、340 KCAS、敵機在雙方正左右 90°。
    # V18 = V16 + 遠距 lead 拉滿 + 轉向面高度下限放寬到 300 KCAS；V16 = V15 + 轉向面高度下限；V15 = V14 官方組 + 下切保速（被瞄準、敵不在上方、速度 < 350 KCAS 時 lead 段指向下壓 10°）+ 1500 ft 以下機鼻不朝下
    OFFICIAL = {"open_s": 0.0, "deck_look_s": 0.5, "floor_ft": 1500.0, "hard_deck_ft": 100.0, "ext_floor_ft": 1500.0, "coll_rng_ft": 900.0,
                "sl_kcas": 350.0, "sl_deg": 10.0, "sl_eta_deg": 30.0, "sl_dalt_ft": 0.0,
                "tp_floor_ft": 1500.0, "tp_kcas": 300.0,  # V22：2500→1500.0（遙測：纏鬥在 1200–2400 ft，2500 門檻逼我回轉爬高掉速）
                 # V16：2500 ft 以下大角度轉向面不准往下（修低空 split-S 墜毀）；V18 生效門檻 400→300 KCAS
                "sustain_n_per_kcas": 0.025}  # V18：遠距（>6000 ft）lead 段也拉滿（舊上限 KCAS×0.0158≈4.9 G 讓敵機搶到角度）
    LEGACY = {"open_s": 0.0, "deck_look_s": 0.5, "floor_ft": 0.0, "hard_deck_ft": 684.14648}  # = V8 行為

    def _auto_open(self, s):
        """第一幀依開局幾何選參數組：官方開局用 V10 調校，其他開局沿用 V8。"""
        official = (abs(s["r"][2]) < 150.0 and 320.0 <= s["kcas"] <= 360.0
                    and abs(s["ta"] - math.pi / 2) < math.radians(12.0)
                    and abs(s["enemy_ta"] - math.pi / 2) < math.radians(12.0))
        self.p.update(self.OFFICIAL if official else self.LEGACY)
        self.p.update(self.kw)
        self.opening = "official" if official else "legacy"

    # ------------------------------------------------------------------ 介面
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        self.frames += 1
        obs = np.asarray(obs, dtype=np.float64)
        if not np.isfinite(obs).all():
            # 壞封包不進估計器與積分器，否則 NaN 會永久污染狀態；速度基準也作廢，恢復後才不會把多幀差當一幀
            self.prev_enemy_vel = None
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        s = self._perceive(obs)
        if self.frames == 1 and self.p["auto_open"]:
            self._auto_open(s)
        plan = self._decide(s)
        hk = self.p["hi_keep_ft"]
        cr = self.p["coll_rng_ft"]
        if cr > 0.0 and s["rng"] < cr and s["closure"] > 100.0 and not plan.get("recover"):
            # 假說 E 近距避撞：<500 ft 不算有效攻擊，繼續對準只會撞（撞機按分數判，多半輸）；往敵機反側、垂直錯開
            up = -1.0 if s["r"][2] >= 0.0 else 1.0  # 我較高就往上、較低就往下（NED）
            plan["aim"] = _unit(plan["aim"] - 1.5 * s["u_los"] + np.array([0.0, 0.0, 0.6 * up]), s["nose"])
            self.mode = "avoid"
        fl = self.p["floor_ft"]
        if fl > 0.0 and s["alt"] < fl + self.p["floor_look_s"] * max(s["vd"], 0.0) and not plan.get("recover") and plan["aim"][2] > 0.0:
            # 低空不往下指：敵機貼地逃時，650 KCAS 追著往下指，deck/lead 來回切就撞地（380030 實例）
            a = np.array(plan["aim"], dtype=float)
            a[2] = 0.0
            plan["aim"] = _unit(a, s["nose"])
        hb = self.p["hi_bias"]
        if hk != 0.0 and not plan.get("recover") and self.mode not in ("gun", "open") and s["rng"] > GUN_MAX_FT:
            # 高度位置：hi_bias>0 要求比敵機高 hk 以上（不夠就上抬）；hi_bias<0 要求比敵機低 |hk| 以上（不夠低就下壓）
            if (hb > 0.0 and s["r"][2] < hk) or (hb < 0.0 and s["r"][2] > -abs(hk)):
                plan["aim"] = _unit(plan["aim"] + np.array([0.0, 0.0, -hb]))
        if s["kcas"] > self.p["vmax_kcas"]:
            plan["throttle"] = 0.0
        return self._fly(s, plan)
