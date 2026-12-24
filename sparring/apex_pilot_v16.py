# -*- coding: utf-8 -*-
"""ApexPilotV16：陪練對手 Apex 第 16 版。
開發 Challenger 期間只當黑箱對打，未讀原始碼。"""

import math
import numpy as np
from apex_pilot_v15 import ApexPilotV15
from apex_pilot_v13 import DT, GRAVITY_FPS2


class ApexPilotV16(ApexPilotV15):
    """ApexPilotV16：見檔頭說明。"""

    DEFAULTS = {
        **ApexPilotV15.DEFAULTS,
        "init_trim": -0.005,
        # 超高阻尼二階精細指向增益 (精準反制 Challenger V8)
        "merge_ki": 550.0,
        "merge_kii": 1200.0,
        "merge_kq": 8.5,
        "merge_k": 18.5,
        "merge_cap": 1.5,
        "merge_deg": 1.0,
        "merge_thr": 0.3,
    }
