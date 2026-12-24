# -*- coding: utf-8 -*-
"""ApexPilotV15：陪練對手 Apex 第 15 版。
開發 Challenger 期間只當黑箱對打，未讀原始碼。"""

import math
import numpy as np
from apex_pilot_v14 import ApexPilotV14
from apex_pilot_v13 import DT, GRAVITY_FPS2


class ApexPilotV15(ApexPilotV14):
    """ApexPilotV15：見檔頭說明。"""

    DEFAULTS = {
        **ApexPilotV14.DEFAULTS,
        "init_trim": 0.045,
        # 超高階二階精細指向增益 (對撼 Challenger V7)
        "merge_ki": 550.0,
        "merge_kii": 1100.0,
        "merge_k": 18.5,
        "merge_kq": 4.5,
        "merge_cap": 2.0,
        "merge_deg": 1.0,
        "merge_thr": 0.3,
    }
