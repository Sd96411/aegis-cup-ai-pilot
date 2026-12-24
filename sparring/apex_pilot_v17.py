# -*- coding: utf-8 -*-
"""ApexPilotV17：陪練對手 Apex 第 17 版。
開發 Challenger 期間只當黑箱對打，未讀原始碼。"""

import math
import numpy as np
from apex_pilot_v16 import ApexPilotV16
from apex_pilot_v13 import DT, GRAVITY_FPS2


class ApexPilotV17(ApexPilotV16):
    """ApexPilotV17：見檔頭說明。"""

    DEFAULTS = {
        **ApexPilotV16.DEFAULTS,
        # 極限低空戰鬥裕度：貼合官方 50m (164ft) 規則，低空死咬不脫離
        "hard_deck_ft": 100.0,
    }
