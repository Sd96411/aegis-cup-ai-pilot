# -*- coding: utf-8 -*-
"""HybridApexPilot：陪練對手 Apex 的入口，指向 ApexPilotV17。
開發 Challenger 期間只 import、只算雜湊，未讀原始碼。"""

from apex_pilot_v17 import ApexPilotV17


class HybridApexPilot(ApexPilotV17):
    """HybridApexPilot：見檔頭說明。"""

    def __init__(self, **params):
        super().__init__(**params)
