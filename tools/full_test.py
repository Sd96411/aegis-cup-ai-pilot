# -*- coding: utf-8 -*-
"""用暫時入口跑 test_challenger.py，不動正式 challenger_pilot.py。
用法：python -X utf8 full_test.py 7 [--full]
"""
import os, runpy, sys, tempfile

R = os.environ["AIRCOMBAT_ROOT"]
ver = sys.argv[1]
tmp = tempfile.mkdtemp(prefix="entry_v" + ver)
with open(os.path.join(tmp, "challenger_pilot.py"), "w", encoding="utf8") as f:
    f.write(f"from challenger_v{ver} import ChallengerPilotV{ver} as ChallengerPilot\n")
os.chdir(R)
sys.path[:0] = [tmp, R]  # 暫時入口排在專案前面
sys.argv = ["test_challenger.py"] + sys.argv[2:]
import challenger_pilot
assert os.path.dirname(os.path.abspath(challenger_pilot.__file__)) == tmp, challenger_pilot.__file__
print("entry ->", challenger_pilot.ChallengerPilot.__name__, flush=True)
runpy.run_path(os.path.join(R, "test_challenger.py"), run_name="__main__")
