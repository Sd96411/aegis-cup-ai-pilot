import sys,os,random,time,importlib.util,argparse,json,math
R=os.environ.get("AIRCOMBAT_ROOT","請設定 AIRCOMBAT_ROOT")
os.chdir(R); sys.path.insert(0,R)
HERE=os.path.dirname(os.path.abspath(__file__))
CH=os.path.join(os.path.dirname(HERE),"pilot")  # 本 repo 只收 V18、V22；其他歷代版本未收錄
import numpy as np, multiprocessing as mp
from collections import Counter
SC=[("HO3k",3000,15000,15000,"head_on"),("HO6k",6000,15000,15000,"head_on"),("HO9k",9000,15000,15000,"head_on"),
("Off6k",6000,12000,16000,"offset_merge"),("Beam",6000,15000,15000,"beam"),("PerOff",3000,14000,14000,"perch_offensive"),("PerDef",3000,14000,14000,"perch_defensive")]
def rnd(i,tag="R"):
    r=random.Random(i*13+7);return (f"{tag}{i}",r.choice([3000,6000,9000]),r.uniform(10000,20000),r.uniform(10000,20000),"random")
def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return next(getattr(m,n) for n in dir(m) if n.startswith("ChallengerPilot"))
POOL=max(int(os.environ.get("POOL",(os.cpu_count() or 4)-2)),1)
A=None
def init():
    global A,ACE,APEX,V10,V11,V12,OFFICIAL
    sys.stdout=open(os.devnull,"w")
    import arena; A=arena
    import ace_pilot, apex_pilot_v10, apex_pilot_v11, apex_pilot_v12, hybrid_apex_pilot
    ACE=ace_pilot.AcePilot; APEX=hybrid_apex_pilot.HybridApexPilot; V12=apex_pilot_v12.ApexPilotV12; V11=apex_pilot_v11.ApexPilotV11; V10=apex_pilot_v10.ApexPilotV10
    OFFICIAL=lambda fix=False:arena.OfficialSACAgent("model/jsbsim_sac_140800000_steps.zip",fix)
def opp(n,path=None):
    if n=="apex":return APEX()
    if n=="ace":return ACE()
    if n=="v10":return V10()
    if n=="v11":return V11()
    if n=="v12":return V12()
    if n=="v5":return load(CH+"/challenger_v5.py","cv5")()
    if n=="v4":return load(CH+"/early/challenger_v4.py","cv4")()
    if n=="v3":return load(HERE+"/challenger_v3.py","cv3")()
    if n=="sac":return OFFICIAL(False)
    if n=="sacfix":return OFFICIAL(True)
    if n=="v2":return load(CH+"/early/challenger_v2.py","cv2")()
def job(a):
    pilot_path,params,o,sc,seat,seed=a
    CP=load(pilot_path,"cur")
    random.seed(seed);n,d,a1,a2,s=sc
    me=CP(**params);ot=opp(o)
    x=(me,ot) if seat==1 else (ot,me)
    r=A.run_match(*x,init_dist_ft=d,init_alt1_ft=a1,init_alt2_ft=a2,scenario=s)
    w=r['winner']
    my,ey=("p1","p2") if seat==1 else ("p2","p1")
    return dict(o=o,n=n,seat=seat,res=1 if w==seat else (0 if w==0 else -1),reason=r['reason'].replace(my,"me").replace(ey,"op"),t=r['sim_time_s'],
      gun=r[my+'_att_s'],egun=r[ey+'_att_s'],g=r[my+'_g_s'],sc=r[my+'_total_score'],esc=r[ey+'_total_score'],pos=r[my+'_pos_score'],epos=r[ey+'_pos_score'])
PATH=R+"/challenger_pilot.py"
def run(P,opps,scs,path=PATH,params={},seed0=0):
    jobs=[(path,params,o,sc,seat,seed0+i) for o in opps for i,sc in enumerate(scs) for seat in (1,2)]
    return P.map(job,jobs,chunksize=1)
def show(res,detail=False):
    for o in sorted({r['o'] for r in res}):
        x=[r for r in res if r['o']==o]
        w=sum(r['res']==1 for r in x)
        print(f"== {o}: {w}/{len(x)} ({w/len(x):.0%}) seat1 {sum(r['res']==1 for r in x if r['seat']==1)} seat2 {sum(r['res']==1 for r in x if r['seat']==2)} crash {sum(r['reason']=='me_crash' for r in x)} G>9max {max(r['g'] for r in x):.2f} | W:{dict(Counter(r['reason'] for r in x if r['res']==1))} L:{dict(Counter(r['reason'] for r in x if r['res']==-1))}")
        if detail:
            for r in x: print(f"  {r['n']:7} s{r['seat']} {'W' if r['res']==1 else 'L' if r['res']<0 else 'D'} {r['reason']:17} {r['t']:5.1f}s gun {r['gun']*60:3.0f}/{r['egun']*60:3.0f} score {r['sc']:6.0f}/{r['esc']:6.0f}")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--opps",default="apex");p.add_argument("--n",type=int,default=0);p.add_argument("--off",type=int,default=0);p.add_argument("--nofix",action="store_true");p.add_argument("--path",default=PATH);p.add_argument("--detail",action="store_true")
    a=p.parse_args();t=time.time()
    scs=([] if a.nofix else SC)
    with mp.Pool(POOL,init) as P:
        if scs:
            res=run(P,a.opps.split(","),scs,a.path);sys.stdout=sys.__stdout__;print("FIXED");show(res,True)
        if a.n:
            res=run(P,a.opps.split(","),[rnd(a.off+i) for i in range(a.n)],a.path,seed0=9000+a.off);sys.stdout=sys.__stdout__;print("RANDOM");show(res,a.detail)
    print("wall",round(time.time()-t))
