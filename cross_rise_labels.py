"""Visual screening, zero-based source frames. Never passed to the classifier."""
from run_cross_rise import BASE,t


def msr_files():
    folder=BASE/"datasets/MSRDailyActivity3D_RGB"
    paths=[p for a in (15,13) for p in sorted(folder.glob(f"a{a}_s??_e02_rgb.avi"))]
    t.require(len(paths)==20,"MSR coverage")
    return paths


# Approximate first upright pose that persists. Read RGB before downstream inference.
# MSR 04 goes straight into walking. Do not score a spurious standing interval.
XRF=(59,44,46,53,41,43,48,44,44,45,55,62,42,47,51,46,43,42,39)
MSR=(69,48,92,None,74,109,46,51,69,52)
WALK=((50,112),(54,126),(50,110),(48,114),(48,114),
      (58,132),(44,88),(44,90),(48,115),(48,105))


def labels(task,i,name):
    if task=="xrf":
        people=(1,3,4,5,6,7,8,9,10,11,13,14,19,21,22,24,26,27,28)
        takes=(1,6,6,1,6,6,1,6,2,6,2,3,2,3,4,6,2,6,6)
        t.require(name==f"{people[i]:02}_37_{takes[i]:02}","Anchor mismatch")
        return i+1,XRF[i],None
    who=i%10+1
    t.require(name==f"a{15 if i<10 else 13}_s{who:02}_e02_rgb","MSR order")
    if i>=10:
        return who,None,WALK[i-10]
    return who,MSR[i],(129,166) if i==3 else None
