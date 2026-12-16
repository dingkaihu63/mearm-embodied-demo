"""MeArm / MuJoCo. All dimensions in metres and radians."""
import math
from pathlib import Path
import numpy as np
import mujoco as mj
D=Path(__file__).resolve().parent
A=math.radians(-26)
B=-A
R=.169
# End time (s), base yaw (rad), nominal pad centre height (m), jaw angle (rad).
STAGES=[
    (0,A,.075,.683),
    (.30,A,.075,.683),
    (1.25,A,.013,.683),
    (1.60,A,.013,.329),
    (1.85,A,.013,.329),
    (2.75,A,.075,.329),
    (4.25,B,.075,.329),
    (5.20,B,.013,.329),
    (5.55,B,.013,.683),
    (5.85,B,.013,.683),
    (6.75,B,.075,.683),
    (7.1,B,.075,.683),
]

def targets(t,opened):
    for p,q in zip(STAGES,STAGES[1:]):
        if t<=q[0]: break
    u=min(1,max(0,(t-p[0])/(q[0]-p[0])))
    u=u**3*(10-15*u+6*u**2)
    yaw,z,g=[a+u*(b-a) for a,b in zip(p[1:],q[1:])]
    # Apply the wrist offset, then solve the two equal-length spans.
    dx,dz=R-.064,z+.010-.067
    theta=math.atan2(dz,dx)
    beta=math.acos(math.hypot(dx,dz)/.16)
    return yaw,theta+beta,theta-beta,.683 if opened else g
def start():
    m=mj.MjModel.from_xml_path(str(D/'mearm.xml'))
    d=mj.MjData(m)
    y,s,f,g=targets(0,False)
    d.ctrl[:]=[y,s,f,g]
    mj.mj_forward(m,d)
    return m,d
def run(opened=False,frame=None,state=None):
    m,d=state or start()
    dt=m.opt.timestep
    b=d.body('block')
    z0=b.xpos[2]
    peak=0
    bilateral=0
    unexpected=set()
    loops=0
    tilt=0
    final_contact=False
    start_xy=b.xpos[:2].copy()
    max_shift=0
    for i in range(round(STAGES[-1][0]/dt)):
        y,s,f,g=targets(i*dt,opened)
        d.ctrl[:]=[y,s,f,g]
        mj.mj_step(m,d)
        peak=max(peak,b.xpos[2]-z0)
        pads=set()
        max_shift=max(max_shift,float(np.linalg.norm(b.xpos[:2]-start_xy)))
        final_contact=False
        for c in d.contact:
            pair={m.geom(int(j)).name for j in c.geom}
            if pair=={'cube','table'}:
                final_contact=True
                continue
            if pair in ({'pad_left','cube'},{'pad_right','cube'}): pads|=pair-{'cube'}
            else: unexpected.add('+'.join(sorted(pair)))
        if len(pads)==2 and b.xpos[2]>z0+.005: bilateral+=1
        if i%10==0:
            for a,k in [('upper_end','e_bottom'),
    ('fore_end','w_top')]:
                loops=max(loops,np.linalg.norm(d.site(a).xpos-d.site(k).xpos))
            tilt=max(tilt,math.degrees(math.acos(np.clip(d.body('wrist').xmat[8],-1,1))))
        if frame is not None and frame(m,d,i) is False: return None
    dist=np.linalg.norm(b.xpos[:2]-R*np.array([math.cos(B),math.sin(B)]))
    return dict(
        opened=opened,
        lift_mm=round(float(peak*1000),3),
        error_xy_mm=round(float(dist*1000),3),
        final_xyz_mm=(b.xpos*1000).round(3).tolist(),
        both_pads_in_air_s=round(bilateral*dt,4),
        unexpected=sorted(unexpected),
        loop_error_mm=round(float(loops*1000),4),
        max_tilt_deg=round(tilt,3),
        warnings=int(sum(d.warning.number)),
        resting_on_table=bool(final_contact),
        max_xy_travel_mm=round(max_shift*1000,4))

def low_friction():
    m,d=start()
    for geom in ('pad_left','pad_right'):
        m.geom(geom).friction[:]=[.02,.00001,.000001]
    return run(state=(m,d))

def verify():
    results=[run(),run(True)]
    pick,empty=results
    for case in results:
        if (case['warnings'] or case['unexpected'] or not case['resting_on_table'] or
                not (case['loop_error_mm']<.2 and case['max_tilt_deg']<1)):
            raise RuntimeError(case)
    if not (pick['lift_mm']>55 and pick['error_xy_mm']<2 and pick['both_pads_in_air_s']>2.5):
        raise RuntimeError(pick)
    if not (empty['lift_mm']<.5 and empty['max_xy_travel_mm']<.5 and empty['both_pads_in_air_s']==0):
        raise RuntimeError(empty)
    slippery=low_friction()
    if slippery['warnings'] or slippery['unexpected'] or slippery['lift_mm']>.5 or not slippery['resting_on_table']:
        raise RuntimeError(slippery)
    return dict(mujoco=mj.__version__,pick=pick,open_control=empty,low_friction=slippery)

def watch(opened):
    import time
    import mujoco.viewer as viewer
    model,data=start()
    with viewer.launch_passive(model,data,show_left_ui=False,show_right_ui=False) as window:
        window.cam.type=mj.mjtCamera.mjCAMERA_FIXED
        window.cam.fixedcamid=model.camera('overview').id
        beginning=time.perf_counter()
        def display(m,d,i):
            if i%32: return
            if not window.is_running(): return False
            window.sync()
            time.sleep(max(0,min(.025,beginning+d.time-time.perf_counter())))
        result=run(opened,display,(model,data))
        if result is not None: print(result)
        while window.is_running():
            window.sync()
            time.sleep(.04)

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description='MeArm V1 | MuJoCo simulation only')
    p.add_argument('--view',action='store_true',help='Open the 3D viewer')
    p.add_argument('--open',action='store_true',help='Keep pads apart in the viewer')
    p.add_argument('--report',type=Path,help='Write verification results to JSON')
    args=p.parse_args()
    if args.view:
        watch(args.open)
    else:
        info=verify()
        result=json.dumps(info,indent=2)
        print(result)
        if args.report: args.report.write_text(result+'\n',encoding='utf-8')
