"""Paired, diagnostic interventions on event 15. Never used for training."""
import numpy as np
import torch
from run_event15 import V
from event15_source import source,SHA
from semantic_t_eval import cohort,weights,predictor,MOTION
from semantic_r_speed import inputs,forward,windows,predict,extend,write_rows,confirm,t,S
from semantic_t_policy import infer,pose_bank,stack_inputs
from semantic_v_policy import prepare,policy
from semantic_s_policy import smooth
from diagnose_semantic_walk import rows
from rise_features import score,describe
from m_features import design,scale


def effects(base,post,cam,coef,a):
    z=stack_inputs(base,post,cam,np.zeros_like(post))
    parts=(z[...,1,:]-z[...,0,:])*coef
    delta=parts.sum(-1)+a["gate"]*a["swing"]
    return parts,delta


def alter(name,x,b):
    x,b=x.copy(),b.copy()
    if name=="outage":
        x[:,33:41]=0
    elif name in ("dx","dy","both","past_xy","past_dx","past_dy","recent_xy"):
        end=37 if name.startswith("past") else len(b[0])
        start=37 if name=="recent_xy" else 0
        lo,hi=(0,1) if name.endswith("dx") else (1,2) if name.endswith("dy") else (0,2)
        b[:,start:end,lo:hi]=0
    elif name=="mask_ankles":
        x[:,:,15:17]=0
    elif name=="mask_knees":
        x[:,:,13:15]=0
    elif name=="smooth":
        f=np.arange(69)
        x[0]=smooth(x[0],f,f*40000000,b[0,:,4]>0)
    elif name=="fixed_bottom":
        # Replace only box-centre y increments with the change needed for a fixed bottom.
        b[:,1:,1]=-.5*np.diff(b[:,:,3],axis=1)
    elif name=="clear_old_pose":
        x[:,5:26]=0
    elif name in ("jump_y","jump_xy","slow_y","slow_xy","jump_dx","pre_rise_y","rise_y"):
        # Counterfactuals only. Threshold in pixels per tick at 720p.
        steps=np.arange(69)-37
        jump=abs(b[0,:,1]*720)>20
        subset=jump if name.startswith("jump") else ~jump
        if name in ("pre_rise_y","rise_y"):
            subset=(steps<-21) if name=="pre_rise_y" else (steps>=-21)
        use=subset&(steps<0)
        lo,hi=(0,2) if name.endswith("_xy") else (0,1) if name=="jump_dx" else (1,2)
        b[0,use,lo:hi]=0
    elif name.startswith("mute_"):
        b[0,37+int(name[5:]),1]=0
    elif name not in ("original","no_visual","no_posture","no_gait","no_m4","no_n5",
                      "no_gate_head","no_base_vote","no_v5","no_expert","net_jump","net_slow","net_xy","net_y","net_x"):
        raise ValueError(name)
    return x,b


def replay(out,ref):
    _,e,d=source()
    proof,ids,events,X,B,skip=inputs()
    i=events.index(e)
    t.require(ids[i]==15 and skip[i]==5,"Event history changed")
    X,B=X[i:i+1],B[i:i+1]
    np.testing.assert_array_equal(X[0,5:],d["x"][6:])
    _,_,a,model,heads,_=cohort()
    release=t.read(V/"release.json")
    models,*aux=weights()
    seeds=ref["seeds"]
    t.require(a["seeds"]==proof["seeds"]==seeds==[m["training_seed"] for m in models],"Seeds")
    with np.load(MOTION/"safer.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        stamp=f["pts"][i]
        flow=f["flow"][i]
    np.testing.assert_allclose(stamp[5:],d["pts"][6:],rtol=0,atol=.001)
    stamps=stamp[np.arange(38)[:,None]+np.arange(32)]
    write_rows(out/"movement.csv",[dict(step=k-37,dx_px=1280*B[0,k,0],dy_px=720*B[0,k,1],
               camera_dx=flow[k,0],camera_dy=flow[k,1],inliers=flow[k,2]) for k in range(6,69)])
    torch.set_float32_matmul_precision("highest")
    nets=[predictor(m) for m in models]
    expected={(r["case"],int(r["seed"])):r for r in rows(V/"transition_details.csv")
              if r["arm"]=="V5" and int(r["event"])==15}
    audits,summary,traces=[],[],[]
    cases=("original","outage","dx","dy","both","past_xy","past_dx","past_dy","recent_xy",
           "fixed_bottom","mask_ankles","mask_knees","smooth","clear_old_pose",
           "no_visual","no_posture","no_gait","no_base_vote","no_m4","no_n5","no_expert","no_gate_head","no_v5")
    cases+=("jump_y","jump_xy","slow_y","slow_xy","jump_dx","pre_rise_y","rise_y",
            "net_jump","net_slow","net_xy","net_y","net_x")
    cases+=tuple(f"mute_{i}" for i in range(-30,0))
    for case in cases:
        x,b=alter(case,X,B)
        z,m=windows(x,b,"clean",0)
        u,v=torch.from_numpy(z).cuda(),torch.from_numpy(m).cuda()
        if case.startswith("net_"):
            # Intervene inside K3 alone. M4/N5/T4 and V5 still see original features.
            remap=dict(net_jump="jump_y",net_slow="slow_y",net_xy="past_xy",net_y="past_dy",net_x="past_dx")
            _,net_input=windows(*alter(remap[case],X,B),"clean",0)
            v=torch.from_numpy(net_input).cuda()
        v[...,2:4]=0
        logits=np.stack([net(u,v) for net in nets])
        raw=logits.argmax(-1)
        chain,signals=predict(z,m,logits,*aux[:2])
        parts=scale(design(describe(z,m)[0],"M4"),aux[0]["mu"],aux[0]["sd"])*aux[0]["beta"][1:]
        m4r=(parts.sum(1)+aux[0]["beta"][0]).clip(-3,3)
        if case=="no_m4":
            # Disable the M4 residual while retaining downstream N1, N2 and N5 rules.
            h=dict(aux[0],beta=np.zeros_like(aux[0]["beta"]))
            chain,signals=predict(z,m,logits,h,aux[1])
        stages,phase=extend(chain,signals,z,m,dict(head=aux[2]),38,[5])
        base=stages[-1].astype(int)
        original,post,cam=forward(x,b,[5],nets,aux,model)
        if case!="no_m4" and not case.startswith("net_"):
            np.testing.assert_array_equal(base,original)
        if case in ("original","outage"):
            with np.load(t.checked(S/"labels.npz",proof["files"]["labels.npz"])) as f:
                k="event_clean_0" if case=="original" else "event_pose_8"
                np.testing.assert_array_equal(base,f[k][-1][:,15,:])
        if case=="no_n5":
            base=stages[2].astype(int)
        if case=="no_expert":
            base=stages[0].astype(int)
        if case=="no_gate_head":
            base=raw
        if case=="no_visual":
            cam=np.zeros_like(cam)
        if case=="no_posture":
            post=np.zeros_like(post)
        bank=pose_bank(z,stamps,np.rint(stamps*1e6).astype(np.int64),m[...,4]>0)
        if case=="no_gait":
            bank["swing"][:]=np.nan
        coef=np.array(model["coef"]).copy()
        if case=="no_base_vote":
            coef[0]=0
        a={}
        t4=infer("T4",bank,base,post,cam,np.zeros(len(z)),coef,heads,a)
        term,margin=effects(base,post,cam,coef,a)
        np.testing.assert_array_equal(t4,np.where(a["sit"]>0,2,(margin>0).astype(int)))
        f=prepare(z,m,release)
        v5=policy("V5",t4,base,a["sit"],f,release) if case!="no_v5" else t4
        direct=score(f["direction"],release["direction"]).clip(-3,3)
        direction=.5*direct+f["legs"]+.5*np.where(base==1,1.,np.where(base==0,-1.,0.))
        for j,seed in enumerate(seeds):
            p=v5[j,6:]
            ms=40*confirm(p,1,32)
            if case in ("original","outage"):
                r=expected["clean" if case=="original" else "pose",seed]
                np.testing.assert_array_equal(v5[j,5:],list(map(int,(r["pre"]+" "+r["trace"]).split())))
                t.require(ms==int(r["ms"]),"Confirmation mismatch")
            traces.append(dict(case=case,seed=seed,pre=v5[j,5],ms=ms,walk8=(p[:8]==0).sum(),
                          sit8=(p[:8]==2).sum(),trace=" ".join(map(str,p))))
            if case not in ("original","outage"):
                continue
            for k in range(5,38):
                swings=bank["swing"][k]
                ok=(z[k,:,[11,12,15,16],3]>.5).all(0)
                audits.append(dict(case=case,seed=seed,step=k-6,tick=e["tick"]+k-6,
                    relative_ms=round(stamp[k+31]-e["start"],3),k3=raw[j,k],
                    k3_margin=logits[j,k,1]-logits[j,k,0],m4=chain[0,j,k],m4_delta=m4r[k],
                    m4_intercept=aux[0]["beta"][0],vertical=parts[k,:6].sum(),
                    angles=parts[k,6:18].sum(),horizontal=parts[k,18:24].sum(),
                    box_y=parts[k,24:30].sum(),xy_ratio=parts[k,30:].sum(),
                    rise_gate=signals[0,k],rise_expert=signals[1,k],phase=phase[0,k],
                    n1=chain[1,j,k],n2=chain[2,j,k],n5=base[j,k],sit=a["sit"][j,k],
                    bilateral=ok.sum(),span_ms=np.ptp(stamps[k,ok]) if ok.any() else 0,
                    amp=swings[0],anti=swings[1],periodic=swings[2],flips=swings[3],rms=swings[4],
                    gait_gate=a["gate"][k],swing=a["swing"][k],base_term=term[j,k,0],
                    posture_term=term[j,k,1],camera_term=term[j,k,2],margin=margin[j,k],
                    t4=t4[j,k],v5_eligible=int(t4[j,k]==2),knee=f["votes"][k,-1],
                    leg_logit=f["legs"][k],direction=direction[j,k],v5=v5[j,k]))
        sl=np.s_[:,6:14]
        summary.append(dict(case=case,**{key:int((values[sl]==0).sum()) for key,values in
            zip(("k3","m4","n2","n5","t4","v5"),(raw,chain[0],chain[2],base,t4,v5))},
            sit=int((v5[sl]==2).sum()),stand=int((v5[sl]==1).sum()),
            mean_ms=np.mean([r["ms"] for r in traces[-5:]]),
            strict=sum(r["ms"]<=300 and r["pre"]!=1 for r in traces[-5:])))
    t.require(summary[0]["v5"]==33 and summary[1]["v5"]==34,"Regression")
    write_rows(out/"decisions.csv",audits)
    write_rows(out/"interventions.csv",summary)
    write_rows(out/"traces.csv",traces)
    return dict(event=15,source=SHA,seeds=seeds,cases=len(cases),audited=len(audits))
