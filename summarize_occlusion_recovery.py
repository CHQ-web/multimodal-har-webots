"""Summarize tracking gaps, pose proxy quality, and challenge validation HAR."""
import json
from collections import Counter,defaultdict
import numpy as np
from baseline_eval_common import geometric_matches
from challenge_round2_common import ROOT,entries,gt_records,verify_file,rows,read_json,write_json,sha256
from run_occlusion_recovery import OUT,VARIANTS,track_source,build_inputs
from causal_occlusion_recovery import make_window


def pose_proxy(entries_val):
    # Simulator body anchors are evaluation-only proxies, not complete or
    # manually annotated human pose ground truth.
    counters={m:Counter() for m in ('full','recovered')}; by_class={m:defaultdict(Counter) for m in counters}
    for e in entries_val:
        name=e['scene']; path=OUT/'pose'/name/'poses.jsonl'; receipt=read_json(path.parent/'receipt.json')
        if sha256(path)!=receipt['output_sha256']: raise RuntimeError('Pose output changed')
        gt=gt_records(e); joints=defaultdict(dict)
        for r in rows(verify_file(e,'joints_gt.csv')):
            j=int(r['joint_id'])
            if j>=5 and int(r['visibility'])==2: joints[int(r['frame']),r['person_id']][j]=np.array([float(r['u']),float(r['v'])])
        pose=defaultdict(list)
        for r in map(json.loads,path.read_text(encoding='utf-8').splitlines()): pose[r['frame']].append(r)
        for f,pr in pose.items():
            g=gt[f]; tr=[{'box':np.array(x['box'])} for x in pr]
            for i,j,iou in geometric_matches(g,tr,.5):
                person=g[i]; visible=joints[f,person['person_id']]; scale=max(person['box'][3]-person['box'][1],1.); pred=pr[j]
                for mode in counters:
                    k=np.asarray(pred[mode]['keypoints']); s=np.asarray(pred[mode]['scores']); c=Counter({'matched_track_frames':1,'adequate_pose_frames':int(pred[mode]['valid_joints']>=6),'visible_body_anchor_slots':len(visible)})
                    for jid,xy in visible.items():
                        if s[jid]<.3: continue
                        c['observed_visible_anchor_slots']+=1; c['within_0_2_box_height']+=int(np.linalg.norm(k[jid]-xy)<=.2*scale)
                    counters[mode].update(c); by_class[mode][person['label']].update(c)
    def finalize(c):
        return {**dict(c),'adequate_pose_rate':c['adequate_pose_frames']/max(c['matched_track_frames'],1),'anchor_coverage':c['observed_visible_anchor_slots']/max(c['visible_body_anchor_slots'],1),'anchor_recall_proxy':c['within_0_2_box_height']/max(c['visible_body_anchor_slots'],1),'conditional_anchor_pck_proxy':c['within_0_2_box_height']/max(c['observed_visible_anchor_slots'],1)}
    return {m:{'aggregate':finalize(c),'per_class':{str(k):finalize(v) for k,v in by_class[m].items()}} for m,c in counters.items()}


def potential_labelled_windows(es):
    """Count eligible future training examples; do not train or emit tensors."""
    result={}; names=('Walking','Standing','Sitting')
    for threshold in (24,16):
        count=defaultdict(Counter)
        for e in es:
            tr,boxes,joints=build_inputs(e,'link','recovered'); gt=gt_records(e); labels={}
            for f,ts in tr.items():
                g=gt[f]
                for i,j,_ in geometric_matches(g,ts,.5): labels[f,ts[j]['track_id']]=(g[i]['person_id'],g[i]['label'])
            stride=8 if e['split']=='train' else 16
            for tid,bs in boxes.items():
                for f in range(min(bs)+31,max(bs)+1,stride):
                    w,err=make_window(bs,joints[tid],f,3,6,threshold)
                    if err: continue
                    a=[labels[k,tid] for k in range(f-31,f+1) if (k,tid) in labels]
                    if len(a)>=24 and (f,tid) in labels and len(set(a))==1: count[e['split']][names[a[0][1]]]+=1
        result[str(threshold)]={sp:{name:count[sp][name] for name in names} for sp in ('train','validation')}
    return result


def main():
    es=[v[360] for v in entries().values()]; val=[e for e in es if e['split']=='validation']; ps=read_json(OUT/'pose_recovery_summary.json'); lr=read_json(OUT/'link_receipts.json'); sel=read_json(OUT/'link_selection.json'); a=read_json(OUT/'action_metrics.json')
    pose_counts={}
    for split in ('development','train','validation'):
        total=Counter()
        for r in ps['scenes']:
            if split=='development' or r['split']==split: total.update(r['stats'])
        pose_counts[split]=dict(total)
    gaps=Counter()
    for e in es:
        tr=defaultdict(list)
        for f,tid,*b in track_source(e): tr[tid].append(f)
        for fs in tr.values(): gaps.update(b-a-1 for a,b in zip(sorted(fs),sorted(fs)[1:]) if b>a+1)
    quality=pose_proxy(val)
    table=[]
    for name in VARIANTS:
        for sp in ('validation','development'):
            r=a['groups'][name]['aggregate'][sp]; table.append({'variant':name,'split':sp,'eligible_person_frames':r['eligible_person_frames'],'matched_action_person_frames':r['matched_action_person_frames'],'coverage':r['action_coverage'],'coverage_aware_macro_f1':r['coverage_aware_macro_f1'],'wrong_person_rate':r['wrong_person_attribution_rate'],'gap_windows':r['gap_windows'],'per_class':r['coverage_aware_per_class']})
    log={'scope':'Development-only; no test; proxy anchors evaluated after inference','same_id_gap_histogram':{str(k):v for k,v in sorted(gaps.items())},'train_link_selection':sel['selected_max_gap'],'evaluated_link_gap':sel['evaluated_link_gap'],'links':sum(x['links'] for x in lr['entries']),'conflicts':sum(x['conflicts'] for x in lr['entries']),'pose_counts':pose_counts,'validation_pose_proxy':quality,'potential_labelled_challenge_windows':potential_labelled_windows(es),'comparison':table}
    write_json(OUT/'recovery_summary.json',log)
    print(json.dumps(log,indent=2),flush=True)
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    v=[r for r in table if r['split']=='validation']; x=np.arange(len(v)); fig,axes=plt.subplots(1,2,figsize=(12,4.8)); w=.35
    for j,(m,c) in enumerate((('coverage','#3876A3'),('coverage_aware_macro_f1','#32947E'))):
        bars=axes[0].bar(x+(j-.5)*w,[100*r[m] for r in v],w,color=c,label=m.replace('_',' ')); axes[0].bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
    axes[0].set(xticks=x,xticklabels=['Raw\nstrict','Link\nstrict','ROI\nstrict','ROI\ngap24','ROI\ngap16'],ylabel='Percent',title='Challenge validation action metrics'); axes[0].legend(fontsize=8); axes[0].set_ylim(0,100)
    counts=pose_counts['validation']; bars=axes[1].bar(['Full-frame RTMO','ROI fallback'],[counts['full_pose_adequate'],counts['recovered_pose_adequate']],color=['#738C9E','#33947D']); axes[1].bar_label(bars,padding=3); axes[1].set_ylim(0,counts['track_records']*1.1); axes[1].set(ylabel='Observed track records with >=6 joints',title='Validation pose availability')
    fig.tight_layout(); fig.savefig(OUT/'recovery_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)


if __name__=='__main__': main()
