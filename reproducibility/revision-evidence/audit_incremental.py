from pathlib import Path
import csv, json, math, collections, statistics, zipfile, hashlib
p=Path(__file__).resolve().parent
e=p/'evidence'
r=e/'runs'
def readcsv(f):
    with open(f, newline='', encoding='utf-8-sig') as h: return list(csv.DictReader(h))
def readjson(f): return json.loads(f.read_text(encoding='utf-8-sig'))
a,b=[r/s for s in ('E7E_HMDB51_FEDAVG_B05_K5_S42_R5','E7F_HMDB51_FEDST_B05_K5_S42_R5')]
aa,bb=[{x['video']:x for x in readcsv(z/'test_predictions.csv')} for z in (a,b)]
assert len(aa)==len(bb)==1530 and set(aa)==set(bb)
assert all(aa[k]['label']==bb[k]['label'] for k in aa)
pair=collections.Counter((int(aa[k]['correct_top1']),int(bb[k]['correct_top1'])) for k in aa)
assert pair=={(1,1):927,(0,0):423,(1,0):132,(0,1):48}
m,n=pair[1,0],pair[0,1]
pval=2*sum(math.comb(m+n,i) for i in range(min(m,n)+1))/2**(m+n)
assert math.isclose(pval,readjson(e/'analysis/e8_hmdb51_paired_test.json')['exact_two_sided_mcnemar_p'])
meta_a,meta_b=[readjson(z/'test_metrics.json') for z in (a,b)]
for k in ('test_manifest_sha256','class_index_sha256'): assert meta_a[k]==meta_b[k]
for data,meta in [(aa,meta_a),(bb,meta_b)]:
    for t in ['top1','top5']:
        assert abs(100*sum(int(x['correct_'+t]) for x in data.values())/1530-meta['test_'+t])<1e-9
d=r/'E10_STU_MASK_DIAGNOSTIC_G055_S42'
diag=[json.loads(l) for l in (d/'e10_mask_diagnostic.jsonl').read_text().splitlines() if l.strip()]
assert len(diag)==5 and len({x['client'] for x in diag})==5
cost=diag[0]['group_cost_bytes']
assert sum(cost.values())==111712556
def anchors(round_):
    return {'patch_embed','norm','head','features.0.0','features.2.0','features.4.0',f'features.6.{(round_-1)%2}'}
def jac(x,y): return len(x&y)/len(x|y)
by_g=collections.defaultdict(list)
# Enumerate feasible optional sets independently for each round-1 anchor.
required=anchors(1)
opt=sorted(set(cost)-required)
feasible=[]
for mask in range(1<<len(opt)):
    selected=required|{g for j,g in enumerate(opt) if mask>>j&1}
    feasible.append((sum(cost[g] for g in selected),selected))
for rec in diag:
    assert rec['group_cost_bytes']==cost and rec['round']==1
    for cm in rec['counterfactual_masks']:
        g=cm['gamma']; cap=cm['budget_bytes']; sels=cm['selections']
        best=max(c for c,s in feasible if c<=cap)
        for name,sel in sels.items():
            groups=set(sel['groups'])
            assert len(groups)==len(sel['groups']) and required<=groups
            assert sum(cost[k] for k in groups)==sel['bytes']==best
            if name!='random':
                scores=rec['stu_utility'] if name=='stu' else rec['magnitudes']
                assert math.isclose(sum(scores[k] for k in groups), max(sum(scores[k] for k in s) for c,s in feasible if c==best), abs_tol=1e-10)
        x,y,z=[set(sels[k]['groups']) for k in ('stu','magnitude','random')]
        by_g[g].append((x!=y,jac(x,y),jac(x,z)))
stats=[]
for g,rows in sorted(by_g.items()):
    stats.append(dict(gamma=g,client_rounds=len(rows),stu_mag_different=sum(x[0] for x in rows),mean_stu_mag_jaccard=statistics.mean(x[1] for x in rows),mean_stu_random_jaccard=statistics.mean(x[2] for x in rows)))
for s,row in zip(stats,readcsv(d/'e10_mask_summary.csv')):
    for key,value in s.items(): assert math.isclose(value,float(row[key]))

# Re-audit every actual logged matched-selection run in the reported total.
specs={'E3A':(5,1),'E3B':(5,1),'E3C':(5,1),'E6A':(5,1),'E6B':(5,3),
       'E7G':(20,1),'E7M':(5,1),'E11A':(5,1),'E11B':(5,3),'E11C':(5,3),
       'E13_STU':(5,1),'E13_MAGNITUDE':(5,1),'E13_RANDOM':(5,1),'E15A':(5,1),'E15B':(5,1)}
runs={('_'.join(x.name.split('_')[:2]) if x.name.startswith('E13_') else x.name.split('_')[0]):x for x in r.iterdir() if x.is_dir()}
provenance=readjson(e/'e13_e15_provenance.json')
assert len(provenance['files'])==20
for f in provenance['files']:
    blob=(e/f['path']).read_bytes()
    assert hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()==f['blob_sha']
actual={}
for run,(nr,distinct) in specs.items():
    f=runs[run]
    rows=readcsv(f/'client_selection.csv')
    assert len(rows)==nr*5
    assert {(int(x['round']),int(x['client'])) for x in rows}=={(rd,cl) for rd in range(1,nr+1) for cl in range(1,6)}
    metrics=readcsv(f/'round_metrics.csv')
    assert [int(x['round']) for x in metrics]==list(range(1,nr+1))
    rounds=[]
    for rnd in range(1,nr+1):
        rs=sorted([x for x in rows if int(x['round'])==rnd],key=lambda x:int(x['client']))
        assert len(rs)==5
        for x in rs:
            gs=x['selected_groups'].split(';')
            assert len(gs)==len(set(gs)) and anchors(rnd)<=set(gs)
            assert sum(cost[g] for g in gs)==int(x['selected_bytes'])<=int(x['budget_bytes'])
            assert math.isclose(float(x['selected_mb']),int(x['selected_bytes'])/1048576)
        total=sum(int(x['selected_bytes']) for x in rs)
        expected=247543420 if run.startswith('E13') else 306658480
        assert total==expected
        full=5*sum(cost.values())
        assert math.isclose(float(metrics[rnd-1]['downlink_mib_round']),full/1048576)
        assert math.isclose(float(metrics[rnd-1]['cumulative_total_mib']),rnd*(total+full)/1048576)
        assert math.isclose(float(metrics[rnd-1]['total_reduction_pct']),100*(1-(total+full)/(2*full)))
        assert len({int(x['selected_bytes']) for x in rs})==distinct
        assert math.isclose(sum(float(x['aggregation_weight']) for x in rs),1.0)
        assert math.isclose(total/1048576,float(metrics[rnd-1]['uplink_mb_round']))
        assert math.isclose(rnd*total/1048576,float(metrics[rnd-1]['cumulative_uplink_mb']))
        if distinct==1:
            assert all(int(x['selected_bytes'])==expected//5 for x in rs)
            if run.startswith(('E13','E15')):
                cap=50270650 if run.startswith('E13') else 61441905
                assert all(int(x['budget_bytes'])==cap for x in rs)
                assert all(math.isclose(float(x['budget_utilization']),expected/5/cap) for x in rs)
        rounds.append(dict(round=rnd,total_bytes=total,distinct_budgets=distinct,client_bytes=[int(x['selected_bytes']) for x in rs]))
    best=max(float(x['top1']) for x in metrics)
    if run.startswith(('E11','E13','E15')):
        ref='E3A' if run.startswith('E13') else 'E7M'
        assert readcsv(f/'partition_summary.csv')==readcsv(runs[ref]/'partition_summary.csv')
        summary=readjson(f/'summary.json')
        assert math.isclose(best,summary['best_top1'])
        assert math.isclose(summary['cumulative_total_mib'],float(metrics[-1]['cumulative_total_mib']))
        assert math.isclose(summary['cumulative_uplink_mb'],float(metrics[-1]['cumulative_uplink_mb']))
    actual[run]=dict(records=len(rows),cap_failures=0,anchor_failures=0,per_round=rounds,best_validation_top1=best,best_round=int(next(x['round'] for x in metrics if float(x['top1'])==best)),final_validation_top1=float(metrics[-1]['top1']),final_validation_top5=float(metrics[-1]['top5']))
total_records=sum(v['records'] for v in actual.values())
assert total_records==450
# Compare logged selection sets across independently trained E13 trajectories.
# Not a same-update causal comparison.
def masks(run):
    return {(int(x['round']),int(x['client'])):set(x['selected_groups'].split(';')) for x in readcsv(runs[run]/'client_selection.csv')}
stu=masks('E13_STU')
agreement={}
for mode in ('MAGNITUDE','RANDOM'):
    other=masks('E13_'+mode)
    assert stu.keys()==other.keys()
    agreement[mode.lower()]={'identical':sum(stu[k]==other[k] for k in stu),'mean_jaccard':statistics.mean(jac(stu[k],other[k]) for k in stu),'per_round':[{'round':rd,'identical':sum(stu[k]==other[k] for k in stu if k[0]==rd),'mean_jaccard':statistics.mean(jac(stu[k],other[k]) for k in stu if k[0]==rd)} for rd in range(1,6)]}
assert agreement['magnitude']['identical']==20 and agreement['random']['identical']==2
audit={'hmdb51':{'n':1530,'both_correct':927,'both_incorrect':423,'fedavg_only':132,'fedst_only':48,'exact_mcnemar_p':pval},
       'E10':{'client_updates':5,'counterfactual_selections_checked':105,'results':stats},
       'actual_client_round_records':total_records,'actual_selection_audits':actual,
       'E13_agreement':agreement,'E13_E15_provenance':provenance,
       'E11_provenance':{'E11A':'97c5ee6; GTX 1070 Ti','E11B':'fac9abf; Tesla T4','E11C':'cc50f09; T4 rounds 1-3, GTX 1070 Ti rounds 4-5; cross-GPU resume, not bitwise-equivalent, final runtime only covers last resume'}}
(e/'analysis/incremental_evidence_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('PASS: HMDB51 paired predictions, 105 E10 masks,',total_records,'actual selections')
for run in ('E11A','E11B','E11C','E13_STU','E13_MAGNITUDE','E13_RANDOM','E15A','E15B'):
    x=actual[run]
    print(run, 'best',x['best_validation_top1'],'round',x['best_round'],'final',x['final_validation_top1'],'records',x['records'])
