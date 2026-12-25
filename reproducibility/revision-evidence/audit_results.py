"""Recompute headline metrics and verify recorded selections; Python 3 standard library."""
import csv, json, statistics
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).parent/'evidence'
runs={p.name.split('_')[0]:p for p in (ROOT/'runs').iterdir() if p.is_dir()}
def records(run,name='round_metrics.csv'):
    with (runs[run]/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def masks(row):
    return set(row['selected_groups'].split(';'))
fixed={'patch_embed','norm','head','features.0.0','features.2.0','features.4.0'}
all_data={}
for run in ('E3A','E3B','E3C','E6A','E6B','E7G'):
    raw=records(run,'client_selection.csv')
    data={(int(x['round']),int(x['client'])):x for x in raw}
    nr=20 if run=='E7G' else 5
    assert len(data)==len(raw)==nr*5
    assert set(data)=={(r,c) for r in range(1,nr+1) for c in range(1,6)}
    totals=defaultdict(list)
    for (r,c),x in data.items():
        assert int(x['selected_bytes'])<=int(x['budget_bytes'])
        assert len(masks(x))==len(x['selected_groups'].split(';'))
        assert fixed|{f'features.6.{(r-1)%2}'} <= masks(x)
        totals[r].append(int(x['selected_bytes']))
    assert all(sum(v)==306658480 for v in totals.values())
    assert all(len(set(v))==(3 if run=='E6B' else 1) for v in totals.values())
    if run!='E6B': assert all(x==61331696 for v in totals.values() for x in v)
    print(run,'PASS',len(data),'client-rounds; mean selection ms',statistics.mean(float(x['selection_ms']) for x in raw))
    all_data[run]=data
for run in ('E3B','E3C'):
    pairs=[(masks(x),masks(all_data[run][k])) for k,x in all_data['E3A'].items()]
    print('E3A vs',run,'identical',sum(a==b for a,b in pairs),'mean Jaccard',statistics.mean(len(a&b)/len(a|b) for a,b in pairs))
for meth,group in [('FedAvg',['E1A','E7J','E7L']),('FedST',['E3A','E7I','E7K'])]:
    for tag,vals in [('best',[max(float(x['top1']) for x in records(k)) for k in group]),('final',[float(records(k)[-1]['top1']) for k in group])]:
        print(meth,tag,'mean',statistics.mean(vals),'sample SD',statistics.stdev(vals))
for run in ('E7G','E7H'):
    raw=records(run)
    assert len(raw)==20
    test=json.loads((runs[run]/'test_metrics.json').read_text(encoding='utf-8-sig'))
    assert test['test_samples']==3783
    assert abs(float(raw[test['selected_round']-1]['top1'])-float(test['validation_top1']))<1e-9
    print(run,'official test',test['test_top1'],'selected round',test['selected_round'])
    for target in (80,85,90,92):
        first=next(x for x in raw if float(x['top1'])>=target)
        print('target',target,'round',first['round'],'up MiB',first['cumulative_uplink_mb'],'total MiB',first['cumulative_total_mib'])
a,b=[records(k)[-1] for k in ('E7G','E7H')]
for name in ('cumulative_uplink_mb','cumulative_total_mib'):
    print(name,'reduction (%)',100*(1-float(a[name])/float(b[name])))
print('AUDIT PASSED. Byte logs and aggregate metrics verified; no wire-traffic or per-video inference audit is implied.')
