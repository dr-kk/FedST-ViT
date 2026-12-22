"""Side-effect-free selector evaluation on a frozen local update; append only diagnostics."""
import json,math
from pathlib import Path
from selector_v5 import select_groups_matched
from selector_v4 import rotating_anchors
def log_mask_diagnostic(output_dir,round_id,client,utilities,magnitudes,costs,seed):
    full=sum(costs.values()); floor=sum(costs[g] for g in rotating_anchors(costs,round_id))
    records=[]
    for gamma in (.35,.4,.45,.5,.55,.60,.65):
        budget=int(gamma*full)
        if budget<floor:continue
        selections={}
        for mode,scores in [('stu',utilities),('magnitude',magnitudes),('random',utilities)]:
            selected,used=select_groups_matched(scores,costs,budget,round_id,mode=mode,seed=seed+1009*round_id+client-1)
            selections[mode]={'groups':sorted(selected),'bytes':int(used)}
        assert len({x['bytes'] for x in selections.values()})==1
        a=set(selections['stu']['groups']);b=set(selections['magnitude']['groups']);c=set(selections['random']['groups'])
        records.append({'gamma':gamma,'budget_bytes':budget,'selections':selections,
                        'stu_mag_identical':a==b,'stu_mag_jaccard':len(a&b)/len(a|b),
                        'stu_random_jaccard':len(a&c)/len(a|c)})
    payload={'round':int(round_id),'client':int(client),'group_cost_bytes':{g:int(c) for g,c in costs.items()},
             'stu_utility':{g:float(v) for g,v in utilities.items()},'magnitudes':{g:float(v) for g,v in magnitudes.items()},
             'counterfactual_masks':records}
    with (Path(output_dir)/'e10_mask_diagnostic.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(payload,allow_nan=False)+'\n')
