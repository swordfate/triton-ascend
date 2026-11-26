"""Use only the short (1/4-round) panels to calibrate rates, then evaluate 16-round launches."""
import json
import sys
from pathlib import Path
from statistics import median

root=Path(sys.argv[1])
samples=list(map(json.loads,(root/'samples.jsonl').read_text().splitlines()))
old=list(map(json.loads,Path('results/clock75/card0_run1/samples.jsonl').read_text().splitlines()))
assert len(samples)==126

def metric(pairs):
    error=[100*abs(x/y-1) for x,y in pairs]
    return dict(median_us=median(x for x,y in pairs),mean_abs_pct=sum(error)/len(error),
                within10=sum(e<=10 for e in error),count=len(error))

summary={}
for op in ('load','store'):
    data={n:[r for r in samples if (r['op'],r['rounds'])==(op,n)] for n in (1,4,16)}
    assert all(len(rs)==21 for rs in data.values())
    rates=[]
    for pid in range(56):
        def delta(field):
            return median(r[field][pid] for r in data[4])-median(r[field][pid] for r in data[1])
        rates.append(delta('inner_ticks')/delta('outer_us'))
    assert min(rates)>0
    result=dict(short_panel_rates=rates)
    long=data[16]
    result['profiler_us']=median(r['prof_us'] for r in long)
    for name,estimate in [
            ('aiv_grid_span',lambda r:r['aiv_span_us']),
            ('aiv_max_program',lambda r:max(r['outer_us'])),
            ('inner_fixed100',lambda r:max(r['inner_ticks'])/100),
            ('inner_per_block',lambda r:max(t/f for t,f in zip(r['inner_ticks'],rates)))]:
        result[name]=metric([(estimate(r),r['prof_us']) for r in long])
    result['inner_vs_own_block']=metric([(t/f,outer) for r in long for t,f,outer in zip(r['inner_ticks'],rates,r['outer_us'])])
    prior=[r for r in old if (r['grid'],r['op'])==(56,op)]
    def prior_ticks(r):
        d=r['warp_duration_end_ticks'][::2]
        return [max(d[i:i+4]) for i in range(0,len(d),4)]
    tiers = [min((100,1650),key=lambda target:abs(target-rate)) for rate in rates]
    result['observed_tiers'] = tiers
    def at_tiers(ticks):
        return max(t/f for t,f in zip(ticks,tiers))
    result['inner_two_rates'] = metric([(at_tiers(r['inner_ticks']),r['prof_us']) for r in long])
    result['prior_grid56_two_rates'] = metric([(at_tiers(prior_ticks(r)),r['profiler_us']) for r in prior])
    result['prior_grid56_per_block']=metric([(max(t/f for t,f in zip(prior_ticks(r),rates)),r['profiler_us']) for r in prior])
    summary[op]=result
(root/'comparison.json').write_text(json.dumps(summary,indent=2))
for op,res in summary.items():
    print(op, 'rates', [round(f,1) for f in res['short_panel_rates']])
    print({k:v for k,v in res.items() if k!='short_panel_rates'})
