# Recompute the M9 per-op profile without report.py. Run from a checkout that has data/raw/m9-extras/.
import json,re,glob,collections
f=glob.glob('data/raw/m9-extras/m9-extras-prof-*.log')[0]
m=None;R={};B={};bad=[];pend=None
for l in open(f):
    if x:=re.match(r'prof model=(\S+) T=(\d)',l): m=(x[1],int(x[2]))
    elif l.startswith('state'):
        if 'throttled=0x0' not in l: bad.append(l)
    elif l.startswith('{"tool":"pinfer prof"'):
        r=json.loads(l);R[m+(r['test'],)]=r
    elif l.startswith('{'):
        r=json.loads(l);B[m+('pp512' if r['n_prompt'] else 'tg128',)]=r['avg_ts']
print(len(R),'records, throttle problems',len(bad), max(int(x) for x in re.findall(r'temp_mC=(\d+)',open(f).read())))
ops=['proj_gate_up','proj_down','proj_qkv','proj_o','attention','silu_mul','quantize_panels','qk_norm_rope_kv','head']
for test in('pp512','tg128'):
  print('\n',test,'ms per call/token; other=rest, unc=uncovered; ts check')
  print('%-16s T %8s'%('model','total')+''.join('%9s'%o[:8] for o in ops)+'    other   unc%  gemmGOP/s attn_eff')
  for (mo,t,te),r in R.items():
    if te!=test: continue
    k=1e3/r['hz']/r['tokens']; w=r['wall_ticks']*k
    d={o['name']:o['ticks']*k for o in r['ops']}
    g=[o for o in r['ops'] if o['name'].startswith('proj')]
    gt=sum(o['ticks'] for o in g)/r['hz'];gg=sum(o['ops'] for o in g)/gt/1e9
    a1=[o for o in R[(mo,1,te)]['ops'] if o['name']=='attention'][0]['ticks']; a=[o for o in r['ops'] if o['name']=='attention'][0]['ticks']
    print('%-16s %d %8.1f'%(mo[6:],t,w)+''.join('%9.2f'%d.get(o,0) for o in ops)+'%9.2f %6.2f %8.1f  %5.2f  ts=%.2f'%(sum(v for n,v in d.items() if n not in ops),100*(1-sum(d.values())/w),gg,a1/a/t,B[(mo,t,te)]))
