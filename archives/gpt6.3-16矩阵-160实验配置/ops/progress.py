import collections, json
from pathlib import Path
from time import time
N=Path(__file__).resolve().parents[1]
manifest=json.loads((N/"FROZEN_MANIFEST.json").read_text())
def read(p):
    try:return json.loads(p.read_text())
    except (ValueError,FileNotFoundError):return {}
def tail(p):
    try:
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-16384))
            return f.read().decode('utf-8','replace')
    except OSError:return ""
def stream(e):
    try:
        for row in e.open():
            try:yield json.loads(row)
            except ValueError:pass
    except OSError:return
def active(p):
    e=p/'events.jsonl'
    calls=motions=queries=points=steps=0
    last='loading'
    err=collections.Counter()
    warnings=collections.Counter()
    for row in stream(e):
        if row['type']=='LLMCallEvent':
            calls+=1
            raw=row['raw_response']
            if raw.get('failure_kind'):err[raw['failure_kind']]+=1
            for v in raw.get('transport_warnings',[]):warnings[v['kind']]+=1
        if row['type']=='DecisionEvent':
            r=row['details']['receipt']
            last=r.get('action','?')
            steps+=r.get('control_steps',0)
            if last=='locate_3d':
                queries+=1
                loc=r.get('location')
                if loc:points+=len(loc.get('points',{0:loc}))
            elif last not in ('stop','invalid'):motions+=1
    return f"{p.name[-4:]} calls={calls} motion={motions} q={queries}/{points} steps={steps} last={last} errors={dict(err)}"
for shard,tasks in manifest["shards"].items():
    selected=[]
    pending=[]
    for cell in sorted((N/shard).glob("S?_T?")):
        summary=read(cell/'summary.json')
        if summary: selected.extend((cell.name,row) for row in summary['results'])
        for b in (cell/"episodes").glob("*"):
            if not b.is_dir():continue
            d=read(b/"summary.json")
            if d and not summary:selected.append((cell.name,d))
            if not d:
                t=max((q.stat().st_mtime for q in [b,b/'events.jsonl',b/'worker_stderr.log',b/'worker_stdout.log'] if q.exists()),default=0)
                pending.append((t,cell.name,b))
    counts=collections.Counter(c for c,d in selected)
    order=list(counts.keys())
    bad=[f"{c}/{d.get('task_id','?')}" for c,d in selected if d.get('infra_crash')]
    print(shard,'selected',len(selected),'crashes',len(bad),','.join(bad[-4:]), 'last_cells',[(c,counts[c]) for c in order[-3:]])
    if pending:
        last,cell,b=max(pending)
        print('  latest',cell,b.name.split('__')[1][:36],active(b),'activity_age_s',round(time()-last))
    logs=sorted((N/'logs').glob(f"*_{shard}_*.log"),key=lambda p:p.stat().st_mtime)
    if logs:
        log=logs[-1]
        print('  runner',log.name, (log.with_suffix('.exit').read_text().strip() if log.with_suffix('.exit').exists() else 'running'))
        if 'Traceback' in tail(log):print('  inspect traceback')
gpu=[]
for f in sorted((N/'logs').glob('*.gpu.csv')):
    for row in f.open():
        try:gpu.append(int(row.split(',')[1]))
        except (ValueError,IndexError):pass
print('peak MiB',max(gpu,default=None),'samples',len(gpu))

