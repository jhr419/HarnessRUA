"""Augment the unmodified shard merger's output from canonical decision receipts only."""
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

N=Path(__file__).resolve().parents[1]
H=N.parent.parent/'harness'
sys.path.insert(0,str(H/'scripts'))
import merge_st_shards as merge

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def csv_write(path,records):
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(records)

def average(data):
    values=[x for x in data if x is not None]
    return statistics.mean(values) if values else None

def frac(m,n):
    return m/n if n else None

def md(headers,rows):
    def cell(x):
        if x is None: return '—'
        if type(x) is float:return f"{x:.2f}"
        return str(x).replace('|','/')
    def line(values):
        return '|'+ '|'.join(map(cell,values))+'|'
    return '\n'.join([line(headers),line(['---']*len(headers)),*map(line,rows)])

def detail(rows):
    keys=list(rows[0])
    return md(keys,[[r.get(k) for k in keys] for r in rows])

def grid(rows,tiers,k,label):
    m={d['cell']:d.get(k) for d in rows}
    return md([label]+['T'+str(t) for t in tiers],
          [['S'+str(s)]+[m.get(f'S{s}_T{t}') for t in tiers] for s in range(4)])

def audit(row,full,queries,issues,video_index):
    cell,task=row['cell'],row['task']
    tier=int(cell[-1])
    geometry=tier!=0
    base=dict(cell=cell,task=task,episode_uid=row.get('episode_uid'))
    def check(ok,what):
        if not ok:issues.append(dict(**base,issue=what))
    if row['infra_crash']:
        row['geometry_tool']='triangulate' if geometry else 'off'
        return
    root=Path(row['bundle_path'])
    check(root==N/row['shard']/cell/'episodes'/row['episode_uid'],'bundle_location')
    s=read(root/'summary.json')
    native=read(root/'_result.json')
    d=native['details']['0']
    check(len(native['details'])==1 and d['layout_id']==0 and d['score']==row['native_score'] and 
          native['score']==row['native_score_percent'] and d['success']==row['objective_success'],'native_verdict')
    c=Counter()
    failures=Counter()
    controller=Counter()
    warnings=Counter()
    gap=peakgap=0
    obs={}
    previous=None
    latest=None
    curquery=None
    cmds=0
    branches=({'step':3,'open':1,'close':1},{'pose':8,'open':1,'close':1},
              {'grasp_at':5,'place_at':5,'push_along':7,'home':1},
              {'pick_place_at':9,'push_along':7,'home':1})[tier]
    limit=(150,60,30,20)[tier]
    for event in map(json.loads,(root/'events.jsonl').open()):
        kind=event['type']
        if kind=='EpisodeStartEvent':
            config=event['config']
            check(config.get('geometry_tool','off')==('triangulate' if geometry else 'off') and
                  config.get('perception_mode')=='obs' and config.get('seed')==0 and 
                  config.get('max_turns')==limit and config.get('timeout_s')==(2400,1500,1200,1200)[tier],
                  'start_config')
        elif kind=='StateEnterEvent' and event['state_id']=='DECIDE':
            obs=event['snapshot']
            check(not set(obs).intersection({'objects','layout','object_pose','depth','reward','score','success'}),'observation_keys')
            if geometry:
                check(obs.get('obs_seq')==c['steps'] and obs.get('queries_remaining')==2-gap and
                      obs.get('motion_turns_remaining')==limit-c['motion'],'budget_snapshot')
                check(obs.get('previous')==previous and len(obs.get('recent_history',[]))<=10,'history')
            else:
                check('queries_remaining' not in obs and 'obs_seq' not in obs,'t0_observation')
            cmds=0
        elif kind=='LLMCallEvent':
            c['calls']+=1
            c['input']+=event['prompt_tokens']
            c['output']+=event['completion_tokens']
            raw=event.get('raw_response',{})
            warnings.update(w['kind'] for w in raw.get('transport_warnings',[]))
            c['discarded_calls']+=int(bool(raw.get("response_discarded")))
            msgs=event.get('messages',[])
            if msgs:
                sysmsg=msgs[0].get('content','')
                check(('locate_3d' in sysmsg)==geometry,'prompt_isolation')
                h=manifest['system_prompts'][cell]['triangulate' if geometry else 'off']
                check(hashlib.sha256(sysmsg.encode()).hexdigest()==h,'prompt_hash')
                check(len(event.get('image_refs',[]))==3,'rgb_inputs')
        elif kind=='ActionEvent':
            if event.get('action')=='command':cmds+=1
            if event.get('action')=='receipt':
                c['low_steps']+=int(event['details'].get('result',{}).get('substeps',0))
        elif kind=='DecisionEvent':
            c['decisions']+=1
            r=event['details']['receipt']
            previous=r
            act=r.get('action')
            args=r.get('args')
            delta=r.get('control_steps',0)
            c["steps"]+=delta
            code=r.get('code')
            latest=act
            if act=='locate_3d':
                check(geometry,'unexpected_t0_locate_attempt')
                c['query_attempts']+=1
                c['query_steps']+=delta
                check(delta==0 and cmds==0,'query_motion')
                if code=='LOCATE_QUERY_LIMIT':
                    c['limit_errors']+=1
                    continue
                if not r.get('location'):
                    c['schema_errors']+=1
                    if geometry and r.get('queries_remaining')==1-gap:
                        c['queries']+=1
                        gap+=1
                        peakgap=max(peakgap,gap)
                    continue
                loc=r['location']
                c['queries']+=1
                gap+=1
                peakgap=max(peakgap,gap)
                check(loc.get('obs_seq')==obs.get('obs_seq')==c['steps'] and loc.get('capture_id')==str(c['steps']),'capture')
                results=loc.get('points',{'0':loc})
                size=len(results)
                check(1<=size<=4 and gap<=2,'batch_or_quota')
                good=0
                for label,result in results.items():
                    ok=result['status']=='accepted'
                    if ok:
                        good+=1
                        check(len(result['xyz_m'])==3 and result['parallax_deg']>=8 and result['ray_gap_mm']<=15
                              and max(result['residuals_px'].values())<=6,'gate_consistency')
                    else:
                        check(result['status']=='rejected' and 'xyz_m' not in result and result.get('code'),'dirty_reject')
                        failures[result.get('code','missing')]+=1
                c['points']+=size
                c['passed']+=good
                c['any']+=int(good>0)
                c['all']+=int(good==size)
                c['batched']+=int(size>1)
                c['partial']+=int(0<good<size)
                queries.append(dict(**base,turn=event['details']['turn'],obs_seq=loc['obs_seq'],
                                    n=size,passed=good,rejected=size-good,control_steps=delta,
                                    code=code,status=r['status']))
            elif act in branches and isinstance(args,list) and len(args)==branches[act] and args[0] in ('left','right'):
                c['motion']+=1
                if code and code!='SIMULATOR_END':
                    controller[code]+=1
                    c['physical_error_turns']+=1
                    c['zero_step_errors']+=int(delta==0)
                if delta>0:gap=0
            elif act=='stop':
                c['stops']+=1
            else:
                c['other']+=1
    check(c['motion']<=limit and peakgap<=2 and not c['query_steps'],'budget_invariant')
    check(c['input']==s['prompt_tokens'] and c['output']==s['completion_tokens'] and c['calls']==s['llm_calls'],'model_accounting')
    check(c['steps']==s['control_steps']==c['low_steps'],'step_totals')
    if geometry:
        check(c['motion']==s.get('motion_turns') and c['queries']==s.get('geometry_queries')
              and c['passed']==s.get('geometry_points_passed') and c['points']-c['passed']==s.get('geometry_points_rejected'),
              'geometry_accounting')
    check(row['incomplete_f4']==0,'missing_f4')
    for name in ('video_path','head','left_wrist','right_wrist'):
        path=Path(row[name])
        check(path.is_file() and path.stat().st_size>0,'video_missing_'+name)
        if path.is_file():
            video_index.append(dict(**base,view=name,path=str(path),bytes=path.stat().st_size,
                                expected_frames=(s['video']['frames'] if name=='video_path' else s['control_steps']+1)))
    row.update(geometry_tool='triangulate' if geometry else 'off',motion_turns=c['motion'],max_motion_turns=limit,
        geometry_queries=c['queries'],geometry_points_passed=c['passed'],geometry_points_rejected=c['points']-c['passed'],
        geometry_points=c['points'],geometry_queries_any_passed=c['any'],geometry_queries_all_passed=c['all'],
        query_pass_rate=frac(c['any'],c['queries']),point_pass_rate=frac(c['passed'],c['points']),
        points_per_query=frac(c['points'],c['queries']),multi_point_queries=c['batched'],partial_queries=c['partial'],
        query_control_steps=c['query_steps'],query_limit_errors=c['limit_errors'],query_schema_errors=c['schema_errors'],
        peak_queries_per_observation=peakgap,rejection_codes=json.dumps(failures,sort_keys=True),
        physical_error_codes=json.dumps(controller,sort_keys=True),physical_error_turns=c['physical_error_turns'],
        zero_step_errors=c['zero_step_errors'],decisions=c['decisions'],last_action=latest,
        transport_warnings=json.dumps(warnings,sort_keys=True),discarded_calls=c['discarded_calls'],
        receipts_sha256=sha(root/'events.jsonl'),verdict_sha256=sha(root/'_result.json'))
    if row['full_score']:tag='full_score'
    elif s['reason']=='consecutive_errors':tag='consecutive_errors'
    elif s['reason']=='Turn budget exceeded':tag='motion_budget'
    elif s['reason']=='simulator_end' and s['budget_exhausted']:tag='simulator_step_limit'
    elif s['budget_exhausted']:tag='wall_clock_budget'
    elif s['reason']=='stop':tag='model_stop'
    elif s['reason']=='simulator_end':tag='simulator_end'
    else:tag='other'
    row["termination_class"]=tag

def stats(sub):
    valid=[r for r in sub if not r['infra_crash']]
    def avg(k):return average([r.get(k) for r in valid])
    def total(k):return sum(r.get(k,0) for r in valid)
    q=total('geometry_queries')
    p=total('geometry_points')
    return dict(episodes=len(sub),valid=len(valid),mean_native_percent=avg('native_score_percent'),
                full_score_rate=avg('full_score'),objective_success_rate=avg('objective_success'),
                mean_motion_turns=avg('motion_turns'),mean_llm_calls=avg('llm_calls'),
                mean_geometry_queries=avg('geometry_queries'),
                query_pass_rate=frac(total('geometry_queries_any_passed'),q),
                all_points_query_pass_rate=frac(total('geometry_queries_all_passed'),q),
                point_pass_rate=frac(total('geometry_points_passed'),p),points_per_query=frac(p,q),
                query_use_rate=average([r['geometry_queries']>0 for r in valid]),
                mean_control_steps=avg('control_steps'),mean_tokens=avg('tokens'),
                mean_prompt_tokens=avg('prompt_tokens'),mean_completion_tokens=avg('completion_tokens'),
                mean_wall_clock_s=avg('wall_clock_s'),budget_exhausted_rate=avg('budget_exhausted'),
                infra_crash_rate=frac(len(sub)-len(valid),len(sub)),queries=q,points=p,passed=total('geometry_points_passed'),
                mean_episode_query_pass_rate=avg("query_pass_rate"),mean_episode_point_pass_rate=avg("point_pass_rate"))

def cells_for(tiers):return [f'S{s}_T{t}' for s in range(4) for t in tiers]
def aggregate(rows,cells):
    return [dict(cell=c,**stats([r for r in rows if r['cell']==c])) for c in cells]

if __name__=='__main__':
    stage=sys.argv[1]
    assert stage in ('phase2a','full')
    tiers=[1,2,3] if stage=='phase2a' else [0,1,2,3]
    target=N/'stage2a_summary' if stage=='phase2a' else N
    manifest=read(N/'FROZEN_MANIFEST.json')
    cells=cells_for(tiers)
    rows=merge.collect(N,manifest,cells)
    assert len(rows)==10*len(cells) and len({(r['task'],r['cell']) for r in rows})==len(rows)
    queries,issues,videos=[],[],[]
    for row in rows:
        audit(row,stage,queries,issues,videos)
    (target/"audit.json").write_text(json.dumps(dict(n=len(rows),issues=issues,stats=stats(rows)),indent=2)+'\n')
    csv_write(target/'episodes.csv',rows)
    csv_write(target/'queries.csv',queries)
    csv_write(target/'video_index.csv',videos)
    data=aggregate(rows,cells)
    csv_write(target/'matrix_summary.csv',data)
    note="分数为原生百分制。比率为 0–1，满分按 100 分计。通过率分别统计至少有一个有效点的查询数除以全部查询数，以及有效点数除以全部点数。分母为零记 —。除基础设施崩溃率按计划集数计，其余均值按有效集数计。"
    labels=[('mean_native_percent','平均原生分'),('full_score_rate','满分率'),('mean_motion_turns','平均运动轮数'),
            ('mean_llm_calls','平均模型调用'),('mean_geometry_queries','平均定位查询'),('query_pass_rate','查询通过率'),
            ('point_pass_rate','点通过率'),('points_per_query','平均点数 / 查询'),('mean_control_steps','平均控制步'),
            ('mean_tokens','平均 Token'),('mean_wall_clock_s','平均墙钟秒'),('budget_exhausted_rate','预算耗尽率'),
            ('infra_crash_rate','基础设施崩溃率')]
    grids=lambda g:['### '+label+'\n\n'+grid(g,tiers,k,label) for k,label in labels]
    main=['# GPT-6.3 Astra · medium · RoboDojo',note,*grids(data)]
    (target/'matrix_summary.md').write_text('\n\n'.join(main)+'\n')
    by=['# 两类任务与逐任务得分',note]
    dd=[]
    scores=[]
    for dim,tasks in manifest['dimensions'].items():
        g=aggregate([r for r in rows if r['task'] in tasks],cells)
        dd.extend(dict(dimension=dim,**v) for v in g)
        by+=['## '+dim,*grids(g)]
        for task in tasks:
            scores.append(dict(task=task,dimension=dim,**{r["cell"]:r["native_score_percent"] for r in rows if r["task"]==task}))
    by+=['## 逐任务原生分',md(['任务']+cells,[[v['task']]+[v[c] for c in cells] for v in scores])]
    csv_write(target/'by_dimension.csv',dd)
    csv_write(target/'task_scores.csv',scores)
    (target/'by_dimension.md').write_text('\n\n'.join(by)+'\n')
    print('episodes',len(rows),'infra',sum(r['infra_crash'] for r in rows),'issues',len(issues),
          'queries',len(queries),'videos',len(videos))

