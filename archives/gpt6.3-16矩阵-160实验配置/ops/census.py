"""Read-only stage census. Save exact initial selection before any infra retry."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

N=Path(__file__).resolve().parents[1]
manifest=json.loads((N/"FROZEN_MANIFEST.json").read_text())

def census(stage):
    phase=manifest['phases'][stage]
    planned=phase["expected"]
    out={}
    for key,tasks in manifest['shards'].items():
        for s in phase["s_levels"]:
            for t in phase["t_levels"]:
                cell=f"S{s}_T{t}"
                parent=N/key/cell
                path=parent/'summary.json'
                if not path.exists():
                    raise ValueError('Missing cell '+str(parent))
                data=json.loads(path.read_text())['results']
                assert sorted(r["task_id"] for r in data)==sorted(tasks)
                for row in data:
                    task=row['task_id']
                    assert (row["scaffolding_level"],row["tool_level"],row["episode_idx"])==(s,t,0)
                    assert type(row['infra_crash']) is bool
                    ident=key+'/'+cell+'/'+task
                    assert ident not in out
                    uid=row.get('episode_uid')
                    if not row['infra_crash']:
                        assert uid and row['seed']==row['layout_id']==0
                        assert row.get('geometry_tool','off')==("triangulate" if t else "off")
                        for video in list(row["videos"].values())+["video.mp4"]:
                            assert (parent/'episodes'/uid/video).stat().st_size>0
                    out[ident]=dict(uid=uid, infra_crash=row['infra_crash'], score=row.get('native_score_percent'),
                                   budget=row.get('budget_exhausted'), reason=row.get('reason'),
                                   calls=row.get('llm_calls'),steps=row.get('control_steps'))
    assert len(out)==planned
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=['phase2a','phase2b'])
    p.add_argument("watch",choices=['before','after','show'])
    args=p.parse_args()
    data=census(args.stage)
    infra=[k for k,d in data.items() if d['infra_crash']]
    affected=sorted({i.split('/')[0] for i in infra})
    path=N/"qa"/(args.stage+"_"+args.watch+".json")
    if args.watch=='after':
        before=json.loads((N/'qa'/(args.stage+'_before.json')).read_text())["episodes"]
        assert before.keys()==data.keys()
        for k,d in before.items():
            if not d['infra_crash']:
                assert d==data[k],(k,'normal result changed')
            else:
                assert (d['uid']!=data[k]['uid'] or d['uid'] is None),(k,'retry not executed')
    if args.watch!='show':
        if path.exists():
            assert json.loads(path.read_text())['episodes']==data
        else:
            with path.open("x") as f:
                json.dump(dict(phase=args.stage, utc=datetime.now(timezone.utc).isoformat(), 
                               infra_crashes=infra,affected=affected,episodes=data),f,indent=2)
    print(json.dumps(dict(phase=args.stage,plan=len(data),infra=len(infra),crash_keys=infra,affected=affected)))

