"""Freeze a verified task-4A mirror. Do not write to any other experiment."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import subprocess

R = Path.home()/"HarnessRUA-v05"
H = R / "harness"
B = R / "outputs/locate3d_mainline_smoke"
M = R / "outputs/robodojo_main_gpt63"
N = R / "outputs/robodojo_main_gpt63_locate3d"
qa = N / "qa"
rbd = Path.home()/"RoboDojo"
head = "e2453da810b89a86e91edc345ed7fb5600bcb275"
frozen = N/"FROZEN_MANIFEST.json"
assert not frozen.exists()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(folder,checksum):
    records={}
    for line in checksum.read_text().splitlines():
        h,k=line.split(maxsplit=1)
        p=folder/k
        assert p.is_file() and p.resolve().is_relative_to(folder)
        assert sha(p)==h,(p,'checksum mismatch')
        records[k]=h
    return records
def listing(file,folder,paths):
    file.write_text(''.join(sha(folder/k)+'  '+str(k)+'\n' for k in paths))
    return verify(folder,file)
def command(path,*args):
    return subprocess.check_output(args,cwd=path,text=True).strip()
def read(p):
    return json.loads(p.read_text())

policy=read(qa/'provenance.json')
assert policy["mac_head"]==head and policy["remote_mirror_no_git"] is True
assert not (R/".git").exists()
assert sha(qa/"mac.sha256")==sha(B/"qa/frozen.sha256")=="8e39304f22cdde2a1e7b153a35abc91729108389883c078b0a68de885f8889ed"
assert sha(qa/"support.sha256")=="e761357ff132b61947fb47d0bc86c4d2edbaae53604c438533fe44615c48c7c7"
files=verify(H,qa/"mac.sha256")
local=listing(qa/"5090.sha256",H,list(files))
support=verify(H,qa/"support.sha256")
support_5090=listing(qa/"support_5090.sha256",H,list(support))
assert len(files)==156 and len(support)==6 and local==files and support_5090==support
assert sha(qa/"mac.sha256")==sha(qa/"5090.sha256")
assert "668 passed, 1 skipped" in (qa/"mac_pytest.log").read_text()
assert "669 passed," in (B/"qa/5090_pytest.log").read_text()
assert "**Go" in (qa/"locate3d_mainline_verification.md").read_text()
assert sha(qa/"5090_pytest.log")==sha(B/"qa/5090_pytest.log")
assert sha(M/"FROZEN_MANIFEST.json")=="aca2ec37aacb66940288432a015fd4852fe41cdc09cbf635a2abb78dead5fa42"
assert sha(M/"episodes.csv")=="d317e4aa3bdcc13596f42ae0f874ab20d65d92571ad374474280773192f6fb3c"
old=read(M/"FROZEN_MANIFEST.json")
native=verify(rbd,qa/"native.sha256")
assert native==old["native_files_sha256"]
native_git={}
for name,expected in old["native_git"].items():
    path=rbd if name=="RoboDojo" else rbd/name
    native_git[name]=command(path,"git","rev-parse","HEAD")
    assert native_git[name]==expected
assert (rbd/'XPolicyLab/policy/HarnessRUA_ST').resolve()==H/'robodojo/HarnessRUA_ST'
shards={'shard_a':['stack_bowls','push_T','pack_objects_into_box','insert_tubes','plug_in_charger'],
        'shard_b':['hang_mugs','stack_blocks','deposit_coin','insert_key','build_tower']}
assert old['shards']==shards
assert all(not (N/k).exists() for k in shards)
dims=old['dimensions']
assert len(dims)==2 and all(len(x)==5 for x in dims.values())
assert set(sum(dims.values(),[]))==set(sum(shards.values(),[]))
rgb_paths=['FROZEN_MANIFEST.json','FROZEN_MANIFEST.sha256','episodes.csv','matrix_summary.csv','by_dimension.md']
rgb=list(csv.DictReader((M/'episodes.csv').open()))
assert len(rgb)==20 and len({(r['cell'],r['task']) for r in rgb})==20
for r in rgb:
    assert r['seed']==r['layout_id']=='0' and r['infra_crash']=='False' and r['cell'] in ('S3_T1','S3_T2')
    parent=Path(r['shard'])/r['cell']
    selected=next(x for x in read(M/parent/'summary.json')['results'] if x['task_id']==r['task'])
    assert selected['episode_uid']==r['episode_uid'] and not selected['infra_crash']
    bundle=parent/'episodes'/r['episode_uid']
    rgb_paths.append(str(parent/'summary.json'))
    rgb_paths.extend(str(bundle/name) for name in ('_result.json','summary.json','events.jsonl'))
rgb_digests=listing(qa/"rgb_reference.sha256",M,sorted(set(rgb_paths)))
ops=listing(qa/'ops.sha256',N,sorted(str(p.relative_to(N)) for p in (N/'ops').glob('*') if p.is_file()))
dry=read(B/'qa/dry_run/validation.json')
assert dry["total"]==160 and dry["triangulate"]==120 and dry["t0_off"]==40 and dry["validated"]
params=dict(old['parameters'],triangulation=True,geometry_tool="triangulate",
            geometry_tiers=[1,2,3],max_queries_per_motion=2,max_points_per_query=4,
            same_capture_only=True,query_debits_motion=False,query_control_steps=0,
            physical_step_refresh=True,model_calls_include_queries=True,score_feedback=False,
            segmentation=False,global_budget_overrides=False)
assert params["resume"] and params["llm_timeout_s"]==180 and params["timeout_s_T0_T3"]==[2400,1500,1200,1200]
assert params["max_turns_T0_T3"]==[150,60,30,20] and params["model"]=="gpt-6.3-astra"
snapshot=dict(
    frozen_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    git_head=head,mac_git_head=head,remote_mirror_no_git=True,remote_git_head=None,
    git_provenance=policy,branch="research/v0.5",remote_root=str(R),remote_output=str(N),
    actual_source="Verified task 4A working tree including uncommitted changes. Per-file hashes identify the experiment.",
    gate_4a={"decision":"GO","mac":"668 passed, 1 Linux-only skipped","5090":"669 passed",
             "mac_5090_equal":True,"prompt_check":"16 original hashes and identical suffix on 12 eligible cells",
             "artifacts":{p:sha(qa/p) for p in ('mac_pytest.log','5090_pytest.log','locate3d_mainline_verification.md','mac.sha256','5090.sha256','support.sha256')}},
    harness_files_sha256=files,support_sha256=support,verified_mac_5090_identical=True,sha256_by_host={"mac":files|support,"5090":local|support_5090},
    prompt_sha256=files['src/harness_rua/prompts/decide_matrix_robodojo.md'],
    system_prompts=read(qa/'prompt_compatibility.json'),native_git=native_git,native_files_sha256=native,
    ops_sha256=ops,baseline_dir=str(M),baseline_sha256=rgb_digests,
    shards=shards,dimensions=dims,parameters=params,tmux=['gpt63-l3d-a','gpt63-l3d-b'],
    phases={"phase2a":{"s_levels":[0,1,2,3],"t_levels":[1,2,3],"expected":120},
            "phase2b":{"s_levels":[0,1,2,3],"t_levels":[0],"expected":40}},
    retry_policy="After each phase one --resume --retry-crashes per affected shard only. Never rerun completed non-infrastructure episodes.",
    dry_run_4a=dry,execution_command_template="See ops/run.sh. No global timeout or motion override.",
    score_policy="Native score in percent per canonical episode. Display unresolved crashes separately, never count them as completed successes.",
    model_access="codex-cli via existing isolated 5090 session route, API variables unset; no credential files in snapshot.")
with frozen.open("x") as f:
    json.dump(snapshot,f,indent=2,ensure_ascii=False)
    f.write('\n')
(N/'FROZEN_MANIFEST.sha256').write_text(sha(frozen)+'  FROZEN_MANIFEST.json\n')
print('Frozen',sha(frozen),'files',len(files),'mac_head',head,'prompt',snapshot['prompt_sha256'])

