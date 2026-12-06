"""Capture balanced back-to-back Pixel model timings for models already staged and validated."""
import argparse, hashlib, json, re, statistics, subprocess, time
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("session",type=Path)
parser.add_argument("tag")
parser.add_argument("blocks",type=int)
parser.add_argument("pairs",nargs="+",help="Comma-separated comparator,candidate")
args=parser.parse_args()
statefile=args.session/"session.json"
state=json.loads(statefile.read_text())
remote=state["remote"]
assert re.fullmatch(r"/data/local/tmp/cs521-dbnet-f16-\d{8}T\d+Z",remote)
assert re.fullmatch(r"[A-Za-z0-9_-]+",args.tag)
adb=["adb","-s",state["serial"]]
out=args.session/"paired"/args.tag
out.mkdir(parents=True,exist_ok=False)
def run(cmd,timeout=240):
    result=subprocess.run(cmd,capture_output=True,text=True,errors="replace",timeout=timeout)
    if result.returncode: raise RuntimeError(result.stdout+result.stderr)
    return result.stdout
def sha(path):
    with path.open("rb") as fp: return hashlib.file_digest(fp,"sha256").hexdigest()
for tmp in ["paired-a.f32","paired-b.f32"]:
    if tmp not in state["files"]: state["files"].append(tmp)
statefile.write_text(json.dumps(state,indent=2))
(out/"thermal-before.txt").write_text(run([*adb,"shell","dumpsys","thermalservice"]))
all_cases=[]
for i,pair in enumerate(args.pairs):
    left,right=pair.split(",")
    for name in (left,right):
        assert re.fullmatch(r"[A-Za-z0-9_-]+",name) and "fixture" in state["models"][name]
    # Alternate which model loads first, preventing a fixed context-order effect across reruns.
    reverse=(i%2==1)
    a,b=(right,left) if reverse else (left,right)
    stem=left+"-vs-"+right
    cmd=f"cd {remote} && ./paired-runner-verified --pair_expected_a={a}.f32 --pair_expected_b={b}.f32 --device={state['gpu']['uri']} --module={a}.vmfb --pair_b={b}.vmfb --function=dbnet --input=1x3x192x320xf32=@input.f32 --pair_blocks={args.blocks} --pair_warmups=4"
    raw=run([*adb,"shell",cmd],timeout=360)
    (out/(stem+".jsonl")).write_text(raw)
    rows=[json.loads(line) for line in raw.splitlines() if line.lstrip().startswith("{")]
    if len(rows)!=4*args.blocks+1 or rows[0].get("blocks")!=args.blocks: raise ValueError(raw[:3000])
    output_sha={}
    for arm,n in (("a",a),("b",b)):
        result=out/(stem+"-"+n+".f32")
        run([*adb,"pull",remote+"/paired-"+arm+".f32",str(result)])
        output_sha[n]=sha(result)
        if output_sha[n]!=state["models"][n]["fixture"]["sha256"]:
            raise ValueError("Paired runner output mismatch for "+n)
    avgs={left:[],right:[]}
    for block in range(1,args.blocks+1):
        samples={a:[],b:[]}
        for r in rows[1:]:
            if r["block"]==block:
                name=a if r["arm"]=="A" else b
                samples[name].append(r["elapsed_ns"]/1e6)
        if any(len(s)!=2 for s in samples.values()): raise ValueError(samples)
        for n,data in samples.items(): avgs[n].append(statistics.mean(data))
    differences=[x-y for x,y in zip(avgs[left],avgs[right])]
    relative=[100*(x-y)/x for x,y in zip(avgs[left],avgs[right])]
    case={"control":left,"candidate":right,"blocks":args.blocks,"arm_a":a,"output_sha256":output_sha,
          "median_block_mean_ms":{n:statistics.median(x) for n,x in avgs.items()},
          "paired_saving_ms":statistics.median(differences),"paired_saving_percent":statistics.median(relative),
          "candidate_wins":sum(d>0 for d in differences),"block_means_ms":avgs,"block_saving_ms":differences}
    print(stem, {k:case[k] for k in ("median_block_mean_ms","paired_saving_ms","paired_saving_percent","candidate_wins")}, flush=True)
    all_cases.append(case)
    (out/"summary.json").write_text(json.dumps(all_cases,indent=2))
(out/"thermal-after.txt").write_text(run([*adb,"shell","dumpsys","thermalservice"]))
