import sys, json, subprocess, hashlib
from pathlib import Path
session=Path(sys.argv[1])
root=session.parents[1]
statefile=session/"session.json"
state=json.loads(statefile.read_text())
candidates={"store-both":root/"storage"/"packed-both.vmfb"}
for site in ("neck68","head86","head89","both"):
    for tile in (16,64):
        candidates[f"c{tile}-{site}"] = root/"coop"/f"packed-{site}-coop-m{tile}.vmfb"
candidates["paired-runner-verified"]=root/"tools"/"paired-runner-verified"
def h(p):
    with p.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()
for name,src in candidates.items():
    expected=h(src)
    file=name+(".vmfb" if name!="paired-runner-verified" else "")
    remote=state["remote"]+"/"+file
    adb=["adb","-s",state["serial"]]
    if file not in state["files"]: state["files"].append(file)
    statefile.write_text(json.dumps(state,indent=2))
    subprocess.run([*adb,"push",str(src),remote],check=True,capture_output=True)
    received=subprocess.check_output([*adb,"shell","sha256sum",remote],text=True).split()[0]
    if received!=expected: raise ValueError(file)
    state.setdefault("staged_sha",{})[file]=expected
    if name=="paired-runner-verified": subprocess.run([*adb,"shell","chmod","755",remote],check=True)
    statefile.write_text(json.dumps(state,indent=2))
    print(name,received[:8],flush=True)
