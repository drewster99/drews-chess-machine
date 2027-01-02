import re,json,glob,os,sys
sys.path.insert(0,"/Users/andrew/cursor/drews-chess-machine/scripts"); import dcm_arch
# The writer's logged test-set line is parsed by the dashboard tracker's one pattern, never a copy here.
sys.path.insert(0,"/Users/andrew/cursor/drews-chess-machine/documentation/dashboards"); from _schema import CHECKPOINT_TEST_SETS as _TEST_SETS
L=os.path.expanduser("~/Library/Logs/DrewsChessMachine/"); M=os.path.expanduser("~/Library/Application Support/DrewsChessMachine/")
kv=lambda l,k:(m.group(1) if (m:=re.search(r"(?<![\w.])"+re.escape(k)+r"=([^\s)]+)",l)) else None)
def f(x,d=3):
    try: return f"{float(x):.{d}f}"
    except: return ""
RECORD=os.path.join(os.path.dirname(os.path.abspath(__file__)),"wide_pelo_record.json")
def wide(fn):
    # None when the file records no lichess-wide result (failed evaluation, or a file without test-set results).
    r=json.loads(dcm_arch.read_header(fn)[0]["__metadata__"].get("dcm_test_set_results","null") or "null")
    w=[s for s in (r or {}).get("sets",[]) if s.get("id")=="lichess-wide"]
    return (w[0]["pelo"],w[0]["nll"]) if w and w[0].get("pelo") is not None else None
def overwrite(out,step):
    # A pass that goes back to `step` overwrites what earlier passes logged from `step` on: keep only the latest.
    while out and out[-1][0]>=step: out.pop()
def rvs(lines):
    out=[]
    for l in lines:
        if "[LAYER-HEALTH] live" in l:
            s=int(kv(l,"trainerStep")); overwrite(out,s); out.append((s,kv(l,"rvMaxOverMedian").split("@")[0]))
    return out
def near(rv,s): return min(rv,key=lambda t:abs(t[0]-s))[1] if rv else ""
def dated(log,lines):
    # Prefix each line's HH:MM with its date: the log name gives the start day, a clock wrap adds a day.
    import datetime
    d=datetime.date(int(log[8:12]),int(log[12:14]),int(log[14:16])); last=""; out=[]
    for l in lines:
        t=l[:8]
        if re.match(r"\d\d:\d\d:\d\d",t):
            if last and t<last: d+=datetime.timedelta(days=1)
            last=t
        out.append(f"{d:%m-%d} {l[:5]}")
    return out
COLS=["wide pElo","NLL","pLoss","vLoss","pEnt","pD","gNorm","LR","mom","ms/step","rv max/med","buffer avg plies/game"]
def collect(logs,glob_,key):
    # One run's rows: {step: (time, {column: value})}, from its logs and its checkpoints' lichess-wide results.
    if isinstance(logs,str): logs=[logs]
    lines=[]; stamps=[]; segstart=[]
    for log in logs:
        ls=open(L+log,errors="replace").read().splitlines(); segstart.append(len(lines)); lines+=ls; stamps+=dated(log,ls)
    rv=rvs(lines)
    # Checkpoint files get thinned (1000-step files deleted, 10k kept), so every value read from a file is
    # recorded in wide_pelo_record.json and the record supplies the steps whose files are gone.
    rec=json.load(open(RECORD)); runrec=rec.setdefault(key,{})
    for fn in glob.glob(M+glob_):
        w=wide(fn)
        # The last step<N> in the name: a stem may itself hold one (file-every-block's "…-step0-latest").
        if w: runrec[str(int(re.findall(r"step(\d+)",os.path.basename(fn))[-1]))]=[w[0],w[1]]
    tmp=RECORD+".tmp"; json.dump(rec,open(tmp,"w"),indent=0,sort_keys=True); os.replace(tmp,RECORD)
    pe={int(s):tuple(v) for s,v in runrec.items()}
    # A step whose file was thinned before the record held it (R-elitecyc's 721k–789k) takes the lichess-wide
    # result its writer logged for that save ([CHECKPOINT] test sets trainer step N): the same evaluation of the
    # same weights, logged before the file was deleted. File values win where both exist (the log rounds to 0.1).
    # A later log's line for a step wins, as a later pass overwrites an earlier one's rows.
    logged={}
    for l in lines:
        if "test sets trainer step" in l and (m:=_TEST_SETS.search(l)): logged[int(m.group(1))]=(float(m.group(3)),float(m.group(2)))
    for s,v in logged.items(): pe.setdefault(s,v)
    rows={}
    for i,l in enumerate(lines):
        if "[REPLAY] step=" not in l: continue
        ts=kv(l,"trainerStep"); s=int(ts) if ts else int(kv(l,"step"))
        for k in [k for k in rows if k>s]: del rows[k]
        if s%1000==0 or int(kv(l,"step"))==1: rows[s]=(stamps[i],l)
    out={}; pg=pp=None
    for s in sorted(rows):
        st,l=rows[s]; g,p=int(kv(l,"games")),int(kv(l,"plies"))
        if pg is not None and g<pg: pg=pp=None   # a resumed segment restarts its feed counters
        apg=f"{(p-pp)/(g-pg):.1f}" if pg is not None and g>pg else ""
        pg,pp=g,p
        e=pe.get(s)
        out[s]=(st,dict(zip(COLS,[f(e[0],0) if e else "",f(e[1]) if e else "",f(kv(l,"pLoss")),f(kv(l,"vLoss")),f(kv(l,"pEnt")),
            kv(l,"pD") or "",f(kv(l,"gNorm")),kv(l,"lr") or "",kv(l,"mom") or "",f(kv(l,"ms"),0),near(rv,s),apg])))
    return out
def replay(logs,glob_,compare=None):
    # compare: (label, logs, checkpoint glob, record key) of a run whose checkpoints saw the same batches (batch
    # hashes match), so its row at the same trainer step sits beside this run's, metric by metric (owner
    # 2026-12-18: both models side by side in one table, never difference columns).
    mine=collect(logs,glob_,which)
    if not compare:
        print("| step | time | "+" | ".join(COLS)+" |"); print("|---:|---|"+"---:|"*len(COLS))
        for s,(st,v) in mine.items(): print(f"| {s:,} | {st} | "+" | ".join(v[c] for c in COLS)+" |")
        return
    cname,clogs,cglob,ckey=compare
    other=collect(clogs,cglob,ckey)
    print("| step | time | "+" | ".join(f"{c} | {cname} {c}" for c in COLS)+f" | {cname} time |")
    print("|---:|---|"+"---:|"*(2*len(COLS))+"---|")
    for s,(st,v) in mine.items():
        ot,ov=other.get(s,("",{}))
        print(f"| {s:,} | {st} | "+" | ".join(f"{v[c]} | {ov.get(c,'')}" for c in COLS)+f" | {ot} |")
def gui(logs,runid):
    if isinstance(logs,str): logs=[logs]
    lines=[]; stamps=[]
    for log in logs:
        ls=open(L+log,errors="replace").read().splitlines(); lines+=ls; stamps+=dated(log,ls)
    rv=rvs(lines); ticks=[]; stats=[]; promos=[]
    for idx,l in enumerate(lines):
        if "[TACTICAL-LICHESS] tick set=wide" in l:
            ts=int(kv(l,"step")); overwrite(ticks,ts); ticks.append((ts,float(kv(l,"pElo")),float(kv(l,"NLL"))))
        elif "[STATS]" in l and kv(l,"steps") and "ratio=(" in l: stats.append((int(kv(l,"steps")),(idx,l)))
        elif "Verdict: PROMOTED" in l: promos.append(idx)
    # last crossing of each 1000 (trainer rewinds on promotion)
    rows={}
    for i,(s,l) in enumerate(stats):
        for r in [r for r in rows if r>s]: del rows[r]
        k=s//1000
        if i and stats[i-1][0]//1000<k: rows[k*1000]=l
    def promos_by(i): return sum(1 for p in promos if p<i)
    print("| step | time | wide pElo (±500) | NLL | pLoss | vLoss | pEnt | pD | gNorm | ratio | self-play M pos/hr | train M pos/hr | buffer avg plies/game | new-game draw % | promotions | rv max/med |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in sorted(rows):
        li,l=rows[s]; t=[x for x in ticks if abs(x[0]-s)<=500]
        pe=f"{sum(x[1] for x in t)/len(t):.0f}" if t else ""; nl=f"{sum(x[2] for x in t)/len(t):.3f}" if t else ""
        sp=kv(l,"spRate"); tr=kv(l,"trainRate")
        comp=re.search(r"comp=\(games=\d+ lenG=([0-9.]+) lenP=[0-9.]+ W=[0-9.]+ D=([0-9.]+)",l)
        print(f"| {s:,} | {stamps[li]} | {pe} | {nl} | {f(kv(l,'pLoss'))} | {f(kv(l,'vLoss'))} | {f(kv(l,'pEnt'))} | {kv(l,'pD')} | {f(kv(l,'gNorm'))} | {kv(l,'cur')} | {f(int(sp.split('/')[0])/1e6,1) if sp else ''} | {f(int(tr.split('/')[0])/1e6,1) if tr else ''} | {comp.group(1) if comp else ''} | {f(float(comp.group(2))*100,1) if comp else ''} | {promos_by(li)} | {near(rv,s)} |")
which=sys.argv[1]
if which=="replay": replay(["dcm_log_20261008-094622.txt","dcm_log_20261010-122003.txt","dcm_log_20261010-211714.txt"],"Models/20261008-zlra-replay-step*.safetensors")
if which=="silu": replay(["dcm_log_20261008-125718.txt","dcm_log_20261009-163612.txt","dcm_log_20261009-213842.txt","dcm_log_20261010-082147.txt","dcm_log_20261010-111314.txt","dcm_log_20261010-211711.txt","dcm_log_20261014-214445.txt"],"Models/20261008-lrBsiluall-relcap-replay-step*.safetensors")
if which=="elite": replay("dcm_log_20261011-130546.txt","Models/20261011-zlra-elite-latest-step*.safetensors")
if which=="elitecyc": replay(["dcm_log_20261011-213940.txt","dcm_log_20261012-153015.txt","dcm_log_20261014-201112.txt","dcm_log_20261015-131635.txt","dcm_log_20261015-230809.txt","dcm_log_20261017-010300.txt","dcm_log_20261017-182142-2.txt","dcm_log_20261017-201253.txt","dcm_log_20261017-235728.txt","dcm_log_20261018-142539-2.txt","dcm_log_20261018-190000-2.txt","dcm_log_20261019-230139.txt","dcm_log_20261023-072629.txt","dcm_log_20261024-224808-2.txt","dcm_log_20261026-000416.txt","dcm_log_20261026-133117.txt","dcm_log_20261026-165556.txt","dcm_log_20261029-230847-2.txt","dcm_log_20261101-193002-2.txt","dcm_log_20261106-011055.txt"],"Models/20261011-zlra-elitecyc-latest-step*.safetensors")
if which=="hilr": replay("dcm_log_20261109-234535.txt","Models/20261109-zlra-elitecyc-hilr-latest-step*.safetensors")
if which=="fp32": replay("dcm_log_20261112-234508.txt","Models/20261112-zlra-elitecyc-fp32-latest-step*.safetensors")
if which=="fp32fix": replay(["dcm_log_20261114-003038.txt","dcm_log_20261114-154717.txt","dcm_log_20261116-011436.txt","dcm_log_20261119-191618.txt","dcm_log_20261121-164043.txt"],"Models/20261114-zlra-elitecyc-fp32fix-latest-step*.safetensors")
if which=="lsA": replay(["dcm_log_20261122-115904-2.txt","dcm_log_20261122-153853.txt"],"Models/20261122-lsmode-A-*step*.safetensors")
if which=="lsB": replay(["dcm_log_20261122-115904-3.txt","dcm_log_20261122-153923-2.txt"],"Models/20261122-lsmode-B-*step*.safetensors")
if which=="lsC": replay(["dcm_log_20261122-115904.txt","dcm_log_20261122-153923.txt"],"Models/20261122-lsmode-C-*step*.safetensors")
# Runs from R-mxrv on take their segment logs and checkpoint stem from the dashboard registry (one list, kept up to
# date there), not a copy here.
def registry_run(registry_key):
    reg=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../../documentation/dashboards/registry.json")))["runs"][registry_key]
    return [seg["log"] for seg in reg["segments"]], f"Models/{reg['out_model'].removesuffix('.safetensors')}-step*.safetensors"
if which=="mxrv": replay(*registry_run("rmxrv"))
if which=="file_every_block": replay(*registry_run("file_every_block"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="iyct": replay(*registry_run("iyct"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="iyct3": replay(*registry_run("iyct3"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="mxrv_lambda08": replay(*registry_run("mxrv_lambda08"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="mxrv_uniform": replay(*registry_run("mxrv_uniform"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="mxrv_lambda09": replay(*registry_run("mxrv_lambda09"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="mxrv_lambda095": replay(*registry_run("mxrv_lambda095"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="mxrv_ce_from_init": replay(*registry_run("mxrv_ce_from_init"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
if which=="k15": replay(*registry_run("k15"), compare=("R-mxrv",*registry_run("rmxrv"),"mxrv"))
# The 2x64 run is compared over its first segment only (to 41,407): after that it was restarted from game 0 twice, and its
# checkpoint names count each segment's own steps.
if which=="qeu8b1128_matched": replay(*registry_run("qeu8b1128_matched"), compare=("2x64",["dcm_log_20260702-095124.txt"],"Models/20260702-Qeu8-step*.safetensors","qeu8"))
if which=="dw7_4x64": replay(*registry_run("dw7_4x64"), compare=("1x128",*registry_run("dw7_1x128"),"dw7_1x128"))
if which=="dw7_1x128": replay(*registry_run("dw7_1x128"), compare=("4x64",*registry_run("dw7_4x64"),"dw7_4x64"))
if which=="unlik": replay(["dcm_log_20261122-235822.txt","dcm_log_20261124-181200.txt","dcm_log_20261126-155001.txt","dcm_log_20261127-192648.txt", "dcm_log_20261130-140213.txt"],"Models/20261123-zlra-elitecyc-unlik-latest-step*.safetensors")
if which=="anneal": replay("dcm_log_20261025-142424.txt","Models/20261025-zlra-elitecyc-anneal-latest-step*.safetensors")
if which=="elitefresh": replay(["dcm_log_20261012-153151.txt","dcm_log_20261014-201112-2.txt","dcm_log_20261017-145133.txt","dcm_log_20261017-201253-2.txt","dcm_log_20261017-235728-2.txt","dcm_log_20261018-142539.txt","dcm_log_20261018-190000.txt","dcm_log_20261019-230141.txt","dcm_log_20261023-072631.txt","dcm_log_20261024-224808-3.txt","dcm_log_20261028-213703.txt","dcm_log_20261029-230847.txt","dcm_log_20261101-193002.txt"],"Models/20261012-zlra-elitefresh-latest-step*.safetensors")
if which=="fixed": gui(["dcm_log_20261008-094623.txt","dcm_log_20261010-113351.txt","dcm_log_20261010-224411.txt","dcm_log_20261012-161833.txt","dcm_log_20261014-140421.txt","dcm_log_20261015-102200.txt","dcm_log_20261024-023842.txt"],"A2599216")
