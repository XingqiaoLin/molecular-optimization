import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/eval_protocol"); sys.path.insert(0, "scripts")
from plausibility import IND_TASKS, load_feats, residuals
from mumo_property_oracles import canonical_smiles, extract_smiles
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
R = Path("/data/jarret/molecular_optimization")
C = Path("/data/jarret/molecular_optimization/cand_4c")
ref = load_feats([R/"aimnet2_feats_fixed"])
acc={}
for r in ref.values():
    for z_,e_ in zip(r["z"],r["e"]): acc.setdefault(int(z_),[]).append(float(e_))
means={z:float(np.mean(v)) for z,v in acc.items()}
cand = load_feats([C/"feats", C/"feats_all"]); cand.update({k:v for k,v in ref.items() if k not in cand})
res = residuals(cand, means)
rows={}
for line in (R/"test.jsonl").open():
    r=json.loads(line)
    if r["task"] in IND_TASKS and r["instr_setting"]=="seen": rows[r["id"]]=r
ids=sorted(rows)
preds={}
for sh in sorted((R/"ablation"/"real").glob("predictions_*.jsonl")):
    for line in sh.open():
        it=json.loads(line); preds.setdefault(it["id"],[]).append((it["beam"],it["prediction"]))
INF=float("inf")
slots=0; parsed=0; feat=0; uniq_per=[]; same=0; ndiff=0; allinf=0; ties=0
for i in ids:
    cs=[]
    for rank,txt in sorted(preds.get(i,[]),key=lambda x:x[0]):
        slots+=1
        raw=extract_smiles(txt); m=Chem.MolFromSmiles(raw) if raw else None
        smi=Chem.MolToSmiles(m) if m is not None else None
        if smi: parsed+=1
        rr=res.get(smi,INF) if smi else INF
        okf = smi is not None and cand.get(smi) is not None and cand[smi]["status"]=="ok"
        if okf and rr<INF: feat+=1
        cs.append((rank,smi,rr if okf else INF))
    if not cs: continue
    uniq_per.append(len({c[1] for c in cs if c[1]}))
    fin=[c for c in cs if c[2]<INF]
    if not fin: allinf+=1
    usable=[c for c in cs if c[2]<INF]
    vf = min(usable,key=lambda c:c[0]) if usable else min(cs,key=lambda c:c[0])
    rs = min(cs,key=lambda c:(c[2],c[0]))
    if vf[1]==rs[1]: same+=1
    else: ndiff+=1
print(f"beam slots              {slots}")
print(f"parsed to valid SMILES  {parsed}  ({100*parsed/slots:.1f}%)")
print(f"has usable 3D feature   {feat}  ({100*feat/slots:.1f}%)")
print(f"mean UNIQUE molecules per instance (of 20 beams): {np.mean(uniq_per):.2f}")
print(f"instances with zero featured candidates: {allinf}")
print(f"residual picks SAME molecule as valid_first: {same} ({100*same/(same+ndiff):.1f}%)")
print(f"residual picks a DIFFERENT molecule:        {ndiff} ({100*ndiff/(same+ndiff):.1f}%)")
