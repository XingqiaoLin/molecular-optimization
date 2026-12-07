import re, json, sys
from pathlib import Path
sys.path.insert(0,"scripts")
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
RDLogger.DisableLog("rdApp.*")

SRC = "Cc1ncc(CO)c(/C=N\\O)c1O"
TGT = "CCCN(CCC)Cc1cnc(C)c(O)c1/C=N\\O"
VALS = {"bbbp":(0.241,0.790), "drd2":(0.007,0.131), "plogp":(-1.163,0.444), "qed":(0.351,0.451)}

def draw(smi, w, h, hl=None):
    m = Chem.MolFromSmiles(smi)
    rdDepictor.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 3.0
    o.minFontSize = 22
    o.maxFontSize = 30
    o.addStereoAnnotation = False
    if hl:
        rdMolDraw2D.PrepareAndDrawMolecule(d, m, highlightAtoms=hl,
            highlightAtomColors={i:(0.86,0.94,0.88) for i in hl},
            highlightBonds=[b.GetIdx() for b in m.GetBonds()
                            if b.GetBeginAtomIdx() in hl and b.GetEndAtomIdx() in hl],
            highlightBondColors={b.GetIdx():(0.86,0.94,0.88) for b in m.GetBonds()
                            if b.GetBeginAtomIdx() in hl and b.GetEndAtomIdx() in hl})
    else:
        rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    s = d.GetDrawingText()
    inner = s[s.index(">", s.index("<svg")) + 1 : s.rindex("</svg>")]
    inner = re.sub(r"<\?xml.*?\?>", "", inner, flags=re.S)
    inner = re.sub(r"<rect[^>]*opacity:1\.0[^>]*fill:#FFFFFF[^>]*/>", "", inner)
    return inner

# atoms in TGT that are NOT part of the common core = the edit
ms, mt = Chem.MolFromSmiles(SRC), Chem.MolFromSmiles(TGT)
mcs = rdFMCS.FindMCS([ms, mt], timeout=20, ringMatchesRingOnly=True, completeRingsOnly=True)
core = Chem.MolFromSmarts(mcs.smartsString)
match = set(mt.GetSubstructMatch(core))
new_atoms = [a.GetIdx() for a in mt.GetAtoms() if a.GetIdx() not in match]
print("MCS atoms:", mcs.numAtoms, "| highlighted (new) atoms:", len(new_atoms))

src_svg = draw(SRC, 430, 300)
tgt_svg = draw(TGT, 470, 300, hl=new_atoms)
Path("/tmp/claude-1529/s/828461117017/scratchpad/mols.json").write_text(
    json.dumps({"src": src_svg, "tgt": tgt_svg, "n_new": len(new_atoms)}))
print("wrote mols.json")
