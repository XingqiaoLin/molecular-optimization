import json
from pathlib import Path
M = json.loads(Path("/tmp/claude-1529/s/828461117017/scratchpad/mols.json").read_text())

PROPS = [("BBBP", "0.24", "0.79"), ("DRD2", "0.01", "0.13"),
         ("plogP", "−1.16", "0.44"), ("QED", "0.35", "0.45")]
GOALS = [("BBBP", "blood–brain barrier"), ("DRD2", "dopamine D2 activity"),
         ("plogP", "lipophilicity"), ("QED", "drug-likeness")]

g = []
a = g.append
a('<?xml version="1.0" encoding="UTF-8"?>')
a('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="1190" viewBox="0 0 1000 1190" '
  'font-family="Helvetica Neue, Helvetica, Arial, sans-serif">')
a('''<defs>
  <marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="#5B6B7C"/></marker>
  <style>
    .io{fill:#FDF5EA;stroke:#D9A864;stroke-width:2.5;}
    .goal{fill:#FBF0F0;stroke:#C77B7B;stroke-width:2.5;}
    .dec{fill:#EBF6EF;stroke:#5FA37C;stroke-width:2.5;}
    .sel{fill:#EAF1FA;stroke:#6E9BD2;stroke-width:2.5;}
    .prov{fill:#F5F6F8;stroke:#A4AEB8;stroke-width:1.5;stroke-dasharray:6 5;}
    .inner{fill:#FFFFFF;stroke:#5FA37C;stroke-width:1.5;}
    .h1{font-size:29px;font-weight:700;fill:#17222E;}
    .h2{font-size:23px;font-weight:700;fill:#17222E;}
    .b {font-size:21px;fill:#2B3A47;}
    .s {font-size:18px;fill:#55646F;}
    .xs{font-size:16px;fill:#6B7885;}
    .mono{font-family:'DejaVu Sans Mono',Consolas,monospace;font-size:16px;fill:#3A4753;}
    .ln{stroke:#5B6B7C;stroke-width:2.5;fill:none;}
  </style></defs>''')
a('<rect width="1000" height="1190" fill="#FFFFFF"/>')

# ---------------- ROW 1 : starting molecule + goal ----------------
a('<rect class="io" x="30" y="24" width="560" height="300" rx="12"/>')
a('<text class="h1" x="310" y="68" text-anchor="middle">Starting molecule</text>')
a(f'<g transform="translate(151,76) scale(0.70)">{M["src"]}</g>')
a('<text class="mono" x="310" y="308" text-anchor="middle">Cc1ncc(CO)c(/C=N\\O)c1O</text>')

a('<rect class="goal" x="610" y="24" width="360" height="300" rx="12"/>')
a('<text class="h1" x="790" y="68" text-anchor="middle">Optimization goal</text>')
a('<text class="s" x="790" y="100" text-anchor="middle">improve all four at once</text>')
y = 146
for code, desc in GOALS:
    a(f'<text class="b" x="632" y="{y}"><tspan font-weight="700" fill="#A33">&#8593;</tspan> '
      f'<tspan font-weight="700">{code}</tspan></text>')
    a(f'<text class="s" x="730" y="{y}">{desc}</text>')
    y += 36
a('<text class="xs" x="790" y="284" text-anchor="middle" font-style="italic">'
  'every property must improve;</text>')
a('<text class="xs" x="790" y="306" text-anchor="middle" font-style="italic">'
  'an average gain is not enough</text>')

a('<path class="ln" d="M 310 324 L 310 352" marker-end="url(#ar)"/>')
a('<path class="ln" d="M 790 324 L 790 352" marker-end="url(#ar)"/>')

# ---------------- ROW 2 : model ----------------
a('<rect class="dec" x="30" y="356" width="940" height="272" rx="12"/>')
a('<text class="h1" x="500" y="400" text-anchor="middle">Qwen3.5-4B vision–language model</text>')
a('<text class="b" x="500" y="432" text-anchor="middle">'
  'reads the structural drawing and the SMILES string together</text>')
for x, l1, l2 in ((56, "Image encoder", "frozen — not fine-tuned"),
                  (360, "24 Gated DeltaNet +", "8 gated attention layers"),
                  (664, "LoRA fine-tuning", "745,260 training examples")):
    a(f'<rect class="inner" x="{x}" y="452" width="280" height="96" rx="8"/>')
    a(f'<text class="h2" x="{x+140}" y="490" text-anchor="middle">{l1}</text>')
    a(f'<text class="s" x="{x+140}" y="520" text-anchor="middle">{l2}</text>')
a('<rect x="56" y="566" width="888" height="46" rx="8" fill="#FFFFFF" '
  'stroke="#5FA37C" stroke-width="1.5" stroke-dasharray="6 5"/>')
a('<text class="s" x="500" y="595" text-anchor="middle">'
  '<tspan font-weight="700">Comparison arm:</tspan> the same model trained without the image '
  '(SMILES only)</text>')
a('<path class="ln" d="M 500 628 L 500 656" marker-end="url(#ar)"/>')

# ---------------- ROW 3 : candidates ----------------
a('<rect class="sel" x="30" y="660" width="940" height="86" rx="12"/>')
a('<text class="h2" x="500" y="698" text-anchor="middle">'
  '20 candidate molecules generated per input</text>')
a('<text class="s" x="500" y="728" text-anchor="middle">'
  'the best one is selected by the property oracles</text>')
a('<path class="ln" d="M 500 746 L 500 774" marker-end="url(#ar)"/>')

# ---------------- ROW 4 : result ----------------
a('<rect class="io" x="30" y="778" width="940" height="320" rx="12"/>')
a('<text class="h1" x="250" y="822" text-anchor="middle">Optimized molecule</text>')
a('<text class="xs" x="950" y="810" text-anchor="end" font-style="italic">'
  'an actual result from our test set</text>')
a(f'<g transform="translate(62,838) scale(0.78)">{M["tgt"]}</g>')
a('<rect x="78" y="1050" width="18" height="18" rx="3" fill="#DBEFE2" stroke="#4E8C69"/>')
a('<text class="s" x="106" y="1065">new substituent added by the model</text>')

tx = 476
a(f'<text class="xs" x="{tx+10}" y="876">property</text>')
a(f'<text class="xs" x="{tx+300}" y="876" text-anchor="middle">start</text>')
a(f'<text class="xs" x="{tx+430}" y="876" text-anchor="middle">optimized</text>')
a(f'<line x1="{tx}" y1="890" x2="{tx+460}" y2="890" stroke="#C9B894" stroke-width="1.5"/>')
yy = 930
for code, s0, s1 in PROPS:
    a(f'<text class="b" x="{tx+10}" y="{yy}" font-weight="700">{code}</text>')
    a(f'<text class="b" x="{tx+300}" y="{yy}" text-anchor="middle">{s0}</text>')
    a(f'<text class="b" x="{tx+365}" y="{yy}" text-anchor="middle" fill="#8A97A2">&#8594;</text>')
    a(f'<text class="b" x="{tx+430}" y="{yy}" text-anchor="middle" font-weight="700" '
      f'fill="#2E7D52">{s1}</text>')
    yy += 38
a(f'<text class="h2" x="{tx+10}" y="1082" fill="#2E7D52">all four improved &#10003;</text>')

# ---------------- footer ----------------
a('<rect class="prov" x="30" y="1112" width="940" height="56" rx="10"/>')
a('<text class="xs" x="50" y="1136" font-weight="700" fill="#44515C">How the model was built</text>')
a('<text class="s" x="50" y="1159">Qwen3.5-VL-4B &#8594; pre-trained on molecular images '
  '&#8594; LoRA fine-tuned on 745,260 optimization examples</text>')
a('</svg>')

out = Path("/home/jarret/molecular-optimization/docs/figures/framework.svg")
out.write_text("\n".join(g))
print("wrote", out, len(out.read_text()), "bytes")
