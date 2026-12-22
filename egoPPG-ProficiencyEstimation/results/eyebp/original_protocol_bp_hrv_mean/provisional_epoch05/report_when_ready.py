import json, subprocess, sys
from pathlib import Path
out = Path(__file__).resolve().parent
base = out.parents[3]
subprocess.run([sys.executable, '-B', str(base / 'tools/finalize_eyebp_table.py'), '--corpus', str(out), '--split-root', str(out.parent.parent / 'original_protocol_bp_mean'), '--method', 'bp_hrv', '--wait'], check=True)
p = out / 'proficiency_bp_hrv_metrics.json'
data = json.loads(p.read_text()); data.update(provisional=True, ego_epoch=15, exo_epoch=5, final_exo_epoch=15)
p.write_text(json.dumps(data, indent=2))
p = out / 'proficiency_bp_hrv_table.tex'
s = p.read_text().replace('\\textbf{Proficiency estimation on EgoExo4D.}', '\\textbf{PROVISIONAL: Ego epoch 15, Exo epoch 5.} Final Exo epoch-15 training is ongoing.')
p.write_text(s)
print(json.dumps(data['results'], indent=2), flush=True)
