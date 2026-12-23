from pathlib import Path
import json,numpy as np,torch
from PIL import Image
from ia_clasificadora import config,pix
from r3train import make
from r4train import listen
from luz import safe_policy
P=Path(__file__).resolve().parent
config(2)
q=[r for r in map(json.loads,(P/'uc_eval.ndjson').read_text().splitlines()) if 'sha256' in r]
if not q:raise SystemExit('No se validaron fotos externas de UC')
def img(r):
 with Image.open(P/'uc'/r['file']) as a:return pix(a)
x=torch.from_numpy(np.stack([img(r) for r in q]))
out={}
for name,wp,cp in [('R12','r12/IA_clasificadora_R12.pt','r12/Metricas_R12.json'),('R13','IA_clasificadora_R13.pt','Metricas_R13.json')]:
 m=make().eval()
 m.load_state_dict(torch.load(P/wp,weights_only=True,map_location='cpu'))
 c=json.loads((P/cp).read_text())['policy']
 out[name]={}
 for s in ('normal','atenuada'):
  z,l,*_=listen(m,x,s);dest=safe_policy((z/c['temperature']).softmax(1),c['normal_gate' if s=='normal' else 'degraded_gate'],l)
  out[name][s]=dict(n=len(q),held=int((dest==2).sum()),bad_organic=int((dest==0).sum()),bad_inorganic=int((dest==1).sum()))
(P/'uc_external_R13.json').write_text(json.dumps(dict(source='UC Food Waste',images=q,results=out),indent=2))
print(json.dumps(out))
