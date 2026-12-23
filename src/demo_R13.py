"""Clasificación de prueba. Este programa NO acciona la compuerta."""
import argparse,json
from pathlib import Path
from PIL import Image
import torch
from ia_clasificadora import pix,config
from r3train import make
from r4train import listen
from luz import safe_policy
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('imagen',type=Path)
p.add_argument('--luz-degradada',action='store_true',help='Usa umbrales para luz degradada, sin alterar la imagen real.')
a=p.parse_args()
root=Path(__file__).resolve().parent
metricas=root/'Metricas_R13.json'
if not metricas.exists(): metricas=root.parent/'evidence'/'Metricas_R13.json'
info=json.loads(metricas.read_text())['policy']
config(2)
m=make().eval();m.load_state_dict(torch.load(root/'IA_clasificadora_R13.pt',map_location='cpu',weights_only=True))
with Image.open(a.imagen) as im:x=torch.from_numpy(pix(im))[None]
z,v,*_=listen(m,x)
prob=(z/info['temperature']).softmax(1)
thresholds=info['degraded_gate' if a.luz_degradada else 'normal_gate']
trial=int(safe_policy(prob,thresholds,v)[0])
print(json.dumps({'modo':'experimental, salida física desactivada','resultado_simulado':('orgánico','inorgánico','retener')[trial],
 'visible':bool(v[0]),'probabilidades':{k:float(prob[0,i]) for i,k in enumerate(('orgánico','inorgánico','retener'))}},ensure_ascii=False))
