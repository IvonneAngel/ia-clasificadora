"""Comprobación de arquitectura y política de retención; requiere PyTorch, no usa fotos."""
import argparse,hashlib,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
import torch
from r3train import make
from r4train import listen
from luz import safe_policy
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,help='Archivo R13 obtenido con autorización; opcional.')
a=p.parse_args()
m=make().eval();assert sum(t.numel() for t in m.parameters())==37585
if a.checkpoint:
    audit=json.loads((R/'evidence/Auditoria_manifiestos_R13.json').read_text())
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==audit['checkpoint_sha256'],'El peso no coincide con el registro R13.'
    m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),strict=True)
policy=json.loads((R/'evidence/Metricas_R13.json').read_text())['policy']
with torch.no_grad():
    x=torch.zeros((2,3,96,96),dtype=torch.uint8)
    z,v,*_=listen(m,x,'sin_luz_visible')
    assert z.shape==(2,3)
    prob=(z/policy['temperature']).softmax(1)
    assert (safe_policy(prob,policy['degraded_gate'],v)==2).all()
print('OK: arquitectura 37585 parámetros, forma de salida y retención ante oscuridad sintética; no es una prueba de exactitud.', 'Checkpoint comprobado.' if a.checkpoint else 'Pesos aleatorios; no se ha comprobado R13.')
