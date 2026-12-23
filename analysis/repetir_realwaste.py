"""Repite la evaluación R13 del subconjunto RealWaste con fotos originales de UCI."""
import argparse,io,json,zipfile,hashlib,sys,csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from ia_clasificadora import pix,config
from r3train import make
from r4train import listen
from luz import safe_policy
from train_r8 import metrics
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-zip',type=Path,required=True);p.add_argument('--manifest-zip',type=Path,help='Paquete privado opcional; por defecto se usa el índice público RealWaste.');p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,default=R/'evidence/replica_RealWaste_R13.json');a=p.parse_args()
config(2);m=make().eval()
audit=json.loads((R/'evidence/Auditoria_manifiestos_R13.json').read_text())
assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==audit['checkpoint_sha256']
m.load_state_dict(torch.load(a.checkpoint,weights_only=True,map_location='cpu'),strict=True)
if a.manifest_zip:
 with zipfile.ZipFile(a.manifest_zip) as z:
  raw=z.read('real.ndjson')
  assert hashlib.sha256(raw).hexdigest()==audit['sources']['real']['sha256_manifest']
  entries=[r for r in map(json.loads,raw.splitlines()) if r['split']=='test']
else:
 with (R/'evidence/RealWaste_test_index.csv').open(newline='') as f:
  entries=[dict(row,label=int(row['label'])) for row in csv.DictReader(f)]
assert len(entries)==357
images=[]
with zipfile.ZipFile(a.source_zip) as z:
 for r in entries:
  b=z.read(r['path'])
  assert hashlib.sha256(b).hexdigest()==r['sha256'],'El contenido real no coincide con el manifiesto'
  with Image.open(io.BytesIO(b)) as im:images.append(pix(im))
x=torch.from_numpy(np.stack(images));y=torch.tensor([r['label'] for r in entries])
# El subconjunto RealWaste era el primero de la evaluación total; completar el último
# lote de 64 reproduce el tamaño de la llamada a ruido aleatorio de la evaluación original.
n=len(x);pad=(-n)%64
if pad:x=torch.cat((x,torch.zeros((pad,3,96,96),dtype=x.dtype)))
q=json.loads((R/'evidence/Metricas_R13.json').read_text());pol=q['policy'];out={}
with torch.inference_mode():
 for name in ('normal','atenuada','sin_luz_visible'):
  z,v,*_=listen(m,x,name);z=z[:n];v=v[:n];d=safe_policy((z/pol['temperature']).softmax(1),pol['normal_gate' if name=='normal' else 'degraded_gate'],v)
  observed=metrics(d,z.argmax(1),y);archived=q['comparison'][name]['R13']['RealWaste']
  out[name]={'observed':observed,'archived':archived,'exact_match':observed==archived}
obj={'dataset':'RealWaste (Single, Iranmanesh, Raad, 2023), DOI: 10.24432/C5SS4G, CC BY 4.0','source_url':'https://archive.ics.uci.edu/dataset/908/realwaste','source_zip_sha256':hashlib.file_digest(a.source_zip.open('rb'),'sha256').hexdigest(),'test_images_verified_by_sha256':n,'model_checkpoint_sha256':audit['checkpoint_sha256'],'pytorch':torch.__version__,'results':out,'scope':'Reevaluación de la partición archivada de RealWaste con archivos descargados de UCI; no entrenamiento nuevo, no prueba independiente de nuevo dataset, no evaluación física.'}
a.out.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');print(json.dumps(obj,ensure_ascii=False,indent=2))
