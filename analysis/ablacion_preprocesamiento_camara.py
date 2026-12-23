"""Ablación exploratoria en validación RealWaste; no usa prueba para seleccionar preprocesado."""
import argparse, csv, hashlib, io, json, sys, zipfile
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from ia_clasificadora import pix,config
from r3train import make
from r4train import listen
from luz import safe_policy
from simular_esp32_cam import aggregate
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-zip',type=Path,required=True);p.add_argument('--index',type=Path,default=R/'evidence/RealWaste_val_index.csv');p.add_argument('--out',type=Path,default=R/'evidence/ablacion_preprocesamiento_camara.json');a=p.parse_args()
 config(2);m=make().eval();checkpoint=R/'src/IA_clasificadora_R13.pt';audit=json.load(open(R/'evidence/Auditoria_manifiestos_R13.json'));assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==audit['checkpoint_sha256'];m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
 pol=json.load(open(R/'evidence/Metricas_R13.json'))['policy']
 with a.index.open(newline='') as f:rows=[dict(r,label=int(r['label'])) for r in csv.DictReader(f)]
 assert len(rows)==363
 methods={'original':[],'qvga_letterbox':[],'qvga_recorte_central':[],'qvga_estiramiento':[]}
 with zipfile.ZipFile(a.source_zip) as z:
  for r in rows:
   b=z.read(r['path']);assert hashlib.sha256(b).hexdigest()==r['sha256']
   with Image.open(io.BytesIO(b)) as im:
    im=im.convert('RGB');methods['original'].append(pix(im))
    camera=ImageOps.fit(im,(320,240),method=Image.Resampling.LANCZOS)
    buf=io.BytesIO();camera.save(buf,format='JPEG',quality=82,subsampling=2);buf.seek(0)
    with Image.open(buf) as c:
     c=c.convert('RGB')
     methods['qvga_letterbox'].append(pix(c))
     methods['qvga_recorte_central'].append(pix(c.crop((40,0,280,240))))
     methods['qvga_estiramiento'].append(np.asarray(c.resize((96,96),Image.Resampling.LANCZOS),dtype=np.uint8).transpose(2,0,1).copy())
 results={}
 with torch.inference_mode():
  for k,arr in methods.items():
   z,v,*_=listen(m,torch.from_numpy(np.stack(arr)),'normal');d=safe_policy((z/pol['temperature']).softmax(1),pol['normal_gate'],v)
   results[k]=aggregate([r['label'] for r in rows],d.tolist())
 obj={'scope':'Ablación exploratoria en validación RealWaste. No selección definitiva ni reentrenamiento; no prueba física. JPEG codificado en escritorio.','n':len(rows),'source':'RealWaste UCI CC BY 4.0 (DOI 10.24432/C5SS4G)','results':results}
 a.out.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');print(json.dumps(obj,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
