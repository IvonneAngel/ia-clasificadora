import json,random,hashlib,time,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
import torch.nn.functional as F
from ia_clasificadora import pix,config,fit_temperature,sig
from r3train import make,FAMILIES
from r4train import prepared,listen,choose_threshold,macro
from luz import safe_policy
from train_r8 import metrics
P=Path(__file__).resolve().parent
config(4);torch.manual_seed(90157); rng=torch.Generator().manual_seed(90158)
prior=make().eval();prior.load_state_dict(torch.load(P/'r12/IA_clasificadora_R12.pt',weights_only=True,map_location='cpu'));m=make();m.load_state_dict(prior.state_dict())
oldcfg=json.loads((P/'r12/Metricas_R12.json').read_text())['policy']
src=sys.argv[1:] or ['real','alpha','thai','gd_clean','ivl_clean','psu_clean']
d=defaultdict(list);sha=set()
for key in src:
 rows=[json.loads(l) for l in (P/(key+'.ndjson')).read_text().splitlines()]
 mat=np.load(P/(key+'.npy'),mmap_mode='r')
 for a,r in zip(mat,rows,strict=True):
  if r['sha256'] in sha:continue
  sha.add(r['sha256']);d[r['split']].append((a,r))
assert all(d[k] for k in ('train','val','cal','test'))
assert len(d['train'])>=20000, f'No inicia: {len(d["train"])} de 20000 fotos aptas de entrenamiento'
def get(k):
 a,r=zip(*d[k]);return torch.from_numpy(np.stack(a)),torch.tensor([v['label'] for v in r]),torch.tensor([FAMILIES.index(v['family']) for v in r]),r
x,y,f,r=get('train'); vx,vy,_,vr=get('val')
inventory={k:dict(Counter(v['source']+' / '+v['tag'] for _,v in z)) for k,z in d.items()}
print(inventory,flush=True)
# A complete pass over every accepted training image, with a capped new-domain supplement.
idx=torch.tensor([i for i,w in enumerate(r) if w['source']=='Garbage Dataset PSU' and w['label'] in (0,2)])
opt=torch.optim.AdamW(m.parameters(),lr=.000047,weight_decay=.013)
best=-1; trace=[]
# Preserve R12's visual encoder and compute features for every distinct training input.
from luz import scenario
@torch.no_grad()
def frozen_feat(view):
 parts=[]
 for a in x.split(96):
  u=prior.layers(scenario(a,view).mul(2).sub(1))
  parts.append(torch.cat([u.mean((-1,-2)),u.amax((-1,-2))],1))
 return torch.cat(parts)
normal_feature=frozen_feat('normal');dark_feature=frozen_feat('atenuada')
with torch.no_grad(): ref=[prior.binary(normal_feature),prior.binary(dark_feature)]
m.eval()
opt=torch.optim.AdamW([*m.binary.parameters(),*m.material.parameters()],lr=.00019,weight_decay=.012)
oldmask=torch.tensor([q['source'] in ('RealWaste','AlphaTrash','Garbage Dataset PSU') for q in r],dtype=torch.bool)
weights=torch.tensor([1.0 if q['source'] in ('RealWaste','AlphaTrash') else (.45 if q['source']=='Garbage Dataset PSU' else .085) for q in r])
for ep in range(4):
 t=time.monotonic(); uses=torch.randperm(len(x),generator=rng);err=0
 for i in uses.split(128):
  a=normal_feature[i]; ad=dark_feature[i]; o=m.binary(a);od=m.binary(ad);aux=m.material(a); rp=oldmask[i];wt=weights[i]
  ce=F.cross_entropy(o,y[i],reduction='none',label_smoothing=.010)
  cd=F.cross_entropy(od,y[i],reduction='none',label_smoothing=.015)
  ca=F.cross_entropy(aux,f[i],reduction='none')
  kl=F.kl_div((o[rp]/2).log_softmax(1),(ref[0][i][rp]/2).softmax(1),reduction='batchmean')*4 if rp.any() else o.new_tensor(0.)
  kd=F.kl_div((od[rp]/2).log_softmax(1),(ref[1][i][rp]/2).softmax(1),reduction='batchmean')*4 if rp.any() else o.new_tensor(0.)
  loss=(wt*(.72*ce+.28*cd+.06*ca)).sum()/wt.sum()+1.2*kl+.65*kd
  opt.zero_grad(set_to_none=True);loss.backward();opt.step();err+=float(loss.detach())*len(i)
 raw=listen(m,vx)[0].argmax(1);low=listen(m,vx,'atenuada')[0].argmax(1);ax=torch.tensor([v['source']=='AlphaTrash' and v['label']==0 for v in vr])
 val=macro(raw,vy);org=float((raw[ax]==0).float().mean()) if ax.any() else val
 grade=.67*val+.15*org+.18*macro(low,vy)
 entry=dict(epoch=ep+1,total_views=2*len(x),unique_inputs=len(x),loss=err/len(x),macro_val=val,alpha_organic_raw=org,grade=grade,seconds=time.monotonic()-t)
 trace.append(entry);print(entry,flush=True)
 if grade>best:
  best=grade;torch.save(m.state_dict(),P/'IA_clasificadora_R13.pt')
m.load_state_dict(torch.load(P/'IA_clasificadora_R13.pt',weights_only=True));m.eval()
cx,cy,_,cr=get('cal');cz,cv,*_=listen(m,cx); temp=fit_temperature(cz,cy)
cal=torch.arange(len(cy)); caln=choose_threshold((cz/temp).softmax(1),cy,cv,cal,min_precision=(.93,.94),min_unique=25)
low=[listen(m,cx,view) for view in ('atenuada','sombra_lateral','tinte_calido')]
call=choose_threshold(torch.cat([(z/temp).softmax(1) for z,*_ in low]),cy.repeat(3),torch.cat([v for _,v,*_ in low]),cal.repeat(3),min_precision=(.95,.98),min_unique=25)
cfg=dict(temperature=temp,normal_gate=[a['threshold'] for a in caln],degraded_gate=[a['threshold'] for a in call])
xx,yy,_,tr=get('test')
fp=json.loads((P/'r8/Prueba_focal_R8.json').read_text())['anotacion_manual']
groups={'RealWaste':lambda r:r['source']=='RealWaste','AlphaTrash':lambda r:r['source']=='AlphaTrash','Alpha restos':lambda r:r['source']=='AlphaTrash' and r['label']==0,'Alpha plátano':lambda r:fp.get(r['path'])=='cáscara de plátano','TU restos':lambda r:r['source']=='TU Wien escena completa' and r['tag']=='organic','TU mezclas':lambda r:r['source']=='TU Wien escena completa' and r['tag']=='non-organic','TU fondo':lambda r:r['source']=='TU Wien escena completa' and r['tag']=='background','TU mezclas nuevas':lambda r:r['source']=='TU Wien escena completa' and r['tag']=='non-organic' and not r['known_capture'],'FLIC completa':lambda r:r['source']=='FLIC escena completa','UC mezclas externas':lambda r:r['source']=='UC Food Waste','PSU inorgánicos':lambda r:r['source']=='Garbage Dataset PSU' and r['label']==1,'PSU sobras revisadas':lambda r:r['source']=='Garbage Dataset PSU' and r['tag']=='restos revisados','PSU cáscaras exploratorias':lambda r:r['source']=='Garbage Dataset PSU' and r['tag']=='cáscara exploratoria','PSU mezclas revisadas':lambda r:r['source']=='Garbage Dataset PSU' and r['label']==2,'GD nuevos inorgánicos':lambda r:r['source']=='Garbage Dataset GD','TrashIVL nuevos inorgánicos':lambda r:r['source']=='TrashIVL'}
out={}
for view in ('normal','atenuada','sin_luz_visible'):
 out[view]={}
 for model,c,name in ((prior,oldcfg,'R12'),(m,cfg,'R13')):
  z,v,*_=listen(model,xx,view);b=safe_policy((z/c['temperature']).softmax(1),c['normal_gate' if view=='normal' else 'degraded_gate'],v); t={}
  if view=='sin_luz_visible':assert (b==2).all()
  for key,g in groups.items():
   a=torch.tensor([g(w) for w in tr])
   if a.any():t[key]=metrics(b[a],z[a].argmax(1),yy[a])
  out[view][name]=t
report=dict(training=trace,counts={k:len(z) for k,z in d.items()},inventory=inventory,policy=cfg,comparison=out,calibration=dict(normal=caln,degraded=call),params=sum(p.numel() for p in m.parameters()))
(P/'Metricas_R13.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False),flush=True)
