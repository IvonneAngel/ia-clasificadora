"""IA clasificadora R8: AlphaTrash + BDWaste targeted adaptation; preserved R5B/R6."""
import io, json, hashlib, zipfile, random, time, re
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from ia_clasificadora import pix,sig,fit_temperature,config
from r3train import make,FAMILIES
from r4train import prepared,listen,choose_threshold,macro
from luz import VIEWS,safe_policy
P=Path(__file__).resolve().parent
SEED=62417
ALL={}
def jload(p):return json.loads((P/p).read_text())
def zrows(arc, source, folder=False):
    img_ext={'.jpeg','.jpg','.png','.webp'}
    with zipfile.ZipFile(P/arc) as z:
      for n in sorted(z.namelist()):
        path=PurePosixPath(n)
        if path.suffix.lower() not in img_ext or '__MACOSX' in path.parts or path.name.startswith('._'):continue
        if z.getinfo(n).file_size>30_000_000:continue
        yield path,z.read(n)
def get(source):
    if source=='RealWaste':
        meta={r['file']:r for r in jload('real_particiones_original.json')['images']}
        mp={'Food Organics':(0,'restos'),'Vegetation':(0,'vegetación'),'Cardboard':(1,'papel/cartón'),'Paper':(1,'papel/cartón'),'Plastic':(1,'plástico'),'Glass':(1,'vidrio'),'Metal':(1,'metal'),'Miscellaneous Trash':(2,'mezclado/desconocido'),'Textile Trash':(2,'mezclado/desconocido')}
        for p,b in zrows('real.zip',source):
            if p.name not in meta:continue
            m=meta[p.name]
            if hashlib.sha256(b).hexdigest()!=m['sha256']:raise ValueError(p.name)
            if m['split']=='unknown':continue
            sp={'train':'train','val':'val','cal':'cal','test':'test'}[m['split']]
            label,f=mp[m['family']]
            yield p,b,sp,label,f,m['family']
    elif source=='AlphaTrash':
        mp={'organic':(0,'restos'),'metal':(1,'metal'),'paper':(1,'papel/cartón'),'plastic':(1,'plástico'),'plasic':(1,'plástico'),'general':(2,'mezclado/desconocido')}
        for p,b in zrows('alpha.zip',source):
            sp=next((s for s in ('train','val','test') if s in p.parts),None); k=p.parent.name.lower()
            if sp is None or k not in mp:continue
            l,f=mp[k]
            yield p,b,sp,l,f,k
    elif source=='Wikimedia R6':
        m=P/'commons/data.json'
        if m.exists():
            for r in json.loads(m.read_text()):
                p=PurePosixPath(r['file']); b=(P/p).read_bytes()
                if r.get('sha256')!=hashlib.sha256(b).hexdigest():continue
                yield p,b,r['split'],r['label'],r['family_aux'],r['tag']
    else:
        arc={'BDWaste plátano':'bd_banana.zip','BDWaste papa':'bd_potato.zip','BDWaste arroz':'bd_rice.zip'}[source]
        for p,b in zrows(arc,source):
            yield p,b,'test' if source.endswith('plátano') else 'train',0,'restos',source
def ingest():
    items=[]; ignored=Counter()
    for src in ('RealWaste','AlphaTrash','BDWaste plátano','BDWaste papa','BDWaste arroz','Wikimedia R6'):
      if src.startswith('BD') and not (P/('bd_'+{'plátano':'banana','papa':'potato','arroz':'rice'}[src.split()[-1]]+'.zip')).exists():continue
      for p,b,sp,y,f,tag in get(src):
        try:
          with Image.open(io.BytesIO(b)) as im:
            ar=pix(im)
        except (OSError,ValueError):ignored[src]+=1;continue
        a=hashlib.sha256(b).hexdigest()
        hh,c=sig(Image.fromarray(ar.transpose(1,2,0)))
        items.append((ar,dict(source=src,path=str(p),split=sp,label=y,family=f,tag=tag,sha256=a),hh,c))
      print('decoded',src,len(items),flush=True)
    # Keep original RealWaste partitions intact; scrub exact and very close cross-split candidates.
    # Give held-out observations precedence over train. Alpha's author split does not carry object IDs.
    items.sort(key=lambda x:({'test':0,'cal':1,'val':2,'train':3}[x[1]['split']],0 if x[1]['source']=='RealWaste' else 1,x[1]['path']))
    accepted=[]; exact=set(); idx=defaultdict(list); removed=Counter()
    for ar,r,h,c in items:
        if r['sha256'] in exact:removed[(r['source'],'exact')]+=1;continue
        ks=tuple((j,(h>>(16*j))&65535) for j in range(4))
        found=False
        for k in ks: # any <=3 differing bits share at least one 16-bit block
            if any((h^u).bit_count()<=3 and max(abs(a-b) for a,b in zip(c,v))<=12 for u,v in idx[k]):
                found=True;break
        if found and (r['source']!='RealWaste' or r['split']!='test'):
            removed[(r['source'],'perceptual')]+=1;continue
        accepted.append((ar,r)); exact.add(r['sha256'])
        for k in ks:idx[k].append((h,c))
    out=defaultdict(list)
    for ar,r in accepted:out[r['split']].append((ar,r))
    # Split Alpha val deterministically for model selection vs confidence, before training.
    val=out.pop('val')
    for ar,r in val:
        if r['source']=='AlphaTrash' and int(r['sha256'][:8],16)%2==0:
            r['split']='cal';out['cal'].append((ar,r))
        else:out['val'].append((ar,r))
    for k in out: out[k].sort(key=lambda a:(a[1]['source'],a[1]['path']))
    meta={s:[r for _,r in q] for s,q in out.items()}
    print('inventory', {s:dict(Counter(r['source'] for r in q)) for s,q in meta.items()},'removed',dict(removed),flush=True)
    (P/'manifest.ndjson').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for s,q in meta.items() for r in q))
    (P/'dedupe.json').write_text(json.dumps({f'{s}/{r}':n for (s,r),n in removed.items()},ensure_ascii=False))
    np.savez(P/'cache.npz',**{s:np.stack([a for a,_ in q]) for s,q in out.items()})
def load_data():
    src=np.load(P/'cache.npz');rows=defaultdict(list)
    for ln in (P/'manifest.ndjson').read_text().splitlines():
        r=json.loads(ln);rows[r['split']].append(r)
    return {s:(torch.from_numpy(src[s]), torch.tensor([r['label'] for r in rr]),torch.tensor([FAMILIES.index(r['family']) for r in rr]),rr) for s,rr in rows.items()}
def grouped(r,source=None,tag=None):
    return torch.as_tensor([(source is None or x['source']==source) and (tag is None or x['tag']==tag) for x in r])
def metrics(policy,raw,y):
    return {'n':len(y),'correct':int(((policy==y)&(policy<2)).sum()),'errors':int(((policy!=y)&(policy<2)).sum()),'held':int((policy==2).sum()),'forced_correct':int((raw==y).sum()),'matrix':[[int(((y==i)&(policy==j)).sum()) for j in range(3)] for i in range(3)]}
def baseline(d,v):
    cfg=jload(f'{d}/Metricas_{v}.json')
    m=make().eval();m.load_state_dict(torch.load(P/f'{d}/IA_clasificadora_{v}.pt',map_location='cpu',weights_only=True));return m,cfg
def train(resume=False):
    config(4); torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    data=load_data(); prior,c5=baseline('r5b','R5'); r6,c6=baseline('r6','R6')
    m=make();m.load_state_dict(prior.state_dict())
    x,y,f,rr=data['train']; vx,vy,_,v=data['val']
    ds=torch.tensor([1.3 if r['source']=='AlphaTrash' and r['label']==0 else (1.95 if r['source'].startswith('BDWaste') else 1.0) for r in rr])
    weights=ds*torch.tensor([1.35,.79,1.15])[y]
    opt=torch.optim.AdamW(m.parameters(),lr=.00040,weight_decay=.015)
    gen=torch.Generator().manual_seed(SEED+9); best=-1.; trace=[]
    prior.eval()
    for ep in range(0 if resume else 5):
        m.train(); st=time.monotonic(); total=0
        use=torch.multinomial(weights, n:=2500, replacement=True, generator=gen)
        for ix in use.split(64):
            xi=prepared(x[ix],True)
            z,az=m(xi)
            with torch.no_grad():p=prior(xi)[0]
            replay=torch.tensor([rr[int(i)]['source']=='RealWaste' for i in ix])
            dist=F.kl_div((z[replay]/2).log_softmax(1),(p[replay]/2).softmax(1),reduction='batchmean')*4 if replay.any() else z.new_tensor(0.)
            loss=F.cross_entropy(z,y[ix],label_smoothing=.018)+.17*F.cross_entropy(az,f[ix])+.32*dist
            opt.zero_grad(set_to_none=True);loss.backward();opt.step(); total+=float(loss.detach())*len(ix)
        m.eval(); out=listen(m,vx)[0].argmax(1); dim=listen(m,vx,'atenuada')[0].argmax(1)
        a=grouped(v,'AlphaTrash'); rw=grouped(v,'RealWaste'); org=a&(vy==0)
        value=.33*macro(out[rw],vy[rw])+.25*macro(out[a],vy[a])+.22*float((out[org]==0).float().mean())+.20*macro(dim[a],vy[a])
        row={'epoch':ep+1,'loss':total/n,'grade':value,'seconds':time.monotonic()-st,'sampled_unique':int(use.unique().numel())};trace.append(row);print(row,flush=True)
        if value>best:
            best=value; epoch=ep+1;torch.save(m.state_dict(),P/'IA_clasificadora_R8.pt')
    if resume:
        import ast
        trace=[ast.literal_eval(s) for s in (P/'run.log').read_text().splitlines() if s.startswith("{'epoch':")]
        assert len(trace)==5
        epoch=max(trace,key=lambda r:r['grade'])['epoch']
    m.load_state_dict(torch.load(P/'IA_clasificadora_R8.pt',weights_only=True));m.eval()
    cx,cy,_,cr=data['cal']; cz,cv,*_=listen(m,cx); temp=fit_temperature(cz,cy)
    idx=torch.arange(len(cy)); targ=(.93,.94)
    normal=choose_threshold((cz/temp).softmax(1),cy,cv,idx,min_precision=targ,min_unique=25)
    lv=[listen(m,cx,v) for v in VIEWS[1:-1]]
    low=choose_threshold(torch.cat([(z/temp).softmax(1) for z,*_ in lv]),cy.repeat(3),torch.cat([v for _,v,*_ in lv]),idx.repeat(3),min_precision=(.95,.96),min_unique=25)
    c8=dict(temperature=temp,normal_gate=[i['threshold'] for i in normal],degraded_gate=[i['threshold'] for i in low])
    xx,yy,_,tr=data['test']
    masks={'RealWaste':grouped(tr,'RealWaste'),'AlphaTrash':grouped(tr,'AlphaTrash'),'Alpha organicos':grouped(tr,'AlphaTrash','organic'),'BD platano':grouped(tr,'BDWaste plátano')}
    masks.update({f'Wikimedia {tag}':grouped(tr,'Wikimedia R6',tag) for tag in sorted(set(r['tag'] for r in tr if r['source']=='Wikimedia R6'))})
    masks.update({f'Alpha {tag}':grouped(tr,'AlphaTrash',tag) for tag in sorted(set(r['tag'] for r in tr if r['source']=='AlphaTrash')) if tag!='organic'})
    models=(('R5B',prior,c5),('R6',r6,c6),('R8',m,c8))
    res={}
    for view in VIEWS:
      res[view]={}
      for name,model,c in models:
        z,vis,*_=listen(model,xx,view);p=(z/c['temperature']).softmax(1)
        clamp='normal_gate' if view=='normal' else 'degraded_gate'
        dest=safe_policy(p,c[clamp],vis)
        res[view][name]={n:metrics(dest[g],z[g].argmax(1),yy[g]) for n,g in masks.items() if bool(g.any())}
      assert view!='sin_luz_visible' or all(a['held']==a['n'] for n in res[view].values() for a in n.values())
    d=dict(seed=SEED,selected_epoch=epoch,training=trace,inventory={s:dict(Counter(r['source'] for r in t[3])) for s,t in data.items()},parameters=sum(p.numel() for p in m.parameters()),calibration={'normal':normal,'low':low,'n':len(cy)},policy=c8,matrix=res)
    (P/'Metricas_R8.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
    for view in ('normal','atenuada','sin_luz_visible'):
        print(view,json.dumps(res[view],ensure_ascii=False),flush=True)
if __name__=='__main__':
    import sys
    if '--prepare-only' in sys.argv:ingest()
    elif '--eval-only' in sys.argv:train(resume=True)
    elif '--train-only' in sys.argv:train()
    else:ingest();train()
