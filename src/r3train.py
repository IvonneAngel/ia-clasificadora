"""IA clasificadora R3: fotos reales de varias fuentes, separación agrupada y políticas de prueba."""
import argparse,csv,hashlib,json,random,statistics,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from ia_clasificadora import Nano,pix,sig,aug,config,fit_temperature,from_checkpoint,decisions,normalize
LABELS=("orgánico","inorgánico","retener")
FAMILIES=("restos","vegetación","fruta fresca","plástico","botellas sin material anotado","vaso/envase","bolsa multilámina","foam/EPS","cartón multicapa","vidrio","metal","papel/cartón","mezclado/desconocido","bandeja simulada")
PRIMARY={
  "Food Organics":("restos",0),"Vegetation":("vegetación",0),
  "Plastic":("plástico",1),"Glass":("vidrio",1),"Metal":("metal",1),
  "Cardboard":("papel/cartón",1),"Paper":("papel/cartón",1),
  "Textile Trash":("mezclado/desconocido",2),"Miscellaneous Trash":("mezclado/desconocido",2),
}
SIZE=96
SEED=822013
SP=("train","val","cal","test")
def make():
    n=Nano()
    n.binary=nn.Linear(192,3);n.material=nn.Linear(192,len(FAMILIES));return n
def preds(n,x):
    return torch.cat([n(normalize(a))[0] for a in x.split(64)])
def bar(x):return hashlib.sha256(x.encode()).hexdigest()
def element(name):
    return FAMILIES.index(name)
def aux(row):
    if row["source"]=="TrashNet":return row["family"]
    if row["source"]=="Open Images V7":
        if row["label"]==0:return "fruta fresca"
        return {"Coffee cup":"vaso/envase","Tin can":"metal","Bottle":"botellas sin material anotado","Plastic bag":"plástico","Drinking straw":"plástico"}[row["category"]]
    return {"Cáscara/restos":"restos","Bolsa botana":"bolsa multilámina","Vaso ramen":"vaso/envase",
            "Unicel":"foam/EPS","Vasos":"vaso/envase","Cartón multicapa":"cartón multicapa","Botellas":"plástico",
            "Mezclado":"mezclado/desconocido"}.get(row["family"],"plástico")
def load(a):
    total=defaultdict(list);record=defaultdict(list)
    ood={r["sha256"]:r["split"] for r in json.loads(a.base_ood.read_text())}
    base=json.loads((a.real/"particiones.json").read_text())["images"]
    core = dict(Counter(r["split"] for r in base))
    for s in tuple(SP)+("unknown",):
        x=np.load(a.real/(s+".npy"))
        for arr,r in zip(x,(r for r in base if r["split"]==s),strict=True):
            fam,y=PRIMARY[r["family"]]
            sp=ood[r["sha256"]] if s=="unknown" else s
            total[sp].append(arr)
            record[sp].append(dict(**{k:v for k,v in r.items() if k!="split"},source="RealWaste",family_aux=fam,label=y,
                             benchmark_core=(s=="test"),tag=r["family"]))
    manifests=[]
    for q in a.supplement:
        if not q.exists():continue
        for line in q.read_text().splitlines():
            r=json.loads(line)
            if not r.get("file") or r.get("split") not in SP:continue
            if not (q.parent/r["file"]).is_file():continue
            manifests.append((q.parent,r))
    sha={r["sha256"] for r in base}
    signatures=[]
    for root,r in sorted(manifests,key=lambda p:(p[1]["split"]!="test",p[1]["split"]!="cal",p[1]["split"]!="val",p[1]["file"])):
        if r["sha256"] in sha:continue
        img=Image.open(root/r["file"]);arr=pix(img)
        hs,cm=sig(Image.fromarray(arr.transpose(1,2,0)))
        # Training cannot borrow an image visually near a reserved frame; test has precedence.
        if any((hs^nh).bit_count()<=3 and max(abs(u-v) for u,v in zip(cm,nc))<=14 for nh,nc in signatures):continue
        signatures.append((hs,cm));sha.add(r["sha256"])
        r["family_aux"]=aux(r);r["tag"]=r["category"];r["benchmark_core"]=False
        record[r["split"]].append(r);total[r["split"]].append(arr)
    # Synthetic examples of empty/mixed are kept apart; not counted as real and not put in any metric split.
    synth=[]
    rng=np.random.default_rng(SEED)
    xx,yy=np.meshgrid(np.linspace(-1,1,SIZE),np.linspace(-1,1,SIZE))
    for z in range(225):
        base=rng.uniform(35,214,3).reshape(1,1,3)
        grad=(rng.uniform(-9,9)*xx+rng.uniform(-12,12)*yy+rng.uniform(0,17)*np.exp(-2*(xx**2+yy**2)))[...,None]
        noise=rng.normal(0,rng.uniform(.2,5),(SIZE,SIZE,1))
        im=np.rint(np.clip(base+grad+noise,0,255)).astype("uint8")
        synth.append(im.transpose(2,0,1))
    org=[i for i,r in enumerate(record["train"]) if r["label"]==0]; ino=[i for i,r in enumerate(record["train"]) if r["label"]==1]
    for z in range(125):
        bg=Image.fromarray(synth[z].transpose(1,2,0))
        pairs=[total["train"][int(rng.choice(org))],total["train"][int(rng.choice(ino))]]
        for k,pic in enumerate(pairs):
            s=int(rng.integers(31,55)); view=Image.fromarray(pic.transpose(1,2,0)).resize((s,s))
            view=view.rotate(float(rng.uniform(-45,45)),expand=True,fillcolor=(0,0,0))
                # Two positioned cut-outs; visible border/overlap makes these simulations, not real pairs.
            x=int(rng.integers(1,25))+k*30;y=int(rng.integers(5,36))
            bg.paste(view,(x,y))
        synth.append(np.array(bg).transpose(2,0,1))
    for i,x in enumerate(synth):
        total["train"].append(x)
        record["train"].append(dict(source="sintético",file=f"synth_{i:03d}",family_aux="bandeja simulada" if i<225 else "mezclado/desconocido",
                      label=2,tag="vacío sintético" if i<225 else "mezcla sintética",benchmark_core=False))
    out={}
    groups=defaultdict(set)
    for sp in SP:
        mm=record[sp]
        for r in mm:
            if r.get("group") is not None:groups[(r["source"],r["group"])].add(sp)
        x=torch.from_numpy(np.stack(total[sp]))
        y=torch.tensor([int(r["label"]) for r in mm]); f=torch.tensor([element(r["family_aux"]) for r in mm])
        out[sp]=(x,y,f,mm)
    assert not [x for x,v in groups.items() if len(v)>1],"Group leakage"
    return out
def prep_batch(x,train=False):
    d=x.float()/255
    if train:
        d=aug(d)
        if random.random()<.43:d=(d+torch.rand_like(d)*.034-.017).clamp(0,1)
        if random.random()<.28:
            n=len(d);x0=random.randint(5,78);y0=random.randint(5,78);z=random.randrange(8,19)
            d[:n//3,:,y0:y0+z,x0:x0+z]=d[:n//3,:,y0:y0+z,x0:x0+z].mean((2,3),keepdim=True)
    return d.sub_(.5).mul_(2.)
def metrics(pred,y):
    if not len(y):return {}
    mat=[[int(((y==a)&(pred==b)).sum()) for b in range(3)] for a in range(3)]
    f1=[]
    for a in range(3):
        tp=mat[a][a];n=int((y==a).sum()+(pred==a).sum())
        if n:f1.append(2*tp/n)
    accepted=pred<2; supported=y<2
    return dict(n=len(y),correct=int((y==pred).sum()),macro_f1=float(np.mean(f1)) if f1 else None,
      confusion=mat,known_n=int(supported.sum()),known_correct=int(((y==pred)&supported).sum()),
      retained=int((~accepted).sum()),accepted=int(accepted.sum()),false_routes=int(((y!=pred)&accepted).sum()),
      other_n=int((~supported).sum()),other_retained=int(((~supported)&(~accepted)).sum()))
def policy(p,thresholds):
    q,k=p.max(1);rejected=(k==2)|(q<torch.tensor(thresholds+[1.01])[k])
    return torch.where(rejected,torch.full_like(k,2),k)
def set_thresholds(p,y):
    q,k=p.max(1);ret=[]
    # Class decisions must have at least 22 calibration examples and at least 92% precision.
    for i in range(2):
        use=None
        for t in np.arange(.53,.991,.01):
            subset=(k==i)&(q>=t);n=int(subset.sum())
            if n>=22 and float((y[subset]==i).float().mean())>=.92:
                use=round(float(t),2);break
        ret.append(use if use is not None else 1.01)
    return ret
def report_slice(p,y,mask):return metrics(p[mask],y[mask])
def train(a):
    torch.manual_seed(SEED);random.seed(SEED); rr=load(a)
    a.out.mkdir(parents=True,exist_ok=True)
    src={}
    for k,(x,y,f,m) in rr.items():
        cp=defaultdict(Counter)
        for r in m:cp[r["source"]][r["tag"]]+=1
        src[k]={q:dict(v) for q,v in cp.items()}
    meta_rows=[dict(**r,split_seleccionado=s) for s,(_,_,_,nnn) in rr.items() for r in nnn]
    (a.out/"Particiones_R3.json").write_text(json.dumps(meta_rows,ensure_ascii=False,indent=0))
    print("FUENTES",json.dumps(src,ensure_ascii=False),flush=True)
    x,y,f,m=rr["train"]; vx,vy,vf,vm=rr["val"]
    m3=make()
    weights=torch.bincount(y,minlength=3).float().pow(-.65);weights=weights/weights.mean()
    fw=torch.bincount(f,minlength=len(FAMILIES)).float().clamp_min(8).pow(-.38);fw=fw/fw.mean()
    # Increase diversity relative to repeated landfill backgrounds without counting repeats as new photos.
    dm=torch.tensor([1.0 if r["source"]=="RealWaste" else .75 if r["source"] in ("sintético","TrashNet") else 2.8 if r["tag"] in ("cascara","Banana","unicel","maruchan","fideos_vaso","bolsa","papas-fritas","botana") else 1.3 for r in m])
    model=a.initial
    base,bm=from_checkpoint(model)
    if a.warm:
        b=base.state_dict();s=m3.state_dict()
        for k in s:
            if k.startswith("layers."):s[k]=b[k]
        m3.load_state_dict(s)
    # R3 standard is from scratch: R1 validation is retained as test reference only, not trained leakage.
    opt=torch.optim.AdamW(m3.parameters(),lr=(.0014 if a.warm else .003),weight_decay=.019)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=.00018)
    bs=80;hist=[]; winner=-1;best=-1.
    val_real_external=torch.tensor([r["source"]!="RealWaste" for r in vm])
    for ep in range(a.epochs):
        start=time.monotonic();m3.train();ls=0.
        for ix in torch.randperm(len(x)).split(bs):
            if len(ix)<2:continue
            opt.zero_grad(set_to_none=True);b,fm=m3(prep_batch(x[ix],True))
            l1=F.cross_entropy(b,y[ix],weight=weights,label_smoothing=.024,reduction="none")
            l2=F.cross_entropy(fm,f[ix],weight=fw,label_smoothing=.035,reduction="none")
            loss=((l1+.37*l2)*dm[ix]).mean()
            loss.backward();opt.step();ls+=float(loss.detach())*len(ix)
        sch.step();m3.eval()
        with torch.inference_mode():
            v=preds(m3,vx).argmax(1);st=metrics(v,vy);ext=metrics(v[val_real_external],vy[val_real_external])
        withExt=ext.get("macro_f1")
        value=st["macro_f1"]*.80+(withExt if withExt is not None else st["macro_f1"])*.20
        hist.append(dict(epoch=ep+1,loss=ls/len(x),val_core_macro=st["macro_f1"],val_new_macro=withExt,seconds=time.monotonic()-start))
        print(json.dumps(hist[-1]),flush=True)
        if value>best:best=value;winner=ep+1;sd={k:v.detach().clone() for k,v in m3.state_dict().items()}
    m3.load_state_dict(sd);m3.eval()
    cx,cy,_,cm=rr["cal"];tx,ty,_,tm=rr["test"]
    with torch.inference_mode(): cs=preds(m3,cx);ts=preds(m3,tx);ba=preds(base,tx)
    temp=fit_temperature(cs,cy); thresholds=set_thresholds((cs/temp).softmax(1),cy)
    t=policy((ts/temp).softmax(1),thresholds);s0=(ba/bm["temperature"]).softmax(1)
    _, pp, aa=decisions(s0,[z["threshold"] for z in bm["thresholds_by_class"]]);b=torch.where(aa,pp,torch.full_like(pp,2))
    masks={s:torch.tensor([r["source"]==s for r in tm]) for s in sorted({r["source"] for r in tm})}
    masks["RealWaste prueba binaria original"]=torch.tensor([r["benchmark_core"] for r in tm])
    probes={}
    for source,ms in masks.items():probes[source]={"base":report_slice(b,ty,ms),"r3":report_slice(t,ty,ms)}
    extrows=[]; exs=[]
    for fp in a.external:
        for r in csv.DictReader(fp.open(encoding="utf-8"),delimiter="\t"):
            extrows.append({k:v for k,v in r.items() if k!="file"})
            exs.append(pix(Image.open(fp.parent/r["file"])))
    if exs:
        with torch.inference_mode():
            bb=(preds(base,torch.from_numpy(np.stack(exs)))/bm["temperature"]).softmax(1)
            _,pb,ab=decisions(bb,[z["threshold"] for z in bm["thresholds_by_class"]]);base_e=torch.where(ab,pb,torch.full_like(pb,2))
            rrr=policy((preds(m3,torch.from_numpy(np.stack(exs)))/temp).softmax(1),thresholds)
        for r,u,v in zip(extrows,base_e,rrr):
            r.update(base=LABELS[u],r3=LABELS[v])
    results={}
    for tag in sorted({r["category"] for r in extrows}):
        rows=[r for r in extrows if r["category"]==tag]
        results[tag]={k:dict(n=len(rows),correctas=sum(z[k]==z["label"] for z in rows),
                             retenidas=sum(z[k]=="retener" for z in rows),
                             desvios=sum(z[k] not in (z["label"],"retener") for z in rows)) for k in ("base","r3")}
    cat={}
    for tag in sorted({r["tag"] for r in tm if r["source"]!="RealWaste"}):
        ms=torch.tensor([r["tag"]==tag and r["source"]!="RealWaste" for r in tm]);cat[tag]={"base":report_slice(b,ty,ms),"r3":report_slice(t,ty,ms)}
    metric=dict(torch=str(torch.__version__),epochs=hist,best_epoch=winner,params=sum(z.numel() for z in m3.parameters()),
            threshold=thresholds,inputs=[3,96,96],class_order=LABELS,temperature=temp,by_split_sources=src,probes=probes,
            by_new_category=cat,old_external_focus=results,old_external_images=extrows,warm_start=a.warm)
    w=a.out/"IA_clasificadora_R3.pt";torch.save(sd,w);metric["bytes"]=w.stat().st_size
    zz=make().eval();zz.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    durs=[]
    with torch.inference_mode():
        vs=normalize(tx[:1]);assert torch.equal(zz(vs)[0],m3(vs)[0])
        for _ in range(28):zz(vs)
        for _ in range(120):
            clk=time.perf_counter_ns();zz(vs);durs.append(1e-6*(time.perf_counter_ns()-clk))
    metric["cpu_bench"]={"threads":torch.get_num_threads(),"median_ms":statistics.median(durs),"p95_ms":float(np.percentile(durs,95))}
    (a.out/"Metricas_R3.json").write_text(json.dumps(metric,ensure_ascii=False,indent=2))
    print("FIN",json.dumps({k:metric[k] for k in ("params","bytes","probes","old_external_focus","cpu_bench")},ensure_ascii=False),flush=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real",type=Path,required=True);parser.add_argument("--base-ood",type=Path,required=True)
    parser.add_argument("--initial",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--supplement",nargs="*",type=Path,default=[])
    parser.add_argument("--external",nargs="*",type=Path,default=[])
    parser.add_argument("--warm",action="store_true");parser.add_argument("--epochs",type=int,default=16)
    a=parser.parse_args();config(2);train(a)
if __name__=="__main__":main()

