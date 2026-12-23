"""IA clasificadora: clasificador de una pieza, sin control físico."""
import argparse, hashlib, io, json, math, os, random, statistics, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F

CLASSES = ("orgánico", "inorgánico")
FAMILIES = ("Food Organics", "Vegetation", "Plastic", "Glass", "Metal")
OTHER = ("Cardboard", "Miscellaneous Trash", "Paper", "Textile Trash")
LABEL = (0, 0, 1, 1, 1)
SIZE = 96
SEED = 674381
M = Image.Resampling
def config(threads):
    torch.set_num_threads(max(1,min(threads,2)))
    torch.set_num_interop_threads(1)

class DW(nn.Module):
    def __init__(self,a,b,s):
        super().__init__()
        self.block=nn.Sequential(nn.Conv2d(a,a,3,s,1,groups=a,bias=False),nn.BatchNorm2d(a),nn.SiLU(),
                                 nn.Conv2d(a,b,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
        self.skip=(a==b and s==1)
    def forward(self,x):
        return self.block(x)+x if self.skip else self.block(x)

class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(3,24,3,2,1,bias=False),nn.BatchNorm2d(24),nn.SiLU(),
             DW(24,32,2), DW(32,32,1),DW(32,48,2),DW(48,48,1),DW(48,64,2),
             DW(64,64,1),DW(64,96,2),DW(96,96,1))
        self.dropout=nn.Dropout(.13)
        self.binary=nn.Linear(192,2)
        self.material=nn.Linear(192,len(FAMILIES))
    def forward(self,x):
        x=self.layers(x)
        x=self.dropout(torch.cat([x.mean((-1,-2)),x.amax((-1,-2))],1))
        return self.binary(x),self.material(x)

def pix(img):
    img=ImageOps.exif_transpose(img).convert("RGB")
    img=ImageOps.pad(img,(SIZE,SIZE),M.LANCZOS,color=(105,105,105))
    return np.array(img,dtype=np.uint8).transpose(2,0,1).copy()
def sig(img):
    z=np.asarray(img.convert("L").resize((9,8),M.BOX))
    bs=np.packbits((z[:,1:]>z[:,:-1]).reshape(-1)).tobytes()
    return int.from_bytes(bs,"big"), tuple(np.asarray(img.resize((1,1),M.BOX))[0,0].astype(int))
def prep(archive, out):
    # Never extract archives; read only matching JPEG members.
    out.mkdir(parents=True,exist_ok=True)
    uniq=set(); rec=[]; dupe=0
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            p=Path(name)
            if p.suffix.lower() not in (".jpg",".jpeg") or p.parent.name not in FAMILIES+OTHER:continue
            if z.getinfo(name).file_size>15_000_000:raise ValueError(name)
            raw=z.read(name); sha=hashlib.sha256(raw).hexdigest()
            if sha in uniq:dupe+=1;continue
            uniq.add(sha)
            with Image.open(io.BytesIO(raw)) as im:
                im=ImageOps.exif_transpose(im).convert("RGB")
                h,color=sig(im); arr=pix(im)
            rec.append((p.parent.name,p.name,sha,h,color,arr))
    if len(rec)<100:raise ValueError("Demasiado pocas fotos de RealWaste")
    par=list(range(len(rec)))
    def find(a):
        while par[a]!=a:
            par[a]=par[par[a]];a=par[a]
        return a
    def merge(a,b):
        x,y=find(a),find(b)
        if x!=y:par[y]=x
    supported=[k for k,r in enumerate(rec) if r[0] in FAMILIES]
    blocks={}
    for i in supported:
        family,name,*_=rec[i]
        block=int(Path(name).stem.rsplit("_",1)[-1])//8
        old=blocks.setdefault((family,block),i)
        merge(old,i)
    linked=0
    for k,i in enumerate(supported):
        h,color=rec[i][3:5]
        for j in supported[:k]:
            h2,c2=rec[j][3:5]
            if (h^h2).bit_count()<=4 and max(abs(color[s]-c2[s]) for s in range(3))<=12 and find(i)!=find(j):
                merge(i,j);linked+=1
    groups=defaultdict(list)
    for i in supported:groups[find(i)].append(i)
    rng=random.Random(SEED)
    g=list(groups.items());rng.shuffle(g);g.sort(key=lambda p:len(p[1]),reverse=True)
    splits=["train","val","cal","test"]
    natural=Counter(rec[i][0] for i in supported)
    ratios=(.66,.12,.10,.12)
    slots=[Counter() for _ in splits]
    assign={}
    # Group-stratified allocation with a family quota deficit score.
    for k,members in g:
        n=Counter(rec[i][0] for i in members)
        def cost(s):
            return sum((2*(slots[s][f]-natural[f]*ratios[s])*n[f]+n[f]**2)/max(1,natural[f]*ratios[s]) for f in n)
        s=min(range(4),key=cost);slots[s].update(n)
        assign.update({i:(splits[s],k) for i in members})
    manifests=[]; packed=defaultdict(list)
    for i,(fam,name,sha,h,c,img) in enumerate(rec):
        s,group=assign.get(i,("unknown",None))
        packed[s].append(img)
        manifests.append(dict(split=s,group=group,family=fam,file=name,sha256=sha))
    for s,img in packed.items():
        np.save(out/(s+".npy"),np.stack(img))
    meta=dict(seed=SEED,exact_duplicates_skipped=dupe,merged_groups=linked,
              groups=len(groups),images=manifests)
    (out/"particiones.json").write_text(json.dumps(meta,ensure_ascii=False,indent=1),encoding="utf-8")
    print(json.dumps(dict(copies=dupe,near_links=linked,counts=dict(zip(splits, slots)),unknown=len(packed["unknown"])),ensure_ascii=False),flush=True)

def aug(x):
    # Luz/color aleatorios por objeto, reflexión y rotación cenital libre.
    B=len(x);t=torch.rand(B)*2*math.pi;z=.78+torch.rand(B)*.25
    a,b=t.cos()*z,t.sin()*z;flip=torch.where(torch.rand(B)<.50,-1.,1.)
    tr=torch.stack([a*flip,-b,(torch.rand(B)-.5)*.16,b*flip,a,(torch.rand(B)-.5)*.16],1).view(B,2,3)
    x=F.grid_sample(x,F.affine_grid(tr,x.shape,align_corners=False),padding_mode="reflection",align_corners=False)
    def factor(a,b,channels=1):return torch.rand(B,channels,1,1)*(b-a)+a
    x=x*factor(.73,1.23)*factor(.88,1.12,3)
    gray=x.mean(1,keepdim=True)
    return (gray+(x-gray)*factor(.72,1.25)+factor(-.055,.055)).clamp_(0,1)

def normalize(raw, augmentation=False):
    x=raw.float()/255
    return (aug(x) if augmentation else x).sub_(.5).mul_(2.)
def loadset(dataset,s,man):
    x=torch.from_numpy(np.load(dataset/(s+".npy")))
    m=[r for r in man if r["split"]==s]
    y=torch.tensor([FAMILIES.index(r["family"]) if r["family"] in FAMILIES else -1 for r in m])
    return x,y,m
def unlab(y):
    return torch.tensor(LABEL)[y]
@torch.inference_mode()
def scores(model,x):
    return torch.cat([model(normalize(a))[0] for a in x.split(64)])
def measures(p,y):
    mat=[[int(((y==a)&(p==b)).sum()) for b in range(2)] for a in range(2)]
    def div(a,b):return a/b if b else None
    rr=[]
    for i in range(2):
        tp=mat[i][i];fn=mat[i][1-i];fp=mat[1-i][i]
        rr.append(dict(clase=CLASSES[i],n=tp+fn,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn)))
    return dict(n=len(y),accuracy=div(int((p==y).sum()),len(y)),confusion=mat,por_clase=rr,
                macro_f1=float(np.mean([v["f1"] for v in rr])) if all(v["f1"] is not None for v in rr) else None)
def fit_temperature(raw,y):
    lgt=raw.detach().clone()
    ltemp=torch.zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([ltemp],lr=.45,max_iter=24,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad();loss=F.cross_entropy(lgt/ltemp.clamp(-2.0,2.0).exp(),y);loss.backward();return loss
    opt.step(closure)
    return float(ltemp.detach().clamp(-2.0,2.0).exp())
def decisions(prob,threshold):
    q,p=prob.max(1)
    return q,p,q.ge(torch.tensor(threshold)[p])
def selective(prob,y,threshold):
    q,p,a=decisions(prob,threshold)
    parts={}
    for k,name in enumerate(CLASSES):
        mask=a&(p==k);n=int(mask.sum())
        parts[name]=dict(n=n,errores=int((p[mask]!=y[mask]).sum()))
    return dict(n=len(p),accepted=int(a.sum()),rejected=int((~a).sum()),coverage=float(a.float().mean()),
                error_when_accepted=float((p[a]!=y[a]).float().mean()) if a.any() else None, by_predicted_class=parts)
def thresholds_for(prob,y):
    q,p=prob.max(1); res=[]
    for k in range(2):
        pick=None
        for v in np.arange(.62,.981,.01):
            a=(p==k)&(q>=v); n=int(a.sum()); correct=int((p[a]==y[a]).sum())
            if n>=25 and correct/n>=.91:
                pick=dict(threshold=round(float(v),2),n=n,precision=correct/n,goal_met=True);break
        if pick is None:
            # No calibrated operating threshold met the bar: no automatic decisions for that class.
            pick=dict(threshold=1.01,n=0,precision=None,goal_met=False)
        res.append(pick)
    return res
def train(args):
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    meta=json.loads((args.data/"particiones.json").read_text(encoding="utf-8"))
    tr,tf,tm=loadset(args.data,"train",meta["images"])
    va,vf,vm=loadset(args.data,"val",meta["images"])
    ca,cf,cm=loadset(args.data,"cal",meta["images"])
    te,ef,em=loadset(args.data,"test",meta["images"])
    model=Nano()
    y=unlab(tf);vc=unlab(vf);wc=torch.bincount(tf,minlength=5).float()
    w=wc.pow(-.58);w=w/w.mean()
    wb=torch.bincount(y,minlength=2).float().pow(-.63);wb=wb/wb.mean()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.022)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=.0002)
    best_f=-1; hist=[]
    for ep in range(args.epochs):
        model.train(); elapsed=time.monotonic(); avg=0.;ii=torch.randperm(len(tr))
        for ids in ii.split(args.batch):
            if len(ids)<2:continue
            opt.zero_grad(set_to_none=True)
            a,b=model(normalize(tr[ids],augmentation=True))
            l=F.cross_entropy(a,y[ids],weight=wb,label_smoothing=.025)+.40*F.cross_entropy(b,tf[ids],weight=w,label_smoothing=.03)
            l.backward();opt.step();avg+=float(l.detach())*len(ids)
        sch.step();model.eval()
        met=measures(scores(model,va).argmax(1),vc);f=met["macro_f1"] or 0.
        row=dict(epoch=ep+1,loss=avg/len(tr),val_macro_f1=f,seconds=round(time.monotonic()-elapsed,2))
        hist.append(row); print(json.dumps(row),flush=True)
        if f>best_f:
            best_f=f; winner=ep+1;best={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best);model.eval()
    raw=scores(model,ca);cal_y=unlab(cf);temp=fit_temperature(raw,cal_y)
    th=thresholds_for((raw/temp).softmax(1),cal_y)
    policy=[x["threshold"] for x in th]
    t=(scores(model,te)/temp).softmax(1)
    final=measures(t.argmax(1),unlab(ef))
    selected=selective(t,unlab(ef),policy)
    unk,_,um=loadset(args.data,"unknown",meta["images"]);uu=(scores(model,unk)/temp).softmax(1); uq,up,ua=decisions(uu,policy)
    probes={name:dict(n=0,retener=0) for name in OTHER}
    for row,accept in zip(um,ua.tolist()):
        a=probes[row["family"]];a["n"]+=1;a["retener"]+=int(not accept)
    args.out.mkdir(parents=True,exist_ok=True)
    netfile=args.out/"IA_clasificadora.pt"
    torch.save(model.state_dict(),netfile)
    # Verify exact logits after safe loading into a clean model.
    checked=Nano().eval();checked.load_state_dict(torch.load(netfile,map_location="cpu",weights_only=True))
    assert torch.equal(scores(checked,te[:3]),scores(model,te[:3]))
    dur=[]
    with torch.inference_mode():
        v=normalize(te[:1])
        for _ in range(32):checked(v)
        for _ in range(160):
            now=time.perf_counter_ns();checked(v);dur.append((time.perf_counter_ns()-now)*1e-6)
    bench=dict(threads=torch.get_num_threads(),median_ms=statistics.median(dur),p95_ms=float(np.percentile(dur,95)))
    metric=dict(torch=str(torch.__version__),class_order=CLASSES,input_size=SIZE,model_bytes=netfile.stat().st_size,
         parameters=sum(p.numel() for p in model.parameters()),seed=SEED,groups=meta["groups"],near_links=meta["merged_groups"],
         exact_duplicates_skipped=meta["exact_duplicates_skipped"],best_epoch=winner,epochs_log=hist,temperature=temp,
         thresholds_by_class=th,bench_logits_only=bench,test=final,test_selective=selected,unknown_probe=probes,
         split={s:dict(Counter(r["family"] for r in meta["images"] if r["split"]==s)) for s in ("train","val","cal","test")})
    (args.out/"metricas.json").write_text(json.dumps(metric,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:metric[k] for k in ("parameters","model_bytes","best_epoch","test","test_selective","unknown_probe","bench_logits_only")},ensure_ascii=False),flush=True)

def from_checkpoint(weights):
    model=Nano().eval();model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    m=json.loads(weights.with_name("metricas.json").read_text(encoding="utf-8"))
    return model,m
def infer(args):
    model,m=from_checkpoint(args.weights)
    with Image.open(args.image) as im: px=pix(im)
    p=(scores(model,torch.from_numpy(px[None]))/m["temperature"]).softmax(1)
    q,k,a=decisions(p,[x["threshold"] for x in m["thresholds_by_class"]])
    if args.bandeja_vacia or args.varias or not bool(a[0]):decision="retener"
    else:decision=CLASSES[int(k[0])]
    print(json.dumps(dict(decision_simulada=decision,candidato=CLASSES[int(k[0])],confianza=round(float(q[0]),4),
           no_activa_motor=True),ensure_ascii=False))
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads",default=2,type=int)
    sp=cli.add_subparsers(dest="mode",required=True)
    p=sp.add_parser("prepare");p.add_argument("archive",type=Path);p.add_argument("data",type=Path)
    p=sp.add_parser("train");p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=14);p.add_argument("--batch",type=int,default=96)
    p=sp.add_parser("predict");p.add_argument("image",type=Path);p.add_argument("--weights",type=Path,default=Path("IA_clasificadora.pt"))
    p.add_argument("--bandeja-vacia",action="store_true");p.add_argument("--varias",action="store_true")
    a=cli.parse_args();config(a.threads)
    if a.mode=="prepare":prep(a.archive,a.data)
    elif a.mode=="train":train(a)
    else:infer(a)
if __name__=="__main__": main()

