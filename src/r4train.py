"""IA clasificadora R4: sobras, prueba reproducible de luminosidad y salida simulada."""
import argparse,csv,hashlib,json,math,random,statistics,time
from collections import Counter,defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ia_clasificadora import config,pix,fit_temperature,aug
from r3train import SP,FAMILIES,LABELS,make,load as r3load,element
from luz import VIEWS,PARAMS,MIN_P85,MIN_SPAN,scenario,check_visibility,safe_policy,augment_light

SEED=4492807
def merge(a):
    rr=r3load(SimpleNamespace(base_ood=a.base_ood,real=a.real,supplement=a.original))
    sha={r.get("raw_sha256") or r.get("sha256") for data in rr.values() for r in data[3]}
    group={}
    for s,v in rr.items():
        for r in v[3]:
            if r.get("group") is not None:group[(r["source"],r["group"])]=s
    adds=defaultdict(list);rm=defaultdict(list)
    for fp in a.add:
        for ln in fp.read_text().splitlines():
            r=json.loads(ln);gkey=(r["source"],r["group"])
            sh=r.get("raw_sha256") or r["sha256"]
            if sh in sha:continue
            sp=r["split"]
            if group.setdefault(gkey,sp)!=sp:raise ValueError(f"Fuga de grupo: {gkey}")
            im=fp.parent/r["file"]
            if not im.is_file():raise FileNotFoundError(im)
            with Image.open(im) as img: x=pix(img)
            r["benchmark_core"]=False;rm[sp].append(r);adds[sp].append(x);sha.add(sh)
    for s in SP:
        if not adds[s]:continue
        x,y,f,m=rr[s]; r=rm[s]
        rr[s]=(torch.cat([x,torch.from_numpy(np.stack(adds[s]))]),
          torch.cat([y,torch.tensor([v["label"] for v in r])]),
          torch.cat([f,torch.tensor([element(v["family_aux"]) for v in r])]),m+r)
    return rr
def prepared(x,training=False):
    x=x.float()/255
    if training:x=augment_light(aug(x))
    return x.sub(.5).mul(2.)
@torch.inference_mode()
def listen(m,x,kind="normal"):
    out=[];vis=[];qq=[];cc=[]
    for s,x in enumerate(x.split(64)):
        stage=scenario(x,kind,start=64*s)
        gate,lum,c=check_visibility(stage)
        out.append(m(stage.sub(.5).mul(2.))[0])
        vis.append(gate);qq.append(lum);cc.append(c)
    return torch.cat(out),torch.cat(vis),torch.cat(qq),torch.cat(cc)
def macro(pred,y):
    z=[]
    for i in range(3):
       d=(pred==i).sum()+(y==i).sum()
       if d:z.append(float(2*((pred==i)&(y==i)).sum()/d))
    return float(np.mean(z)) if z else 0.
def detailed(p,y,vis,raw=None):
    mat=[[int(((y==a)&(p==b)).sum()) for b in range(3)] for a in range(3)]
    cov=int((p<2).sum());n=len(y)
    ret=int((p==2).sum());bad=int(((p<2)&(p!=y)).sum())
    rows={}
    for i,label in enumerate(LABELS):
        s=y==i;nn=int(s.sum());pr=(p==i).sum()
        corr=int(((p==i)&s).sum())
        if not nn:continue
        rows[label]=dict(n=nn,corr=corr,retener=int(((p==2)&s).sum()),routes=int(((p<2)&s).sum()),
            falsos_desvios=int(((p<2)&(p!=y)&s).sum()),
            cobertura_ruta=(int(((p<2)&s).sum())/nn),recall=(corr/nn),
            precision=(corr/int(pr) if pr else None),
            raw_top1_correct=int(((raw==i)&s).sum()) if raw is not None else None)
    return dict(n=n,rutas=cov,retenidos=ret,falsos_desvios=bad,aciertos=int((p==y).sum()),
      rechazos_por_luz=int((~vis).sum()),cobertura=cov/n if n else None,
      error_en_los_enrutados=bad/cov if cov else None,por_clase=rows,matriz=mat)
def choose_threshold(probs,y,vis,group,min_precision=(.86,.91),min_unique=22):
    # Use one calibrated test-independent group only. For several light views,
    # their destination predictions share a photo ID; unique counts are not extra photos.
    q,k=probs.max(1);rows=[]
    for j in (0,1):
        winner=None
        for t in np.arange(.55,.991,.01):
            hit=vis&(k==j)&(q>=t);n=int(hit.sum());distinct=int(group[hit].unique().numel())
            prec=float((y[hit]==j).float().mean()) if n else 0.
            if distinct>=min_unique and prec>=min_precision[j]:
                winner=dict(threshold=round(float(t),2),precision=prec,predicciones=n,fotos_unicas=distinct,acepta=True);break
        if winner is None:winner=dict(threshold=1.01,precision=None,predicciones=0,fotos_unicas=0,acepta=False)
        rows.append(winner)
    return rows
def th(x):return [r["threshold"] for r in x]
def test_external(lists):
    X=[];rows=[]
    for f in lists:
        with f.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream,delimiter="\t"):
                path=f.parent/r.pop("file")
                if not path.is_file():continue
                with Image.open(path) as img:X.append(pix(img))
                r.update(label=LABELS.index(r["label"]),tag=r["category"],source_set=r.get("source"))
                rows.append(r)
    if not rows:return None,None,None
    return torch.from_numpy(np.stack(X)),torch.tensor([v["label"] for v in rows]),rows
def run(a):
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    rr=merge(a)
    a.out.mkdir(parents=True,exist_ok=True)
    tags={}
    for s,(_,_,_,rows) in rr.items():tags[s]={k:dict(Counter(v["tag"] for v in rows if v["source"]==k)) for k in sorted({v["source"] for v in rows})}
    extra=[dict(**r,r4_split=s) for s,(_,_,_,rows) in rr.items() for r in rows if r["source"] in ("AI-ServicesBB Food Waste","Commons cafetería R4")]
    (a.out/"Particiones_nuevas_R4.json").write_text(json.dumps(extra,ensure_ascii=False,indent=1))
    print("DATOS NUEVOS",len(extra),dict(Counter(r["source"] for r in extra)),flush=True)
    (a.out/"Inventario_R4.json").write_text(json.dumps(tags,ensure_ascii=False,indent=1))
    baseinfo=json.loads(a.initial.with_name("Metricas_R3.json").read_text())
    prior=make().eval();prior.load_state_dict(torch.load(a.initial,weights_only=True,map_location="cpu"))
    m=make();m.load_state_dict(prior.state_dict())
    x,y,f,rows=rr["train"]; vx,vy,vf,vm=rr["val"]
    weights=torch.bincount(y,minlength=3).float().pow(-.58);weights=weights/weights.mean()
    fw=torch.bincount(f,minlength=len(FAMILIES)).float().clamp_min(6).pow(-.30);fw=fw/fw.mean()
    d=torch.tensor([1.0 if r["source"]=="RealWaste" and r["label"]!=0 else
                   1.65 if r["source"]=="RealWaste" else
                   3.1 if r["source"]=="AI-ServicesBB Food Waste" else
                   3.0 if r["source"]=="Commons cafetería R4" else
                   2.9 if r["tag"] in ("cascara","Banana","restos","unicel mezcla","fideos_vaso") else
                   .65 if r["source"] in ("TrashNet","sintético") else 1.2 for r in rows])
    opt=torch.optim.AdamW(m.parameters(),lr=.00155,weight_decay=.022)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=.00016)
    winner=-1;key=-1; h=[]
    hpi=torch.tensor([r.get("source")=="AI-ServicesBB Food Waste" for r in vm],dtype=torch.bool)
    for ep in range(a.epochs):
        st=time.monotonic();m.train();n=0.
        for ix in torch.randperm(len(x)).split(80):
            if len(ix)<2:continue
            opt.zero_grad(set_to_none=True);z,aux=m(prepared(x[ix],True))
            main=F.cross_entropy(z,y[ix],weight=weights,reduction="none",label_smoothing=.018)
            side=F.cross_entropy(aux,f[ix],weight=fw,reduction="none",label_smoothing=.025)
            loss=((main+side*.34)*d[ix]).mean();loss.backward();opt.step();n+=float(loss.detach())*len(ix)
        sch.step();m.eval()
        normal=listen(m,vx)[0].argmax(1);dim=listen(m,vx,"atenuada")[0].argmax(1)
        # Two visibility conditions and unseen HPI validation groups; test unused so far.
        sc=macro(normal,vy);sd=macro(dim,vy)
        focal=float((normal[hpi]==vy[hpi]).float().mean()) if hpi.any() else sc
        grade=.52*sc+.27*sd+.21*focal
        row=dict(epoch=ep+1,loss=n/len(x),val_normal=sc,val_dim=sd,val_hpi_raw_accuracy=focal,seconds=round(time.monotonic()-st,2));h.append(row);print(json.dumps(row),flush=True)
        if grade>key:
            key=grade;winner=ep+1;state={k:v.detach().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(state);m.eval()
    w=a.out/"IA_clasificadora_R4.pt";torch.save(state,w)
    check=make().eval();check.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    assert torch.equal(listen(check,vx[:3])[0],listen(m,vx[:3])[0])
    cx,cy,_,cm=rr["cal"]
    cs=listen(m,cx); temp=fit_temperature(cs[0],cy)
    ids=torch.arange(len(cy))
    norm=choose_threshold((cs[0]/temp).softmax(1),cy,cs[1],ids)
    rs=[listen(m,cx,k) for k in VIEWS[1:-1]]
    dim=choose_threshold(torch.cat([(v[0]/temp).softmax(1) for v in rs]),cy.repeat(len(rs)),
                            torch.cat([v[1] for v in rs]),ids.repeat(len(rs)))
    tx,ty,_,tm=rr["test"];ex,ey,em=test_external(a.external)
    cores={"total":torch.ones(len(ty),dtype=torch.bool),"RealWaste prueba original":torch.tensor([r["benchmark_core"] for r in tm]),
      "HPI 4 comidas reservadas":torch.tensor([r["source"]=="AI-ServicesBB Food Waste" for r in tm]),
      "Commons cafetería nueva":torch.tensor([r["source"]=="Commons cafetería R4" for r in tm]),
      "Takis/Barcel marca reservada":torch.tensor([r["tag"]=="takis" for r in tm])}
    table={};focal={};details=[]; hpi_groups={};bynew={}
    for k in VIEWS:
        zr,ok,l,c=listen(m,tx,k);q=(zr/temp).softmax(1)
        tz=norm if k=="normal" else dim
        yp=safe_policy(q,th(tz),ok)
        old=listen(prior,tx,k)[0]
        pred_old=safe_policy((old/baseinfo["temperature"]).softmax(1),baseinfo["threshold"],ok)
        masks={**cores,**{"cafetería "+t:torch.tensor([r["source"]=="Commons cafetería R4" and r["tag"]==t for r in tm])
              for t in sorted({r["tag"] for r in tm if r["source"]=="Commons cafetería R4"})}}
        table[k]={}
        for label,g in masks.items():
            if g.any():table[k][label]=dict(R3_mismo_filtro=detailed(pred_old[g],ty[g],ok[g],old[g].argmax(1)),
                R4=detailed(yp[g],ty[g],ok[g],zr[g].argmax(1)))
        hpi_groups[k]={}
        for gid in sorted({r["group"] for r in tm if r["source"]=="AI-ServicesBB Food Waste"}):
            sl=torch.tensor([r.get("group")==gid and r["source"]=="AI-ServicesBB Food Waste" for r in tm])
            hpi_groups[k][gid]=dict(n=int(sl.sum()),R4_bien=int((yp[sl]==0).sum()),
                R4_desvios=int((yp[sl]==1).sum()),R4_retenidos=int((yp[sl]==2).sum()))
        if ex is not None:
            le,ov,bl,ct=listen(m,ex,k);oo=listen(prior,ex,k)[0];p4=(le/temp).softmax(1)
            pr=safe_policy(p4,th(tz),ov)
            po=safe_policy((oo/baseinfo["temperature"]).softmax(1),baseinfo["threshold"],ov)
            focal[k]={}
            for topic in sorted({r["tag"] for r in em}):
                s=torch.tensor([r["tag"]==topic for r in em])
                focal[k][topic]=dict(R3_mismo_filtro=detailed(po[s],ey[s],ov[s]),R4=detailed(pr[s],ey[s],ov[s],le[s].argmax(1)))
            for i,r in enumerate(em):
                details.append(dict(**r,luz=k,decision_R4=LABELS[pr[i]],decision_R3=LABELS[po[i]],visible=bool(ov[i]),
                    puntaje=round(float(p4[i].max()),4),luma85=round(float(bl[i]),4),contraste=round(float(ct[i]),4)))
    with torch.inference_mode():
        xp=prepared(tx[:1]);durs=[]
        for _ in range(25):m(xp)
        for _ in range(140):
            st=time.perf_counter_ns();m(xp);durs.append(1e-6*(time.perf_counter_ns()-st))
    info=dict(best_epoch=winner,episodes=h,testrgb=list(VIEWS),lighting_spec=PARAMS,
      metadata_size=w.stat().st_size,parameters=sum(p.numel() for p in m.parameters()),image_size=[3,96,96],
      torch=str(torch.__version__),class_order=LABELS,temperature=temp,
      temperatures_nota="Temporatura en calibración normal; umbrales de poca luz separados",
      guard_algoritmo=dict(min_percentil85=MIN_P85,min_contraste_percentil90_menos10=MIN_SPAN,mirar_roi=True,nada_acciona_motor=True),
      preview_class_thresholds=dict(normal=norm,luz_degradada=dim),
      dataset_by_split=tags,tests=table,tests_HPI_por_comida=hpi_groups,prueba_focal=focal,focal_detalle=details,
      inference_ms=dict(median=statistics.median(durs),p95=float(np.percentile(durs,95)),threads=torch.get_num_threads()))
    (a.out/"Metricas_R4.json").write_text(json.dumps(info,ensure_ascii=False,indent=1))
    print("FIN",json.dumps({k:info[k] for k in ("metadata_size","parameters","preview_class_thresholds","inference_ms")},ensure_ascii=False),flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real",type=Path,required=True);p.add_argument("--base-ood",type=Path,required=True)
    p.add_argument("--original",type=Path,nargs="+",required=True);p.add_argument("--initial",type=Path,required=True)
    p.add_argument("--add",type=Path,nargs="+",required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--external",type=Path,nargs="*",default=[]);p.add_argument("--epochs",type=int,default=11)
    a=p.parse_args();config(2);run(a)
if __name__=="__main__":main()

