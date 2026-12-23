"""Ejecuta pruebas de software con pesos R13 autorizados; datos sintéticos, no exactitud."""
import argparse,sys,hashlib,json,time,platform,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
import torch, numpy as np
from PIL import Image
from ia_clasificadora import pix,config
from r3train import make
from r4train import listen
from luz import safe_policy,scenario,check_visibility
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,default=R/'evidence/pruebas_modelo_cpu_R13.json');a=p.parse_args()
config(2)
q=json.loads((R/'evidence/Metricas_R13.json').read_text());audit=json.loads((R/'evidence/Auditoria_manifiestos_R13.json').read_text())
digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();assert digest==audit['checkpoint_sha256']
m=make().eval();state=torch.load(a.checkpoint,weights_only=True,map_location='cpu');m.load_state_dict(state,strict=True);size=sum(x.numel() for x in m.parameters());assert size==37585
g=torch.Generator().manual_seed(88621);x=torch.randint(0,256,(128,3,96,96),dtype=torch.uint8,generator=g)
pol=q['policy'];scenarios={}
with torch.inference_mode():
    for name in ('normal','atenuada','sombra_lateral','tinte_calido','sin_luz_visible'):
        z,v,*_=listen(m,x,name);z2,v2,*_=listen(m,x,name)
        probs=(z/pol['temperature']).softmax(1);decision=safe_policy(probs,pol['normal_gate' if name=='normal' else 'degraded_gate'],v)
        assert z.shape==(128,3) and torch.isfinite(z).all() and torch.equal(z,z2) and torch.equal(v,v2)
        assert torch.allclose(probs.sum(1),torch.ones(128),atol=1e-6)
        assert (decision[~v]==2).all()
        if name=='sin_luz_visible':assert (decision==2).all() and not v.any()
        scenarios[name]={'count':128,'finite_logits':True,'repeat_exact':True,'prob_sum_valid':True,'visible':int(v.sum()),'decisions':[int((decision==i).sum()) for i in range(3)]}
    # Test direct control policy on fabricated class probabilities at explicit thresholds.
    decision=safe_policy(torch.tensor([[.99,.005,.005],[.005,.99,.005],[.005,.005,.99],[.99,.005,.005],[.34,.33,.33],[.005,.99,.005]]),[.9,.9],torch.tensor([True,True,True,False,True,False]))
    assert decision.tolist()==[0,1,2,2,2,2]
    # All common input sizes/modes must reduce to uint8 CHW 96x96 with finite output.
    preprocess=[]
    for mode,dims in [('RGB',(192,108)),('L',(45,91)),('RGBA',(100,200)),('RGB',(1,1)),('RGB',(96,96))]:
        arr=pix(Image.new(mode,dims));assert arr.shape==(3,96,96) and arr.dtype==np.uint8
        preprocess.append({'mode':mode,'size':list(dims),'result':list(arr.shape)})
    # wall-time of software path, after warmup; not sensor or ESP32.
    sample=x[:1]
    def cycle():
        z,v,*_=listen(m,sample,'normal');probs=(z/pol['temperature']).softmax(1);return safe_policy(probs,pol['normal_gate'],v)
    for _ in range(40):cycle()
    times=[]
    for _ in range(300):
        t=time.perf_counter_ns();cycle();times.append((time.perf_counter_ns()-t)/1e6)
    stats={f'p{k}':round(float(np.percentile(times,k)),4) for k in (50,95,99)};stats.update({'min':round(min(times),4),'max':round(max(times),4),'samples':len(times),'warmup':40})
out={'scope':'CPU, software sólo, pesos reales verificados; entrada sintética aleatoria sin etiquetas, no mide exactitud o tiempo de cámara/ESP32.',
     'checkpoint_sha256':digest,'checkpoint_bytes':a.checkpoint.stat().st_size,'parameters':size,'weight_storage_bytes':sum(v.numel()*v.element_size() for v in state.values()),'strict_load':True,
     'pytorch':torch.__version__,'python':platform.python_version(),'cpu':platform.machine(),'threads':torch.get_num_threads(),'scenarios':scenarios,'threshold_logic_expected_and_actual':decision.tolist(),
     'preprocessing':preprocess,'latency_ms':stats}
a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
