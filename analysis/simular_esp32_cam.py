"""Simulación de flujo QVGA/JPEG de una cámara; no emula CPU, sensor ni firmware de ESP32."""
import argparse, hashlib, io, json, platform, time, zipfile, csv, sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
import PIL
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from ia_clasificadora import pix,config
from r3train import make
from r4train import listen
from luz import safe_policy
from train_r8 import metrics
W,H=320,240
STEPS=3
PROFILES={
 'normal':{'gain':1.0,'quality':82,'blur':0.0,'noise':0.0,'shadow':False,'degraded':False},
 'jpeg_intenso':{'gain':1.0,'quality':30,'blur':0.0,'noise':0.0,'shadow':False,'degraded':False},
 'luz_atenuada':{'gain':.38,'quality':72,'blur':0.0,'noise':3.0,'shadow':False,'degraded':True},
 'sombra_lateral':{'gain':.8,'quality':72,'blur':0.0,'noise':1.2,'shadow':True,'degraded':True},
 'movimiento':{'gain':.96,'quality':65,'blur':2.0,'noise':1.2,'shadow':False,'degraded':True},
 'sin_luz':{'gain':0.0,'quality':70,'blur':0.0,'noise':0.0,'shadow':False,'degraded':True},
}
def frame(base,profile,step,index,pidx):
    # Synthetic optical variation. PIL's quality scale is not the OV2640 setting.
    p=profile
    dx,dy=[(-2,-1),(0,0),(2,1)][step]
    im=base.transform((W,H),Image.Transform.AFFINE,(1,0,dx,0,1,dy),resample=Image.Resampling.BILINEAR,fillcolor=(0,0,0))
    if p['blur']:im=im.filter(ImageFilter.GaussianBlur(p['blur']+step*.4))
    rgb=np.asarray(im,dtype=np.float32)*p['gain']*[.98,1.,1.02][step]
    if p['shadow']:rgb*=np.linspace(.35,1,W,dtype=np.float32)[None,:,None]
    if p['noise']:rgb+=np.random.default_rng(90418+index*31+pidx*3+step).normal(0,p['noise'],rgb.shape)
    im=Image.fromarray(np.clip(np.rint(rgb),0,255).astype('uint8'))
    buf=io.BytesIO();im.save(buf,format='JPEG',quality=p['quality'],subsampling=2);return buf.getvalue()
def aggregate(real,dec):
    real=np.asarray(real);dec=np.asarray(dec);matrix=np.zeros((3,3),dtype=int)
    np.add.at(matrix,(real,dec),1)
    correct=int(matrix[0,0]+matrix[1,1])
    held=int(matrix[:,2].sum());errors=int(len(real)-correct-held);sent=correct+errors
    return {'n':len(real),'correct':correct,'errors':errors,'held':held,'matrix':matrix.tolist(),
            'coverage':sent/len(real),'conditional_error':errors/sent if sent else None}
def pct(times):
    return {f'p{k}':round(float(np.percentile(times,k)),4) for k in (50,95,99)}|{'max':round(max(times),4),'min':round(min(times),4)}
def safe_decode(data,preprocessing="letterbox"):
    if not data or not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):return None
    try:
      with Image.open(io.BytesIO(data)) as im:
        if im.size!=(W,H) or im.format!='JPEG':return None
        return pix(im.crop((40,0,280,240)) if preprocessing=="center_square" else im)
    except (OSError,ValueError):return None
def temporal(dec):
    # New experimental policy, independent of the published R13 per-frame rules:
    # only dispatch if every frame in a 3-frame window agrees and is routable.
    return dec[0] if len(dec)==3 and dec[0] in (0,1) and all(d==dec[0] for d in dec) else 2
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-zip',type=Path,required=True);p.add_argument('--manifest-zip',type=Path,help='Paquete privado opcional; de otro modo se utiliza el índice público RealWaste.')
    p.add_argument('--checkpoint',type=Path,default=R/'src/IA_clasificadora_R13.pt')
    p.add_argument('--preprocessing',choices=['letterbox','center_square'],default='letterbox');p.add_argument('--out',type=Path,default=R/'evidence/simulacion_ESP32_CAM_R13.json')
    a=p.parse_args();config(2)
    audit=json.loads((R/'evidence/Auditoria_manifiestos_R13.json').read_text());digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();assert digest==audit['checkpoint_sha256']
    m=make().eval();m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),strict=True)
    pol=json.loads((R/'evidence/Metricas_R13.json').read_text())['policy']
    if a.manifest_zip:
      with zipfile.ZipFile(a.manifest_zip) as z:
        raw=z.read('real.ndjson');assert hashlib.sha256(raw).hexdigest()==audit['sources']['real']['sha256_manifest']
        entries=[r for r in map(json.loads,raw.splitlines()) if r['split']=='test']
    else:
      with (R/'evidence/RealWaste_test_index.csv').open(newline='') as f:
        entries=[dict(row,label=int(row['label'])) for row in csv.DictReader(f)]
    assert len(entries)==357 and len({r['sha256'] for r in entries})==357
    base=[]
    with zipfile.ZipFile(a.source_zip) as z:
      for row in entries:
        data=z.read(row['path']);assert hashlib.sha256(data).hexdigest()==row['sha256']
        with Image.open(io.BytesIO(data)) as im:base.append(ImageOps.fit(im.convert('RGB'),(W,H),method=Image.Resampling.LANCZOS))
    truth=[row['label'] for row in entries]
    out={}
    # Warmup per-frame inference, not included in timing.
    with torch.inference_mode():
      for _ in range(40):listen(m,torch.zeros((1,3,96,96),dtype=torch.uint8))
      for pidx,(name,profile) in enumerate(PROFILES.items()):
        frames=[];sequence=[];jpeg_bytes=[];time_ms=[];rejected=0;invalid_checks={'missing':0,'truncated':0}
        for i,im in enumerate(base):
          decisions=[]
          for step in range(STEPS):
            data=frame(im,profile,step,i,pidx);jpeg_bytes.append(len(data))
            t=time.perf_counter_ns();arr=safe_decode(data,a.preprocessing)
            if arr is None:decision=2;rejected+=1
            else:
              zz,vis,*_=listen(m,torch.from_numpy(arr)[None],'normal')
              prob=(zz/pol['temperature']).softmax(1)
              decision=int(safe_policy(prob,pol['degraded_gate' if profile['degraded'] else 'normal_gate'],vis)[0])
            time_ms.append((time.perf_counter_ns()-t)/1e6)
            decisions.append(decision);frames.append(decision)
            if name=='normal' and step==1:
              assert safe_decode(None) is None
              assert safe_decode(data[:-5]) is None
              invalid_checks['missing']+=1;invalid_checks['truncated']+=1
          sequence.append(temporal(decisions))
        out[name]={'profile':profile,'frame_metrics':aggregate(np.repeat(truth,STEPS),frames),'sequence_consensus':aggregate(truth,sequence),
                   'jpeg_bytes':pct(jpeg_bytes),'desktop_decode_preprocess_inference_ms':pct(time_ms),'decode_rejected':rejected,'fault_decode_checks':invalid_checks}
        print(name,out[name]['frame_metrics'],out[name]['sequence_consensus'],flush=True)
    # Fault handling checks at abstract sequence/controller boundary.
    synthetic=[([0,0,None],2),([1,None,1],2),([0,2,0],2),([0,1,0],2),([1,1,1],1),([0,0,0],0),([2,2,2],2),([0,0],2)]
    assert all(temporal(x)==y for x,y in synthetic)
    assert out['sin_luz']['frame_metrics']['held']==357*STEPS
    output={'scope':'Simulacion software del flujo de imagen QVGA/JPEG. No es emulacion ciclo a ciclo ni medicion de la ESP32-CAM, sensor OV2640, PSRAM, red o actuadores.',
      'software':{'python':platform.python_version(),'pytorch':torch.__version__,'pillow':PIL.__version__,'numpy':np.__version__,'machine':platform.machine(),'threads':torch.get_num_threads()},
      'source':'RealWaste, UCI (CC BY 4.0), DOI 10.24432/C5SS4G; 357 fotos test del manifiesto R13 verificadas individualmente por SHA-256.',
      'checkpoint_sha256':digest,'preprocessing':a.preprocessing,'unique_scenes':357,'frames_per_scene_condition':STEPS,'total_frames':357*STEPS*len(PROFILES),
      'virtual_frame_period_ms':100,'virtual_fps':10,'temporal_rule':'Tres fotogramas de un mismo objeto deben coincidir para enviar. Política experimental, no firmware instalado. A 10 fps, el intervalo nominal entre primer y tercer fotograma sería 200 ms, sin contar captura ni procesamiento.',
      'memory_math':{'QVGA_RGB888_bytes':W*H*3,'QVGA_RGB565_bytes':W*H*2,'model_RGB96_CHW_uint8_bytes':96*96*3,'model_weights_file_bytes':a.checkpoint.stat().st_size,'note':'Tamaños de buffers teóricos; no pico de memoria, no prueba de que el modelo PyTorch quepa o ejecute en ESP32.'},
      'profiles':out,'fault_controller_tests':[{'input':x,'expected':y,'observed':temporal(x)} for x,y in synthetic]}
    a.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    with a.out.with_suffix('.csv').open('w',newline='') as f:
      writer=csv.writer(f);writer.writerow(['condicion','nivel','n','correctos','errores','retenidos','cobertura','riesgo_condicional'])
      for name,v in out.items():
       for level in ['frame_metrics','sequence_consensus']:
        z=v[level];writer.writerow([name,level,z['n'],z['correct'],z['errors'],z['held'],z['coverage'],z['conditional_error']])
    print('verified',output['total_frames'],'simulated frames',flush=True)
if __name__=='__main__':main()
