import zipfile,io,json,hashlib,random,sys
from pathlib import Path,PurePosixPath
from collections import Counter,defaultdict
import numpy as np
from PIL import Image,ImageOps
from ia_clasificadora import pix,sig
P=Path(__file__).resolve().parent
def read(k):return [json.loads(x) for x in (P/(k+'.ndjson')).read_text().splitlines()]
atlas=defaultdict(list);seen=set()
def sigs(a):
 x=Image.fromarray(a.transpose(1,2,0)); return [sig(x),sig(x.crop((8,8,88,88))),sig(ImageOps.mirror(x))]
def keys(h):return [(i,(h>>(16*i))&65535) for i in range(4)]
def hit(s):
 for h,col in s:
  for k in keys(h):
   for q,cc,part in atlas[k]:
    if (h^q).bit_count()<=4 and max(abs(a-b) for a,b in zip(cc,col))<=17:return part
 return None
def index(s,sp):
 for h,col in s:
  for k in keys(h):atlas[k].append((h,col,sp))
for src in ['real','alpha','thai'] + (['gd_clean'] if sys.argv[1]=='ivl' else (['gd_clean','ivl_clean'] if sys.argv[1]=='psu' else [])):
 a=np.load(P/(src+'.npy'),mmap_mode='r')
 for x,r in zip(a,read(src),strict=True):
  seen.add(r['sha256']);index(sigs(x),f'old-{r["split"]}')
family={'glass':'vidrio','metal':'metal','paper':'papel/cartón','cardboard':'papel/cartón','plastic':'plástico','aluminium':'metal','can':'metal','carton':'cartón multicapa','foam':'foam/EPS','paper-white':'papel/cartón','paper-other':'papel/cartón','paper-milk_carton':'cartón multicapa'}
rng=random.Random(131314); stat=Counter();meta=[];imgs=[]
for rel,title in [(sys.argv[1],{'gd':'Garbage Dataset GD','ivl':'TrashIVL','psu':'Garbage Dataset PSU expansión'}[sys.argv[1]])]:
 with zipfile.ZipFile(P/(('thai' if rel=='psu' else rel)+'.zip')) as z:
  names=[n for n in z.namelist() if PurePosixPath(n).suffix.lower() in {'.jpg','.jpeg','.png','.webp'}]
  valid=[]
  for n in names:
   pr=PurePosixPath(n); parts=[c.lower() for c in pr.parts[:-1]]
   if rel=='psu' and (not parts or parts[0]!='train'):continue
   if rel=='gd' and (not parts or parts[0]!='original'):continue
   cat=next((p for p in parts if p in family),None)
   if cat:
    valid.append((n,cat,'test' if (rel!='psu' and (int(hashlib.sha256(n.encode()).hexdigest()[:8],16)%20==0 or any(p in ('test','valid','val','validation') for p in parts))) else 'train'))
  print('before_dedup',rel,len(names),dict(Counter((c,s) for n,c,s in valid)),flush=True)
  # The previous controlled comparison is still the main evaluation; a chronological
  # or specimen grouping is not available for these supplementary photo collections.
  for n,cat,sp in sorted(valid,key=lambda r:0 if r[2]=='test' else 1):
   if z.getinfo(n).file_size>18_000_000: continue
   b=z.read(n);h=hashlib.sha256(b).hexdigest()
   if h in seen:stat[(rel,'exact')]+=1;continue
   try:
    with Image.open(io.BytesIO(b)) as im:
     if min(im.size)<64:stat[(rel,'too_small')]+=1;continue
     a=pix(im)
   except OSError:stat[(rel,'bad_image')]+=1;continue
   ss=sigs(a);f=hit(ss)
   if f:stat[(rel,'visually_close',f)]+=1;continue
   index(ss,'new-'+sp);seen.add(h);imgs.append(a)
   meta.append(dict(source=title,path=n,split=sp,label=1,family=family[cat],tag=cat,sha256=h))
  print('accepted',rel,Counter((r['split'],r['tag']) for r in meta if r['source']==title),flush=True)
np.save(P/(rel+'_clean.npy'),np.stack(imgs))
(P/(rel+'_clean.ndjson')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in meta))
(P/(rel+'_audit.json')).write_text(json.dumps({'removed':{str(k):v for k,v in stat.items()},'training_new':sum(r['split']=='train' for r in meta),'test_new':sum(r['split']=='test' for r in meta)},indent=2))
print(stat,flush=True)
