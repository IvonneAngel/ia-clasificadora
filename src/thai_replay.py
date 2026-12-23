import json,zipfile,io,hashlib
import numpy as np
from PIL import Image
from ia_clasificadora import pix
r=[json.loads(l) for l in open('r12/thai.ndjson')]
out=[]
with zipfile.ZipFile('thai.zip') as z:
 for m in r:
  b=z.read(m['path']);assert hashlib.sha256(b).hexdigest()==m['sha256']
  with Image.open(io.BytesIO(b)) as c:out.append(pix(c))
np.save('thai.npy',np.stack(out))
open('thai.ndjson','w').write(''.join(json.dumps(m,ensure_ascii=False)+'\n' for m in r))
print(len(r),'verificadas')
