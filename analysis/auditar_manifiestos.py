"""Audita las particiones del paquete privado R13 sin exportar filas individuales."""
import argparse,json,zipfile,hashlib
from collections import Counter
from pathlib import Path
FILES=['real','alpha','thai','gd_clean','ivl_clean','psu_clean']
def audit(path):
    counts=Counter(); labels={k:Counter() for k in ('train','val','cal','test')}
    seen={}; duplicate=Counter(); inventories={}
    with zipfile.ZipFile(path) as z:
        for name in FILES:
            raw=z.read(name+'.ndjson'); rows=[json.loads(line) for line in raw.splitlines()]
            inv=Counter()
            for row in rows:
                sha,split,label=row['sha256'],row['split'],row['label']
                assert split in labels and label in (0,1,2) and len(sha)==64
                if sha in seen:
                    duplicate[f'{seen[sha]}->{split}']+=1
                    continue
                seen[sha]=split;counts[split]+=1;labels[split][str(label)]+=1;inv[f'{split}/{label}']+=1
            inventories[name]={'rows':len(rows),'sha256_manifest':hashlib.sha256(raw).hexdigest(),'unique_by_split_label':dict(inv)}
        weights=next((x for x in z.namelist() if x.endswith('_R13.pt')),None)
        return {'sources':inventories,'unique_counts':dict(counts),'labels':{k:dict(v) for k,v in labels.items()},'duplicate_exact_sha256':dict(duplicate),'checkpoint_sha256':hashlib.sha256(z.read(weights)).hexdigest() if weights else None,'scope':'Metadatos archivados; no prueba igualdad de contenido de fotos ni independencia de escenas.'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args();r=audit(a.archive)
    assert r['unique_counts']=={'train':23122,'val':658,'cal':537,'test':2101}
    assert r['labels']['train']=={'0':925,'1':21400,'2':797}
    assert not r['duplicate_exact_sha256']
    s=json.dumps(r,ensure_ascii=False,indent=2)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s)
