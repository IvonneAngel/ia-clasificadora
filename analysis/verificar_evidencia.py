"""Comprueba consistencia e integridad documental; no entrena ni ejecuta el producto."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads((R/p).read_text())
q=read('evidence/Metricas_R13.json');s=read('evidence/Resumen_pruebas.json')
assert q['counts']=={'train':23122,'val':658,'cal':537,'test':2101}
assert sum(q['inventory']['train'].values())==23122
assert q['params']==37585
assert [x['epoch'] for x in q['training']]==[1,2,3,4]
assert all(x['unique_inputs']==23122 for x in q['training'])
for view in s:
    gr=[a for name,a in q['comparison'][view]['R13'].items() if name not in ('Alpha restos','Alpha plátano')]
    got={k:sum(a[k] for a in gr) for k in ('n','correct','errors','held','forced_correct')}
    matrix=[[sum(a['matrix'][i][j] for a in gr) for j in range(3)] for i in range(3)]
    assert got['n']==got['correct']+got['errors']+got['held']==2101
    assert sum(map(sum,matrix))==2101
    assert got['correct']==matrix[0][0]+matrix[1][1]
    assert got['held']==sum(r[2] for r in matrix)
    assert got=={k:s[view][k] for k in got} and matrix==s[view]['matrix']
g=read('design/geometria_v4.json')
dims=[round((b-a)*1000,1) for a,b in g['bounds']]
assert dims==[644.0,559.5,1063.0],dims
for line in (R/'evidence/SHA256SUMS.txt').read_text().splitlines():
    dig,rel=line.split('  ',1)
    assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==dig,rel
print('OK: registros, matrices, totales, cotas y huellas coinciden. No es validación física ni reentrenamiento independiente.')

# Simulación de cámara: recuentos para fotogramas derivados y secuencias.
for fn in ('simulacion_ESP32_CAM_R13.json','simulacion_ESP32_CAM_R13_recorte.json'):
    e=read('evidence/'+fn)
    assert e['unique_scenes']==357 and e['frames_per_scene_condition']==3 and e['total_frames']==6426
    assert e['checkpoint_sha256']==read('evidence/Auditoria_manifiestos_R13.json')['checkpoint_sha256']
    for name,v in e['profiles'].items():
        for key,n in (('frame_metrics',1071),('sequence_consensus',357)):
            z=v[key];m=z['matrix']
            assert z['n']==n==z['correct']+z['errors']+z['held']==sum(map(sum,m))
            assert z['correct']==m[0][0]+m[1][1] and z['held']==sum(row[2] for row in m)
            sent=z['correct']+z['errors']
            assert abs(z['coverage']-sent/n)<1e-12
            assert z['conditional_error']==(z['errors']/sent if sent else None)
        assert v['decode_rejected']==0
    assert e['profiles']['sin_luz']['frame_metrics']['held']==1071
    assert e['profiles']['sin_luz']['sequence_consensus']['held']==357
    assert e['profiles']['normal']['fault_decode_checks']=={'missing':357,'truncated':357}
    assert all(x['expected']==x['observed'] for x in e['fault_controller_tests'])
print('OK: recuentos y matrices de ambas simulaciones QVGA/JPEG; no prueba física.')
