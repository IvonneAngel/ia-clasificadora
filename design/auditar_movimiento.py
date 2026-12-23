"""Auditoría digital V4: transformaciones, cruces de malla y visibilidad geométrica."""
import bpy,json,math,os
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from collections import defaultdict
S=bpy.context.scene
names=['01 | Chasis y carcasa','02 | Puerta de servicio','03 | Entrada de una pieza','04 | Cámara, bandeja y retención','05 | Distribuidor A/B','06 | Cubetas extraíbles']
objs=[o for cn in names for o in bpy.data.collections[cn].objects if o.type=='MESH' and not o.hide_render]
targets=['Protector físico de acceso · superficie continua','Bandeja compacta basculante | base solidaria','Placa basculante intercambiable','Puerta principal | chapa de una pieza']
def shape(o,deps):
    q=o.evaluated_get(deps);me=q.to_mesh();vs=[q.matrix_world@v.co for v in me.vertices];faces=[tuple(p.vertices) for p in me.polygons];q.to_mesh_clear()
    b=[(min(v[i] for v in vs),max(v[i] for v in vs)) for i in range(3)]
    return vs,faces,b
def tree(sh):return BVHTree.FromPolygons(sh[0],sh[1],all_triangles=False,epsilon=0.0)
def ancestry(o):
    while o.parent:o=o.parent
    return o.name
def aabb(a,b):
    return all(min(x[1],y[1])-max(x[0],y[0])>1e-6 for x,y in zip(a,b))
frames=list(range(1,193));keys={};cross=defaultdict(list);counts=0
for f in frames:
    S.frame_set(f);deps=bpy.context.evaluated_depsgraph_get();sh={o.name:shape(o,deps) for o in objs};trees={}
    if f in (1,32,64,96,128,160,192):
        keys[str(f)]={n:{'rotation_deg':[round(math.degrees(a),3) for a in bpy.data.objects[n].matrix_world.to_euler()],'bounds_mm':[[round(x*1000,3) for x in b] for b in sh[n][2]]} for n in targets}
    for n in targets:
        o=bpy.data.objects[n];a=sh[n]
        for other in objs:
            if ancestry(o)==ancestry(other):continue # same rigid assembly
            b=sh[other.name]
            if not aabb(a[2],b[2]):continue
            counts+=1
            if n not in trees:trees[n]=tree(a)
            if other.name not in trees:trees[other.name]=tree(b)
            overlap=trees[n].overlap(trees[other.name])
            if overlap:cross[(n,other.name)].append(f)
    if f%32==0:print('frame',f,'pairs',len(cross),flush=True)
# optical line of sight from center of lens bottom to 7x5 points of tray surface, at F64.
S.frame_set(64);deps=bpy.context.evaluated_depsgraph_get()
exclude={'Cámara de inspección cenital','Lente negra orientada a la bandeja','Bandeja compacta basculante | base solidaria'}
opt=[]
for o in objs:
 if o.name not in exclude:opt.append((o.name,tree(shape(o,deps))))
origin=Vector((0,-.096,.9999));rays=[]
for i in range(7):
 for j in range(5):
    point=Vector((-.13+.26*i/6,-.18+.14*j/4,.8526));d=point-origin;dist=d.length;direction=d.normalized();hits=[]
    for n,t in opt:
        hit=t.ray_cast(origin,direction,dist-1e-5)
        if hit[0] is not None:hits.append((hit[3],n))
    rays.append({'target_mm':[round(v*1000,2) for v in point],'clear':not hits,'first_obstacle':min(hits)[1] if hits else None})
out={'scope':'Geometría evaluada de Blender; no física, deformación, sensor, cargas, tolerancias ni contacto certificado. Intersección de superficies, puede ser unión intencional; no demuestra ausencia de interferencia por contención completa o entre cuadros.',
     'frame_range':[1,192],'frames_checked':len(frames),'mesh_objects':len(objs),'target_bodies':targets,'keyframes':keys,'broadphase_candidates':counts,
     'mesh_crossings':[{'target':a,'other':b,'frames':fs,'count':len(fs)} for (a,b),fs in sorted(cross.items())],
     'optical_test':{'frame':64,'method':'35 segmentos desde centro inferior de lente a puntos interiores de bandeja; no estima FOV, exposición o distorsión de lente','rays':rays,'clear_count':sum(q['clear'] for q in rays)}}
dest=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../evidence/auditoria_digital_V4.json')
open(dest,'w').write(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print('done',len(cross),'pairs; clear',out['optical_test']['clear_count'],flush=True)
