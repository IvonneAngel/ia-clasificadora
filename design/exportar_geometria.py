import bpy,json,math,os
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from collections import defaultdict
s=bpy.context.scene
names=['01 | Chasis y carcasa','02 | Puerta de servicio','03 | Entrada de una pieza','04 | Cámara, bandeja y retención','05 | Distribuidor A/B','06 | Cubetas extraíbles']
def collect(frame, selected):
 s.frame_set(frame);deps=bpy.context.evaluated_depsgraph_get()
 items=[]
 for cn in selected:
  for ob in bpy.data.collections[cn].objects:
   if ob.type!='MESH' or ob.hide_render: continue
   o=ob.evaluated_get(deps);me=o.to_mesh(); matrix=o.matrix_world; verts=[matrix@v.co for v in me.vertices]
   faces=[tuple(p.vertices) for p in me.polygons]; normals=[(matrix.to_3x3().inverted().transposed()@p.normal).normalized() for p in me.polygons]
   me.calc_loop_triangles();tri=[tuple(t.vertices) for t in me.loop_triangles]
   items.append((ob.name,verts,faces,normals,tri));o.to_mesh_clear()
 return items
def bvh(items):
 verts=[]; polys=[]
 for _,vs,fs,_,_ in items:
  n=len(verts);verts.extend(vs);polys.extend(tuple(n+i for i in f) for f in fs)
 return BVHTree.FromPolygons(verts,polys,all_triangles=False)
def bounds(v):
 return [[round(min(p[k] for p in v),5),round(max(p[k] for p in v),5)] for k in range(3)]
def outline(items,look,horiz,up):
 look,horiz,up=map(Vector,(look,horiz,up));tree=bvh(items)
 lines=[]
 for name,vs,fs,ns,tri in items:
  edge=defaultdict(list)
  for j,f in enumerate(fs):
   for a,b in zip(f,f[1:]+f[:1]):edge[tuple(sorted((a,b)))].append(j)
  for (a,b),f in edge.items():
   if len(f)==2:
    n1,n2=ns[f[0]],ns[f[1]];d1=n1.dot(look);d2=n2.dot(look)
    silhouette=(d1>0)!=(d2>0)
    sharp=n1.dot(n2)<math.cos(math.radians(28))
    if not silhouette and not sharp: continue
    if not silhouette and max(d1,d2)<-0.005:continue
   else: silhouette=True
   p,q=vs[a],vs[b];u=(p.dot(horiz),p.dot(up));v=(q.dot(horiz),q.dot(up))
   l=math.hypot(u[0]-v[0],u[1]-v[1])
   if l<0.0013:continue
   # Visibility checked at each subsegment midpoint against all opaque geometry.
   n=max(1,min(15,math.ceil(l/.018)));open_t=None
   for j in range(n):
    t=(j+.5)/n;w=p.lerp(q,t);hit=tree.ray_cast(w+look*4,-look,4.015)
    visible=hit[0] is None or hit[3]>=3.9982
    if visible and open_t is None:open_t=j/n
    if not visible and open_t is not None:
     z=j/n;lines.append([u[0]+(v[0]-u[0])*open_t,u[1]+(v[1]-u[1])*open_t,u[0]+(v[0]-u[0])*z,u[1]+(v[1]-u[1])*z,1 if silhouette else 0]);open_t=None
   if open_t is not None:lines.append([u[0]+(v[0]-u[0])*open_t,u[1]+(v[1]-u[1])*open_t,*v,1 if silhouette else 0])
 return lines
a=collect(1,names); allv=[v for _,vs,*_ in a for v in vs]
extent=bounds(allv)
b=collect(192,names)
interna=collect(64,names[3:])
out={'bounds':extent,'views':{},'objects':{name:bounds(vs) for name,vs,*_ in a},'source':os.path.basename(bpy.data.filepath)}
for n,items,look,h,u in [('frontal',a,(0,-1,0),(1,0,0),(0,0,1)),('lateral',a,(1,0,0),(0,1,0),(0,0,1)),('planta',a,(0,0,1),(1,0,0),(0,1,0)),('posterior',a,(0,1,0),(-1,0,0),(0,0,1)),('servicio',b,(0,-1,0),(1,0,0),(0,0,1)),('interior',interna,(0,-1,0),(1,0,0),(0,0,1)),('interior_lateral',interna,(1,0,0),(0,1,0),(0,0,1))]:
 out['views'][n]=outline(items,look,h,u);print('VIEW',n,len(out['views'][n]),flush=True)
# Real longitudinal plane x=0: intersection lines of all model triangles.
section=[]
for name,vs,faces,normals,tri in a:
 for ids in tri:
  p=[vs[i] for i in ids]
  pts=[]
  for v,w in zip(p,p[1:]+p[:1]):
   if v.x*w.x<0:
    t=-v.x/(w.x-v.x);k=v.lerp(w,t);pts.append((k.y,k.z))
   elif abs(v.x)<1e-7:pts.append((v.y,v.z))
  uniq=list(dict.fromkeys((round(y,7),round(z,7)) for y,z in pts))
  if len(uniq)==2 and math.dist(*uniq)>0.0005:section.append([*uniq[0],*uniq[1],1])
out['views']['seccion_AA']=section
out['notes']=bpy.data.texts[0].as_string()
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'geometria_v4.json'),'w') as f:json.dump(out,f,separators=(',',':'))
print('Bounds',extent,'section',len(section))
