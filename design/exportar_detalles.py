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


keys=['Puerta principal | chapa de una pieza','Marco pasante · perfil continuo por dentro y fuera','Borde interior corto de la boca existente','Bandeja compacta basculante | base solidaria','Protector físico de acceso · superficie continua','Eje de salida de bandeja','Placa basculante intercambiable','Eje en bujes cerrados','Cubeta A · ORGÁNICO | polipropileno moldeado','Riel de rodadura A','Larguero plegado','Piso estanco | cassette de cubetas']
out={};items=collect(1,names)
for n in keys:
 part=[v for v in items if v[0]==n];assert len(part)==1
 out[n]={'bounds':bounds(part[0][1]),'views':{}}
 for tag,l,h,u in [('frontal',(0,-1,0),(1,0,0),(0,0,1)),('lateral',(1,0,0),(0,1,0),(0,0,1)),('planta',(0,0,1),(1,0,0),(0,1,0))]:
  out[n]['views'][tag]=outline(part,l,h,u)
 print(n,flush=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detalles_v4.json'),'w') as f:json.dump(out,f,separators=(',',':'))
