from pathlib import Path
import json, re, csv, math
from collections import defaultdict
B=Path(__file__).resolve().parent
base=(B/'crear_planos_base.py').read_text().replace('C.save()','')
# Existing overview drawings retained, with one typography.
exec(compile(base,str(B/'crear_planos_base.py'),'exec'))
D=json.loads((B/'despiece_v4.json').read_text())
groups=[(k,v) for k,v in D.items() if '|' in k]
instructions=[
("Montaje de la estructura",[
"Sobre superficie plana y con la alimentación desconectada, presentar los cuatro apoyos de neopreno bajo el pedestal y comprobar que no existe balanceo.",
"Posicionar largueros, jambas y piso de cassette con las referencias X/Y/Z del registro. Verificar escuadra y diagonales antes de fijar el casco.",
"Presentar zócalo, umbral y carcasa; comprobar que el acceso de ambos depósitos queda libre. Las uniones y secciones resistentes deben diseñarse según carga real.",
"Seleccionar material estructural, espesor y método de unión con el responsable del taller; no cortar la carcasa a partir de la envolvente rectangular."] ),
("Montaje de la puerta",[
"Presentar la hoja respecto a las jambas; alinear los dos pasadores con los apoyos fijos y móviles. Comprobar el giro manual sin roces antes de fijar.",
"Montar nervaduras, empuñadura y burlete desmontables. El burlete no constituye una clasificación de estanqueidad.",
"Comprobar la extracción completa de ambos depósitos con la puerta abierta. Prever enclavamiento que inhiba accionamientos durante servicio.",
"Definir bisagras, tornillería y cierre comerciales tras medir esfuerzos y holguras; no inferir diámetros de tornillo de las cabezas representadas."] ),
("Montaje de la entrada",[
"Presentar cuerpo superior, frente y marco sin modificar la boca nominal de 345 × 95 mm. El borde interior no debe generar aristas cortantes.",
"Alinear travesaño, tapa curvada y alojamiento posterior, conservando acceso para mantenimiento de la electrónica.",
"Montar visor e indicadores y mantener la rejilla separada de la trayectoria húmeda de residuos. La ventilación real se dimensiona con disipación medida.",
"Verificar paso libre con muestras representativas; el vaso rígido Ø120 × 113 mm queda excluido. La ampliación a 125 mm es una opción futura, no parte de V4."] ),
("Montaje de inspección y retención",[
"Instalar paredes, apoyos, testero y labio; alinear la superficie de retorno con la bandeja en posición plana.",
"Centrar eje y bujes de bandeja y protector; verificar a mano sus recorridos separados, sin objetos ni energía. La bandeja útil es de 292 × 159 mm.",
"Fijar óptica cenital, difusores y sensores de presencia en las posiciones medidas; comprobar encuadre/iluminación con las muestras reales.",
"El pasador y leva son conceptos geométricos; seleccionar dispositivos de bloqueo comprobables antes de accionar. No habilitar descarga si no se verifica protección cerrada."] ),
("Montaje del distribuidor",[
"Presentar las guías de caída y faldón bajo la zona de inspección, sin invadir su recorrido de giro.",
"Alinear eje longitudinal en apoyos y montar placa basculante, labios y pantalla posterior. Confirmar que las rutas A/B no cruzan.",
"Presentar el reductor conceptual en la zona posterior. Elegir motor, acoplamiento y finales de carrera con los datos de par, carga y recorrido medidos.",
"Girar manualmente con objetos inertes y confirmar ausencia de colisiones, arrastre y acumulación. No alimentar actuadores hasta validar las protecciones."] ),
("Montaje de los depósitos",[
"Situar rieles A/B sobre el piso de cassette; comprobar paralelismo y colocación de los retenes traseros.",
"Colocar las cubetas A orgánico y B inorgánico según las posiciones X negativas y positivas respectivamente; incluir asas y pestañas de carga.",
"Probar inserción y extracción manual con las cubetas vacías y con una carga de ensayo acordada. El volumen útil requiere medición del interior, no de la caja exterior.",
"Usar cubetas de PP lavable o equivalente compatible; validar resistencia y limpieza. No permitir derrames hacia motores o cableado."] )
]
def extent(v):return [(b-a)*1000 for a,b in v]
def fmt(v):return f'{v:.1f}'.rstrip('0').rstrip('.') if (v%1) else f'{v:.0f}'
def sized(v):return ' × '.join(fmt(round(x,1)) for x in extent(v))
def code_name(x):return re.sub(r'\.\d{3}$','',x)
def textwrap_height(text,width,sz=10,lead=12):
 q=Paragraph(text,ParagraphStyle('s',fontName='Sans',fontSize=sz,leading=lead));return q.wrap(width*mm,9999)[1]/mm
def fit_view(data,name,x,y,ww,hh,scale):
 l=data['views'][name];f=1000/scale
 mnx=min(min(a,c) for a,b,c,d,k in l);mxx=max(max(a,c) for a,b,c,d,k in l)
 mny=min(min(b,d) for a,b,c,d,k in l);mxy=max(max(b,d) for a,b,c,d,k in l)
 cx=x+(ww-(mxx-mnx)*f)/2-mnx*f;cy=y+(hh-(mxy-mny)*f)/2-mny*f
 for a,b,c,d,k in l:line(cx+a*f,cy+b*f,cx+c*f,cy+d*f,ink,.28 if k else .14)
 return (cx+mnx*f,cy+mny*f,cx+mxx*f,cy+mxy*f)
def scale_for(data, name, ww,hh):
 l=data['views'][name];x=max(max(a,c) for a,b,c,d,k in l)-min(min(a,c) for a,b,c,d,k in l);y=max(max(b,d) for a,b,c,d,k in l)-min(min(b,d) for a,b,c,d,k in l)
 return next(s for s in [1,2,2.5,3,4,5,6,8,10,12,15,20] if 1000*x/s<=ww and 1000*y/s<=hh)
def view_dim(data,name,x,y,ww,hh,scale=None):
 s=scale or scale_for(data,name,ww-18,hh-18)
 x1,y1,x2,y2=fit_view(data,name,x+9,y+8,ww-18,hh-18,s)
 axes={'frontal':(0,2),'lateral':(1,2),'planta':(0,1)}[name]
 # Nominal limits from actual vertices, even when a bevel is not drawn.
 xx,yy=[extent(data['bounds'])[a] for a in axes]
 mx,my=(x1+x2)/2,(y1+y2)/2; x1,x2=mx-xx/(2*s),mx+xx/(2*s);y1,y2=my-yy/(2*s),my+yy/(2*s)
 dh(x1,x2,y1-4,y1,fmt(round(xx,1)))
 dv(x1-5,y1,y2,x1,fmt(round(yy,1)))
 ct(x+ww/2,y2+7,name.capitalize()+'  1:'+fmt(s),f='Bold',sz=9,cl=slate)
 return s
# CSV register: every mesh with global bounding box; no hidden geometry assumed to be standalone fabrication.
register=root/'design/registro_piezas_v4.csv'
with register.open('w',newline='',encoding='utf-8') as f:
 writer=csv.writer(f);writer.writerow(['id','grupo','objeto_blender','xmin_mm','xmax_mm','ymin_mm','ymax_mm','zmin_mm','zmax_mm','ancho_mm','fondo_mm','alto_mm','alcance'])
 for gi,(name,data) in enumerate(groups,1):
  for j,(on,b) in enumerate(data['objects'].items(),1):
   writer.writerow([f'{gi:02}.{j:02}',name,on,*[round(a*1000,3) for q in b for a in q],*[round(a,3) for a in extent(b)],'Envolvente global F1; no cota de corte ni tolerancia'])
# All family tables, two orthogonal projections, instructions. Distinct family rows include repeats.
for gi,(name,data) in enumerate(groups,1):
 title=name.split('| ')[1]
 header(f'A-{gi+4:02}',title,'Despiece por conjunto · posición de reposo F1 · cotas de envolvente, en mm.','INDICADA')
 # 2 views left: use 94 mm each, heights 138
 s=max(scale_for(data,t,79,125) for t in ['frontal','lateral']);view_dim(data,'frontal',17,95,97,143,s);view_dim(data,'lateral',119,95,97,143,s)
 # visual notes, bottom instructions
 txt(17,83,'Montaje',f='Bold',sz=11)
 y=76
 for n,step in enumerate(instructions[gi-1][1],1):
  txt(17,y-3,str(n).zfill(2),f='Bold',sz=10,cl=accent)
  y=p(28,y,187,step,9.8,12.2)-3.5
 # table & notes right
 txt(225,240,'Piezas del conjunto',f='Bold',sz=11)
 txt(225,233,'Familia / referencia Blender',f='Bold',sz=9,cl=slate);rt(352,233,'Ud.',f='Bold',sz=9,cl=slate);rt(404,233,'X × Y × Z (mm)',f='Bold',sz=9,cl=slate)
 fam=defaultdict(list)
 for on,b in data['objects'].items():fam[code_name(on)].append(b)
 y=227
 for idx,(on,bs) in enumerate(fam.items(),1):
  # symbols every model family; differences are ranges, catalog records every instance separately
  es=[tuple(round(e,1) for e in extent(b)) for b in bs]
  if len(set(es))==1: measure=sized(bs[0])
  else: measure='variable; registro CSV'
  name_text=on.replace(' · ',' / ').replace(' | ',' / ')
  ht=max(5.9,textwrap_height(name_text,116,8.8,10.3)+1.6)
  if idx%2==0:box(224,y-ht+1,180,ht,'#f3f3f3')
  p(225,y,116,name_text,8.8,10.3)
  rt(352,y-3.2,str(len(bs)),sz=8.7);rt(404,y-3.2,measure,sz=8.7)
  y-=ht
 txt(225,y-5,f'{len(data["objects"])} objetos de malla; {len(fam)} familias.',f='Bold',sz=9)
 ynote=p(225,y-10,179,'Cajas envolventes, no medidas de chapa plana. Coordenadas de cada objeto en registro_piezas_v4.csv; radios y orificios en el modelo editable.',9.3,12,slate)
 if ynote>121:
  view_dim(data,'planta',225,35,179,min(ynote-44,95))
 end()
# A-11 operations: two rows 3 frames, each paired with text
header('A-11','Ciclo mecánico y posiciones','Proyecciones de la animación existente. No representan accionamiento ni enclavamiento verificados.','INDICADA')
stages=[(32,'Retención','Exceso u oclusión: mantener bandeja plana y bloqueada.'),(64,'Inspección','Capturar la imagen con iluminación estable y decidir.'),(96,'Descarga A','Solo con acceso protegido y posición A comprobada.'),(128,'Descarga B','Solo con acceso protegido y posición B comprobada.'),(160,'Sin señal','No iniciar descarga; conservar el estado seguro.'),(192,'Servicio','Puerta abierta, salida cerrada; accionamientos inhibidos.')]
for i,(frame,title,body) in enumerate(stages):
 x=17+(i%3)*130;y=143-(i//3)*113;data=D[f'F{frame}'];s=scale_for(data,'frontal',110,76)
 fit_view(data,'frontal',x,y+23,111,77,s)
 txt(x,y+17,f'F{frame}  |  {title}',f='Bold',sz=11);rt(x+110,y+17,'1:'+fmt(s),sz=9,cl=slate)
 p(x,y+13,118,body,9.4,12,slate)
end()
# A-12 Materials and engineering choices
header('A-12','Especificaciones de fabricación','Propuestas para prototipo de taller; validar la selección antes de emitir órdenes de corte.','S/E')
def section_text(x,y,w,title,body):
 txt(x,y,title,f='Bold',sz=11);return p(x,y-6,w,body,11.2,15.1,slate)
y=240
for title,body in [
("Estructura y carcasa","Chasis y carcasa: considerar acero plegado o aluminio con refuerzos. El modelo no define aleación, temple, espesores comerciales, soldaduras ni capacidad de carga. Establecer estos valores mediante cálculo, pruebas de estabilidad y métodos del taller."),
("Superficies en contacto","Bandeja, guías y depósitos: considerar polipropileno o acero inoxidable con superficies lisas, resistentes a humedad y limpieza. Evitar juntas que acumulen líquidos. Los depósitos se representan como PP; no hay proveedor ni referencia comercial confirmados."),
("Óptica y protección","Protector rígido, difusores, cubierta de cámara y paso de cable deben ser compatibles con limpieza. El protector requiere resistencia a impacto, fijaciones cautivas y una posición comprobada antes de movimiento."),
("Uniones y tolerancias","Especificar tornillería, ejes, rodamientos/bujes, soldadura o remaches después de definir materiales. Medir y registrar holguras de puerta, rieles, bandeja y desviador. No asignar tolerancias arbitrarias; hacer una maqueta manual y comprobar interferencias."),
]:
 y=section_text(17,y,184,title,body)-15
y=240
for title,body in [
("Referencias y método de acotación","Origen: coordenadas del ensamble Blender. X positivo hacia la derecha vista desde el frente, Y hacia la parte posterior y Z hacia arriba. El punto más bajo de los apoyos está en Z = 5 mm; para altura desde el piso, restar 5 mm. Medidas nominales digitales, sin tolerancias."),
("Preparación del trabajo","1. Revisar las seis familias y abrir el .blend. 2. Elegir materiales y espesores; elaborar desarrollos de chapa o modelos de manufactura con radios, taladros y solapes. 3. Crear planos de piezas y lista de compra. 4. Revisar cada medida contra el CSV y construir una maqueta sin energía."),
("Herramientas y procedimientos","Instrumentos recomendados: calibrador, cinta, escuadra, báscula, multímetro y útiles del proceso elegido. La herramienta de corte/plegado, EPP y método de sujeción dependen de material y taller. Retirar rebabas, redondear bordes y comprobar fijaciones antes de ensamblar."),
("Control de cambios","Registrar fecha, modificación, pieza, cota anterior/nueva y motivo. Si cambia la entrada, el eje, la envolvente o la óptica, repetir ensayo de paso, recorrido, encuadre y seguridad. Mantener la revisión V4 original como referencia."),
]:
 y=section_text(219,y,184,title,body)-15
end()
# A-13 logical electrical topology; no invented engineering
header('A-13','Arquitectura eléctrica y control','Diagrama funcional propuesto. No es un esquema de cableado listo para instalación.','S/E')
def node(x,y,ww,hh,a,b):
 box(x,y,ww,hh,'#f1f1f1');txt(x+3,y+hh-7,a,f='Bold',sz=10);p(x+3,y+hh-11,ww-6,b,9,11,slate)
def arrow(x1,y1,x2,y2):
 line(x1,y1,x2,y2,ink,.24); ang=math.atan2(y2-y1,x2-x1)
 for v in [-.55,.55]:line(x2,y2,x2-3*math.cos(ang+v),y2-3*math.sin(ang+v),ink,.24)
node(17,199,70,35,'Cámara + luz','Captura e iluminación controlada.');node(103,199,90,35,'Control de visión','Modelo R13: 96 × 96 RGB.');node(211,199,87,35,'Control de ciclo','Validar condiciones y destinos.');node(316,199,87,35,'Actuación','Bandeja, bloqueo y desvío.')
arrow(87,216,103,216);arrow(193,216,211,216);arrow(298,216,316,216)
node(211,149,87,32,'Entradas verificables','Presencia, puerta, protector y posiciones.');arrow(254,181,254,199)
node(316,149,87,32,'Potencia protegida','Fuente, protección y controladores por definir.');arrow(360,181,360,199)
node(17,149,176,32,'Inhibición independiente requerida','La salida de IA no debe accionar directamente motores. Ante fallo, detener; servicio con alimentación aislada.');arrow(193,165,211,165)
left=[("1. Dimensionamiento pendiente","Seleccionar plataforma (ESP32-CAM es objetivo, no integración demostrada), interfaz de cámara, sensores, motor/reductor, tensión, corriente, protecciones, fuente y conectores. Verificar consumo de arranque, calentamiento y disponibilidad de memoria."),
("2. Ruta de señal","Capturar, preprocesar, estimar clase y calidad de luz; aplicar umbrales R13. Enviar solo una solicitud de destino A/B o retener. El controlador verifica puerta cerrada, protector asegurado, estado de los ejes y ausencia de fallo antes de maniobrar.")]
right=[("3. Ruta de energía","Proponer alimentación de baja tensión aislada y certificada, con protección adecuada. Separar cableado de lógica y potencia, y protegerlo del agua y del movimiento. La instalación de red, si existe, debe realizarla personal competente."),
("4. Registro del ciclo","Guardar identificador de muestra, versión de modelo, calidad de imagen, probabilidades, decisión, posición verificada, destino real, incidencia y tiempos. El firmware, plano de bornes y calibres de conductor requieren componentes seleccionados y ensayos.")]
for x,items in [(17,left),(219,right)]:
 y=126
 for a,b in items:y=section_text(x,y,184,a,b)-11
end()
# A-14 acceptance
header('A-14','Protocolo de montaje y validación','Verificación gradual. Los ensayos físicos se encuentran pendientes; no hay resultados simulados presentados como mediciones.','S/E')
tests=[
('P01','Medidas y estabilidad','Medir envolvente, diagonales, boca, superficie útil, apoyos y asiento sobre plano; comprobar estabilidad sin carga y con carga definida por el taller.','Registrar valores; no liberar con balanceo o deformación.'),
('P02','Recorridos manuales','Sin energía, mover puerta, protector, bandeja y desviador; medir ángulos y holguras en todo el recorrido; probar extracción de cubetas.','Sin colisiones, atrapamientos ni roces anormales.'),
('P03','Carga de entrada','Probar piezas compatibles, dos objetos, oclusiones, envolturas y vaso excluido; comprobar retorno hacia boca con sistema detenido.','Retener ante exceso o duda; no introducir manos con energía.'),
('P04','Caída y depósitos','Con piezas inertes, primero accionar a mano; comprobar depósito A/B, rebotes, atascos y residuos en guía.','Registrar destino real y fallo; no liberar con caída fuera del depósito.'),
('P05','Visión y luz','Tomar imágenes propias con cámara en posición final, luz normal/atenuada y sin luz; reservar casos para prueba independiente.','Matriz de confusión, cobertura, errores y tiempos por condición.'),
('P06','Enclavamiento','Con pruebas controladas supervisadas: simular señal ausente, sensor desconectado, puerta no cerrada, atasco, pérdida de energía.','Bloquear nuevas descargas, parar de forma segura; recuperación manual autorizada.'),
('P07','Mantenimiento','Desenergizar y verificar ausencia de movimiento; retirar depósitos y limpiar superficies. Revisar juntas, aislantes, cables y fijaciones.','Reponer todos los protectores; ensayo funcional antes de volver al servicio.'),
('P08','Validación integrada','Tras P01-P07, realizar ciclos repetidos con tipos y cargas definidos previamente y comparar predicción con destino observado.','Registrar cada ciclo, revisión y fallos; no declarar capacidad ni confiabilidad sin resultados.')]
txt(18,237,'ID',f='Bold',sz=9);txt(35,237,'Ensayo',f='Bold',sz=9);txt(97,237,'Método',f='Bold',sz=9);txt(273,237,'Criterio de evaluación',f='Bold',sz=9)
y=231
for i,(id,a,b,c) in enumerate(tests):
 ht=max(textwrap_height(b,170,9.8,12.8),textwrap_height(c,130,9.8,12.8),textwrap_height(a,58,10,13))+5
 if i%2:box(16,y-ht+1,389,ht,'#f1f1f1')
 txt(18,y-3,id,f='Bold',sz=10,cl=accent);p(35,y,58,a,10,13);p(97,y,170,b,9.8,12.8);p(273,y,130,c,9.8,12.8);y-=ht
y-=5
txt(17,y,'Criterio de liberación',f='Bold',sz=11)
p(17,y-5,386,'Revisión técnica del taller, criterios cuantitativos acordados antes del ensayo, y registro firmado de mediciones. Hasta entonces, documento de proyecto y montaje preliminar, no equipo apto para uso público ni plano certificado de fabricación.',10.5,14,slate)
end()

# Individual mesh details: 12 critical parts, 3 projections per part.
details=json.loads((B/'detalles_v4.json').read_text())
part_notes=[
"Hoja y alojamiento de empuñadura; revisar los dos apoyos contra las bisagras. El borde de la hoja requiere desarrollo, material y espesor.",
"Perfil continuo de entrada. La abertura interior nominal es 345 × 95 mm; sus radios y el perfil se reproducen desde la malla.",
"Guía interna de entrada. Revisar continuidad hacia el labio fijo; no reducir el paso útil.",
"Base solidaria de bandeja. Superficie efectiva 292 × 159 mm con pestañas montadas; el eje se documenta por separado.",
"Placa del protector en reposo. Piezas de retorno lateral y eje se montan en el conjunto A-08.",
"Eje de la bandeja. Dimensiones geométricas de cilindro; ajuste, material y soporte aún por calcular.",
"Placa del desviador. Confirmar ángulos A/B, rigidez y holgura con paredes durante el giro.",
"Eje longitudinal del desviador. Verificar acoplamiento, cargas y bujes a partir de componentes seleccionados.",
"Cubeta A. Envolvente de la cubeta, sin pestaña, asa y nervios auxiliares; B tiene igual geometría nominal en el lado opuesto.",
"Riel A. Comprobar que la cubeta no se traba ni sale involuntariamente; repetir montaje en B.",
"Larguero izquierdo. La pieza derecha es simétrica; los taladros y la sección de chapa requieren detalle de manufactura.",
"Piso de cassette. Ajustar al chasis y comprobar acceso frontal. Especificar material, sellos y uniones para contener derrames."
]
for page in range(4):
 header(f'A-{15+page:02}',f'Detalles de piezas ({page+1}/4)','Proyecciones aisladas extraídas de las mallas V4. Dimensiones de piezas, no desarrollos de corte.','INDICADA')
 for i,(nm,data) in enumerate(list(details.items())[page*3:page*3+3]):
  y=174-i*73
  txt(17,y+69,f'D{page*3+i+1:02}  {nm.split(" |")[0].split(" ·")[0]}',f='Bold',sz=12)
  sc=max(scale_for(data,t,66,38) for t in ['frontal','lateral','planta'])
  for idx,tag in enumerate(['frontal','lateral','planta']):
   pair={'frontal':(0,2),'lateral':(1,2),'planta':(0,1)}[tag]
   v=[extent(data['bounds'])[a] for a in pair]
   zoom=scale_for(data,tag,66,38) if max(v)/sc<9 else sc
   view_dim(data,tag,17+idx*86,y+3,84,56,zoom)
  txt(281,y+55,'X / Y / Z (mm)',f='Bold',sz=9)
  txt(281,y+48,sized(data['bounds']),sz=11)
  txt(281,y+40,'Origen mínimo: '+' / '.join(fmt(round(a*1000,1)) for a,b in data['bounds']),sz=9)
  p(281,y+29,121,part_notes[page*3+i],9.1,11.5,slate)
 end()

header('A-19','Verificación digital','Resultados de software y geometría. Consultar los registros JSON y el informe de revisión.','S/E')
txt(17,248,'Geometría y movimiento',f='Bold',sz=12)
checks=[
('G01','Envolvente exterior','644 × 559.5 × 1063 mm'),
('G02','Separación X entre cubetas','20 mm entre cuerpos; 16 mm entre pestañas'),
('G03','Margen lateral en cassette','26 mm a cada lado (envolventes)'),
('G04','Altura relativa cubeta / riel','2 mm entre límites nominales'),
('G05','Óptica, 35 segmentos geométricos','35 libres / 35; no es prueba de cámara'),
('G06','Animación, 192 fotogramas','8 pares de mallas cruzadas; revisión pendiente'),
]
yy=237
for k,a,b in checks:
 txt(17,yy,k,f='Bold',sz=9);txt(31,yy,a,sz=10);txt(116,yy,b,sz=10);yy-=9
txt(17,174,'Cruces detectados',f='Bold',sz=11)
p(17,168,185,'Bandeja/eje, placa/eje y protector/eje: contactos geométricos de conjuntos giratorios. Protector/pasador: posible contacto intencional; verificar montaje. Protector/pestañas (dos piezas): cruce en 65 fotogramas por par. Puerta/umbral y puerta/casco: cruce en 191 fotogramas por par, revisar holguras y trayectoria. Un cruce de triángulos no cuantifica penetración ni certifica seguridad.',10.2,14)
txt(17,118,'Resultados reproducidos',f='Bold',sz=11)
p(17,112,185,'Las tres extracciones de Blender coinciden byte a byte con los registros geométricos. Las seis figuras científicas se regeneraron con coincidencia píxel a píxel. La geometría y el entrenamiento se auditan por separado.',10.2,14)
txt(219,248,'Modelo R13 (CPU)',f='Bold',sz=12)
p(219,239,184,'Checkpoint identificado por SHA-256, 37,585 parámetros, carga estricta sin error. Cinco tamaños/modos de imagen procesados correctamente. 640 entradas sintéticas en cinco condiciones; salida finita y repetición exacta, retención en oscuridad. Tiempo de 300 ciclos de software: mediana 2.1576 ms; p95 3.4186 ms; p99 9.9870 ms. No incluye captura ni ESP32.',10.2,14)
txt(219,182,'RealWaste: repetición con imágenes originales',f='Bold',sz=11)
p(219,176,184,'357 imágenes de prueba descargadas del repositorio UCI, cada una verificada por SHA-256. Las tres matrices de confusión y recuentos coincidieron exactamente con los registros R13.',10.2,14)
cols=['Luz','Correctas','Erróneas','Retenidas']
for xx,a in zip([219,283,327,368],cols):txt(xx,155,a,f='Bold',sz=9)
for i,row in enumerate([('Normal','328','3','26'),('Atenuada','288','1','68'),('Sin luz','0','0','357')]):
 for xx,a in zip([219,283,327,368],row):txt(xx,145-i*9,a,sz=10)
txt(219,109,'Pendientes de vida real',f='Bold',sz=11)
p(219,103,184,'Medición física de materiales, dimensiones y cargas; construcción, ensamblaje y seguridad; prueba de temperatura y consumo; encuadre y exposición real; inferencia ESP32-CAM; detección de manos y de atascos; separación efectiva, mantenimiento y ciclos bajo carga. Reentrenamiento completo y repetición de las otras fuentes requieren los activos autorizados. No se declara aprobación física.',10.2,14)
end()
C.save()
