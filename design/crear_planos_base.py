from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.pagesizes import A3,landscape
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
import json,math
B=Path(__file__).resolve().parent;root=B.parent
g=json.loads((B/'geometria_v4.json').read_text())
fonts=root/'assets/fonts'
for name,fn in [('Sans','IBMPlexSans_400Regular.ttf'),('Bold','IBMPlexSans_700Bold.ttf')]:pdfmetrics.registerFont(TTFont(name,str(fonts/fn)))
W,H=landscape(A3); w=W/mm;h=H/mm
C=canvas.Canvas(str(root/'docs'/'Plano_arquitectonico_V4.pdf'),pagesize=(W,H),initialFontName='Sans')
C.setTitle('Plano arquitectónico del prototipo V4')
C.setAuthor('Ángel Arnulfo Zamora Adame, Aguilera Esparza Jesús Alexander, Cristian Ramírez')
ink='#111111'; slate='#333333'; accent='#111111'; soft='#666666'; paper='#ffffff'; pale='#f2f2f2'
def col(v):return HexColor(v)
def txt(x,y,t,f='Sans',sz=9,cl=ink):
 C.setFont(f,sz);C.setFillColor(col(cl));C.drawString(x*mm,y*mm,t)
def rt(x,y,t,f='Sans',sz=9,cl=ink):
 C.setFont(f,sz);C.setFillColor(col(cl));C.drawRightString(x*mm,y*mm,t)
def ct(x,y,t,f='Sans',sz=9,cl=ink):
 C.setFont(f,sz);C.setFillColor(col(cl));C.drawCentredString(x*mm,y*mm,t)
def p(x,top,width,text,sz=11,lead=14,cl=ink):
 q=Paragraph(text,ParagraphStyle('body',fontName='Sans',fontSize=sz,leading=lead,textColor=col(cl)))
 _,ht=q.wrap(width*mm,9999);q.drawOn(C,x*mm,top*mm-ht);return top-ht/mm
def line(x1,y1,x2,y2,cl=ink,lw=.25,dash=None):
 C.setStrokeColor(col(cl));C.setLineWidth(lw*mm);C.setDash(dash or []);C.line(x1*mm,y1*mm,x2*mm,y2*mm)
def box(x,y,ww,hh,fill=pale):C.setFillColor(col(fill));C.rect(x*mm,y*mm,ww*mm,hh*mm,stroke=0,fill=1)
def header(k,title,subtitle,scale='INDICADA'):
 C.bookmarkPage(k);C.addOutlineEntry(k+' | '+title,k,level=0)
 # A3 drawing frame and integrated lower-right title block.
 line(12,12,408,12,ink,.30);line(408,12,408,285,ink,.30)
 line(408,285,12,285,ink,.30);line(12,285,12,12,ink,.30)
 line(12,39,408,39,ink,.22);line(216,12,216,39,ink,.22);line(345,12,345,39,ink,.22)
 txt(16,33,'NOTAS DE LÁMINA',f='Bold',sz=8.4)
 p(16,29,194,subtitle,8.7,10.7,ink)
 txt(16,16,'Documento preliminar de proyecto · no autorizado para fabricación',sz=8.1)
 txt(220,33,'CLASIFICADOR DE RESIDUOS',sz=8.5)
 txt(220,26,title,f='Bold',sz=13)
 txt(220,20,'Ángel Arnulfo Zamora Adame  /  Aguilera Esparza Jesús Alexander',sz=7.7)
 txt(220,15,'Cristian Ramírez',sz=7.7)
 txt(349,33,'LÁMINA',sz=7.8);rt(404,27,k,f='Bold',sz=17)
 txt(349,21,f'A3  |  {scale}',sz=8.1);txt(349,15,'23.12.2026  |  REV. 04',sz=8.1)
 C.saveState()
 C.translate(0,18*mm)
def end():
 C.restoreState();C.showPage()
def image(x,y,width,height,filename):
 C.drawImage(str(root/'renders'/{'01_Front_Producto.png':'01_tres_cuartos.png','04_Mecanismo_Interno.png':'04_depositos.png'}[filename]),x*mm,y*mm,width*mm,height*mm,preserveAspectRatio=True,anchor='c',mask='auto')
def draw_view(name,x,y,scale):
 lines=g['views'][name]
 # origin at given x,y; geometry meters -> print millimeters at 1:scale.
 f=1000/scale
 for a,b,c,d,kind in lines:
  line(x+a*f,y+b*f,x+c*f,y+d*f,ink,.33 if kind else .16)
def tick(x,y,orient):
 if orient=='h':line(x-1.4,y-1.4,x+1.4,y+1.4,accent,.21)
 else:line(x-1.4,y-1.4,x+1.4,y+1.4,accent,.21)
def dh(x1,x2,y,yobj,label):
 for x in [x1,x2]:line(x,yobj,x,y+2,soft,.13);tick(x,y,'h')
 line(x1,y,x2,y,accent,.16);ct((x1+x2)/2,y+2,label,f='Bold',sz=9,cl=accent)
def dv(x,y1,y2,xobj,label):
 for y in [y1,y2]:line(xobj,y,x+2,y,soft,.13);tick(x,y,'v')
 line(x,y1,x,y2,accent,.16)
 C.saveState();C.translate((x-2.7)*mm,(y1+y2)*mm/2);C.rotate(90);C.setFillColor(col(accent));C.setFont('Bold',9);C.drawCentredString(0,0,label);C.restoreState()
def leader(x1,y1,x2,y2,x3,y3,n):
 line(x1,y1,x2,y2,accent,.17);line(x2,y2,x3,y3,accent,.17)
 C.setFillColor(col(accent));C.circle(x1*mm,y1*mm,.8*mm,stroke=0,fill=1)
 C.setStrokeColor(col(accent));C.setLineWidth(.18*mm);C.circle(x3*mm,y3*mm,3.6*mm,stroke=1,fill=0)
 ct(x3,y3-1.2,str(n),f='Bold',sz=9,cl=accent)
def label(x,y,n,title,body,width=81):
 txt(x,y,str(n).zfill(2),f='Bold',sz=11,cl=accent)
 txt(x+10,y,title,f='Bold',sz=11)
 return p(x+10,y-4,width-10,body,9.8,12.7,slate)
def scale_bar(x,y,scale,mmreal=100):
 ln=mmreal/scale;line(x,y,x+ln,y,ink,.28);line(x,y-1,x,y+1,ink,.25);line(x+ln,y-1,x+ln,y+1,ink,.25);txt(x,y+3,f'{mmreal} mm',sz=8,cl=slate)
# Sheet 01. Product and scope.
header('A-01','Memoria e índice del proyecto','Prototipo digital: geometría V4, no certificado ni validado físicamente.','S/E')
image(17,35,179,217,'01_Front_Producto.png')
txt(214,239,'Contenedor con inspección por visión artificial',f='Bold',sz=13)
p(214,233,186,'Recibe un residuo por la boca frontal, inspecciona la pieza con cámara cenital y luz controlada y, según la decisión, dirige el material a uno de dos depósitos o lo retiene. El modelo Blender representa el ensamble y los estados de operación.',11,15)
txt(214,202,'Envolvente nominal (mm)',f='Bold',sz=11)
txt(214,194,'644 ancho  /  559.5 fondo  /  1063 alto',sz=11)
txt(214,178,'Índice de láminas',f='Bold',sz=12)
rows=[('A-02 a A-04','Alzados, planta, sección y ensamble'),('A-05 a A-10','Despiece por conjunto e instrucciones de montaje'),('A-11','Estados del ciclo mecánico'),('A-12','Materiales y criterios de fabricación'),('A-13','Arquitectura de control y alimentación'),('A-14','Protocolo de montaje y pruebas'),('A-15 a A-18','Detalles ortogonales de doce piezas'),('A-19','Resultados de verificación digital')]
y=171
for k,v in rows:
 txt(214,y,k,f='Bold',sz=10);txt(252,y,v,sz=10);y-=8.5
txt(214,93,'Criterio de revisión',f='Bold',sz=11)
p(214,87,186,'El ensamble y las pruebas de software pueden reproducirse con los archivos de evidencia. El equipo físico requiere selección de materiales, accionamientos, tolerancias y ensayos antes de su uso.',10,13)
p(214,55,186,'Las cotas se expresan en milímetros. La geometría original, el registro de 164 objetos y los scripts de extracción se conservan para revisión. No se han fijado espesores, materiales definitivos, tolerancias o componentes eléctricos.',10,13)
end()
# A-02: two principal elevations at scale 1:5, width 128.8 and depth 111.9; footer.
header('A-02','Alzados y envolvente','Proyecciones ortogonales extraídas de las mallas del modelo. Cotas en milímetros.','1:5')
f=200;z0=31
#  x extent +/-64.4
x1=103;x2=272
draw_view('frontal',x1,z0,5);draw_view('lateral',x2,z0,5)
dh(x1-64.4,x1+64.4,25,z0+1,'644')
dv(29,z0+1,z0+213.6,x1-64.4,'1,063')
dh(x2-56.2,x2+55.7,25,z0+1,'559.5')
dv(338,z0+1,z0+213.6,x2+55.7,'1,063')
# front opening as defined in notes, not infer from outer detail
leader(x1,z0+181,x1+22,z0+194,180,z0+194,1)
leader(x1+18,z0+104,x1+38,z0+119,180,z0+119,2)
leader(x2+50,z0+126,x2+65,z0+141,349,z0+141,3)
ct(103,246,'1  Frontal  1:5',f='Bold',sz=10,cl=slate)
ct(272,246,'2  Lateral  1:5',f='Bold',sz=10,cl=slate)
label(352,224,1,'Boca de acceso','Luz nominal de 345 × 95 mm; esquinas redondeadas.',width=52)
label(352,177,2,'Puerta de servicio','Hoja nominal 508 × 665 mm; acceso a las cubetas.',width=52)
label(352,130,3,'Carcasa','Forma compacta; bandeja y distribuidor interiores.',width=52)
p(352,77,52,'Cotas de envolvente cerrada, sin tolerancias de fabricación.',9.3,12,slate)
scale_bar(357,34,5)
end()
# A-03 plan and section. A-A plane x=0, side projection (y horizontal).
header('A-03','Planta y sección A-A','Corte longitudinal por el eje central X = 0. Geometría digital, sin espesores especificados para fabricación.','1:5')
px=96;py=157;draw_view('planta',px,py,5)
dh(px-64.4,px+64.4,95,py-56.2,'644')
dv(22,py-56.2,py+55.7,px-64.4,'559.5')
line(px,py-60,px,py+61,accent,.17,[4,3]);ct(px,py-66,'A',f='Bold',sz=11,cl=accent);ct(px,py+64,'A',f='Bold',sz=11,cl=accent)
ct(96,229,'1  Planta superior  1:5',f='Bold',sz=10,cl=slate)
txt(16,77,'Lectura del corte',f='Bold',sz=14)
p(16,70,162,'El plano A-A intersecta las piezas del ensamble en su posición inicial. Las cubetas laterales no se atraviesan completamente por este plano; su separación frontal se aprecia en A-04.',10.4,13.5,slate)
sx=263;sy=31;draw_view('seccion_AA',sx,sy,5)
ct(263,246,'2  Sección A-A  1:5',f='Bold',sz=10,cl=slate)
dv(194,sy+1,sy+213.6,sx-56.2,'1,063')
dh(sx-56.2,sx+55.7,25,sy+1,'559.5')
# camera location -0.096,1.017; tray y -0.085,z .846; opening y -.25 z .91.
leader(sx-.096*f,sy+1.017*f,300,sy+203,337,sy+203,1)
leader(sx-.085*f,sy+.846*f,303,sy+173,337,sy+173,2)
leader(sx+.02*f,sy+.59*f,303,sy+122,337,sy+122,3)
label(343,234,1,'Inspección','Cámara cenital situada sobre la bandeja.',width=61)
label(343,185,2,'Bandeja efectiva','292 × 159 mm; retorno por la misma boca.',width=61)
label(343,139,3,'Distribución','Zona de descenso y desvío A/B. Actuación conceptual.',width=61)
p(343,84,61,'No se representa una instalación eléctrica certificada ni se fijan tolerancias.',9.1,12,slate)
scale_bar(351,34,5)
end()
# A-04 front interior projection framed, 1:10 detailed.
header('A-04','Montaje y secuencia de operación','Vista frontal interna y componentes principales. La carcasa se oculta para documentar el ensamble.','1:10')
ox=85;oy=122;draw_view('interior',ox,oy,10)
txt(55,235,'Ensamble interior',f='Bold',sz=10,cl=slate)
leader(ox,oy+101.7,128,oy+105,142,oy+105,1)
leader(ox,oy+84.6,128,oy+85,142,oy+85,2)
leader(ox,oy+59,128,oy+59,142,oy+59,3)
leader(ox-12.8,oy+30,128,oy+30,142,oy+30,4)
dh(ox-24.6,ox-1,oy+7,oy+12.5,'236')
label(153,229,1,'Cámara e iluminación','Módulo geométrico de 56 × 56 × 27 mm; lente hacia abajo.',width=94)
label(153,189,2,'Bandeja y protector','Base de 301 × 170 mm; superficie útil 292 × 159 mm. Protector y bloqueo conceptuales.',width=94)
label(153,149,3,'Distribuidor','Desvío entre los dos depósitos; deflexión se representa con estados animados A y B.',width=94)
label(153,109,4,'Cubetas extraíbles','Dos unidades de 236 × 398 × 353 mm (envolvente de cada cubeta).',width=94)
# operational stages, no misleading electronics.
txt(16,101,'Secuencia prevista',f='Bold',sz=14)
for i,(name,body) in enumerate([('01  Recepción','Colocar una pieza en la boca.'),('02  Inspección','Detener el residuo y evaluar la imagen.'),('03  Decisión','Orgánico, inorgánico o retener.'),('04  Servicio','Retirar las cubetas con el ciclo detenido.')]):
 y=87-i*16;txt(16,y,name,f='Bold',sz=10.2,cl=accent);p(16,y-4,128,body,9.3,12.3,slate)
image(263,113,141,130,'04_Mecanismo_Interno.png')
txt(263,106,'Vista de mantenimiento con la puerta abierta.',sz=9,cl=slate)
txt(263,85,'Pendientes antes de fabricar',f='Bold',sz=14)
p(263,79,140,'Seleccionar materiales, espesores, motor y sensores; dimensionar las uniones, validar atascos, protección contra pellizcos, fallos de energía y retorno seguro. La boca conserva 95 mm de altura libre y no admite el vaso rígido de prueba de Ø120 × 113 mm.',10.1,13.6,slate)
scale_bar(199,35,10)
end()
C.save()
