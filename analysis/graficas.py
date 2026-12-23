"""Genera figuras y CSV desde los registros R13. No necesita pesos ni fotos."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.font_manager import fontManager, FontProperties

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'evidence'
F=E/'figures'
F.mkdir(exist_ok=True)
q=json.loads((E/'Metricas_R13.json').read_text())
summary=json.loads((E/'Resumen_pruebas.json').read_text())
mix=json.loads((E/'Mezclas_externas.json').read_text())
training=pd.DataFrame(q['training'])
FONT=Path(__file__).resolve().parents[1]/'assets/fonts/IBMPlexSans_400Regular.ttf'
family='DejaVu Sans'
if FONT.exists():
    fontManager.addfont(str(FONT))
    fontManager.addfont(str(FONT).replace('400Regular','700Bold'))
    family=FontProperties(fname=str(FONT)).get_name()
# Training, actual adapted output layers only.
assert list(training.epoch)==[1,2,3,4]
assert (training.unique_inputs==23122).all()
training.to_csv(E/'epocas_R13.csv',index=False)
# Class distribution from recorded inventory by explicit label.
classes={'Orgánico':0,'Inorgánico':0,'Retener':0}
for label,n in q['inventory']['train'].items():
    tag=label.split(' / ',1)[1].lower()
    cl='Orgánico' if tag in {'organic','food organics','vegetation','restos revisados'} else 'Retener' if tag in {'general','bandeja o mezcla revisada'} else 'Inorgánico'
    classes[cl]+=n
assert classes=={'Orgánico':925,'Inorgánico':21400,'Retener':797},classes
parts={'Entrenamiento':q['counts']['train'],'Validación':q['counts']['val'],'Calibración':q['counts']['cal'],'Prueba':q['counts']['test']}
pd.DataFrame(list(classes.items()),columns=['clase','imagenes']).to_csv(E/'clases_entrenamiento_R13.csv',index=False)
pd.DataFrame(list(parts.items()),columns=['particion','imagenes']).to_csv(E/'particiones_R13.csv',index=False)
# Re-aggregate disjoint groups for both revisions; cross-check against summary.
order=['normal','atenuada','sin_luz_visible']; nombres=['Luz normal','Luz atenuada','Sin luz visible']
rows=[]; matrix_rows=[]
for key in order:
    for ver,groups in q['comparison'][key].items():
        g=[x for k,x in groups.items() if k not in {'Alpha restos','Alpha plátano'}]
        agg={k:sum(x[k] for x in g) for k in ('n','correct','errors','held','forced_correct')}
        agg['matrix']=np.sum([x['matrix'] for x in g],axis=0).tolist()
        assert agg['n']==2101
        m=np.array(agg['matrix'])
        assert m.sum()==2101 and (m.sum(axis=1)==[222,1684,195]).all()
        assert agg['correct']+agg['errors']+agg['held']==2101
        assert m[0,0]+m[1,1]==agg['correct'] and m[:,:2].sum()==agg['correct']+agg['errors'] and m[:,2].sum()==agg['held']
        if ver=='R13':assert agg==summary[key]
        rows.append({'luz':key,'version':ver,**{k:v for k,v in agg.items() if k!='matrix'},
                     'cobertura':(agg['correct']+agg['errors'])/2101,
                     'riesgo_ruta':agg['errors']/(agg['correct']+agg['errors']) if agg['correct']+agg['errors'] else None})
        for i in range(3):
            for j in range(3):
                matrix_rows.append({'luz':key,'version':ver,'real':['organico','inorganico','retener'][i],'decision':['organico','inorganico','retener'][j],'n':int(m[i,j]),'porcentaje_fila':m[i,j]/m[i].sum()})
pd.DataFrame(rows).to_csv(E/'evaluacion_comparativa.csv',index=False)
pd.DataFrame(matrix_rows).to_csv(E/'matrices_confusion.csv',index=False)
# Single font family and publication-style design.
import os
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
NAVY='#234a66'; RED='#a23e43'; GREY='#aeb8be'; INK='#202020'; WHITE='#ffffff'; LIGHT='#dce5eb'
plt.rcParams.update({'font.family':family,'figure.facecolor':WHITE,'axes.facecolor':WHITE,
'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
'font.size':9,'axes.titlesize':9,'axes.titleweight':'regular','axes.labelsize':9,'axes.linewidth':.65,
'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.65,'ytick.major.width':.65,
'xtick.major.size':3,'ytick.major.size':3,'legend.fontsize':8,'savefig.facecolor':WHITE,'svg.fonttype':'path','pdf.fonttype':42})
D=pd.DataFrame(rows)
def panel(ax,letter,title):
    ax.set_title(f'({letter})  {title}',loc='left',pad=8)
def save(f,name):
    for ext in ['png','svg','pdf']:
        f.savefig(F/(name+'.'+ext),dpi=300 if ext=='png' else None,bbox_inches='tight',pad_inches=.12)
    plt.close(f)
def pct(ax,which='y'):
    getattr(ax,which+'axis').set_major_formatter(PercentFormatter(1,decimals=0))
def legend(ax,**kw):
    ax.legend(frameon=False,**kw)
# 1 Training
f,axs=plt.subplots(1,2,figsize=(7.2,2.65),layout='constrained')
for ax,col,lab,ylim,ticks,fmt in [(axs[0],'loss','Pérdida de entrenamiento',(0.55,.635),[.56,.58,.6,.62],'.3f'),
                                  (axs[1],'macro_val','Macro-F1 de validación',(.625,.69),[.63,.65,.67,.69],'.2%')]:
    panel(ax,'a' if col=='loss' else 'b',lab)
    ax.plot(training.epoch,training[col],marker='o',color=NAVY,ms=4,lw=1.3)
    ax.set(xticks=training.epoch,xlabel='Época',ylim=ylim,yticks=ticks,xlim=(.65,4.35))
    for e,v in zip(training.epoch,training[col]):
        ax.annotate(format(v,fmt),(e,v),textcoords='offset points',xytext=(0,7),ha='center',fontsize=8)
    if col=='macro_val':pct(ax)
save(f,'01_entrenamiento')
# 2 Dataset composition and partitions
def cat(tag):
    return 'Orgánico' if tag.lower() in {'organic','food organics','vegetation','restos revisados','cáscara exploratoria'} else 'Retener' if tag.lower() in {'general','bandeja o mezcla revisada'} else 'Inorgánico'
inv=[]
for p,d in q['inventory'].items():
    for t,n in d.items():
        source,tag=t.split(' / ',1)
        inv.append((p,source,tag,cat(tag),n))
inv=pd.DataFrame(inv,columns=['particion','fuente','etiqueta_original','clase','imagenes'])
inv.to_csv(E/'inventario_etiquetas.csv',index=False)
for key,count in q['counts'].items(): assert inv.loc[inv.particion==key,'imagenes'].sum()==count
cl_order=['Orgánico','Inorgánico','Retener']; colors=[NAVY,'#93a9b7',GREY]; src=inv[inv.particion=='train'].pivot_table(index='fuente',columns='clase',values='imagenes',aggfunc='sum',fill_value=0).reindex(columns=cl_order)
src=src.loc[src.sum(axis=1).sort_values(ascending=True).index]
f,axs=plt.subplots(1,2,figsize=(7.8,3.7),gridspec_kw={'width_ratios':[1.3,1]},layout='constrained')
a=axs[0];panel(a,'a','Fuentes de entrenamiento')
short={'Garbage Dataset PSU expansión':'PSU (expansión)','Garbage Dataset PSU':'PSU','Garbage Dataset GD':'GD'}
left=np.zeros(len(src))
for c,col in zip(cl_order,colors):
    a.barh([short.get(v,v) for v in src.index],src[c],left=left,height=.65,color=col,label=c)
    left+=src[c].to_numpy()
for i,n in enumerate(left):a.text(n+75,i,f'{int(n):,}',va='center',fontsize=8)
a.set(xlabel='Imágenes',xlim=(0,left.max()*1.2));legend(a,loc='lower right',fontsize=7)
a=axs[1];panel(a,'b','Composición por partición')
part_order=['train','val','cal','test']; p=inv.pivot_table(index='particion',columns='clase',values='imagenes',aggfunc='sum',fill_value=0).reindex(index=part_order,columns=cl_order)
left=np.zeros(len(p)); frac=p.div(p.sum(axis=1),axis=0)
for c,col in zip(cl_order,colors):
    a.barh([f'{n}  ({int(t):,})' for n,t in zip(['Entr.','Valid.','Calib.','Prueba'],p.sum(axis=1))],frac[c],left=left,height=.58,color=col)
    for i,v in enumerate(frac[c]):
        if v>.12:a.text(left[i]+v/2,i,f'{v:.1%}',ha='center',va='center',color=WHITE if c=='Orgánico' else INK,fontsize=7.3)
        elif v>0:a.annotate(f'{v:.1%}',(left[i]+v/2,i),xytext=(4 if c=='Orgánico' else 0,-20),textcoords='offset points',ha='center',fontsize=7.1,color=INK)
    left+=frac[c].to_numpy()
a.invert_yaxis();a.set(xlim=(0,1.02),xlabel='Porcentaje de la partición'); pct(a,'x');a.set_xticks([0,.25,.5,.75,1])

save(f,'02_datos')
# 3 matrices
f,axes=plt.subplots(1,3,figsize=(8.3,3.2),layout='constrained')
labels=['Orgánico','Inorgánico','Retener']; cm=LinearSegmentedColormap.from_list('scale',[WHITE,LIGHT,NAVY])
for ix,(ax,key,title) in enumerate(zip(axes,order,nombres)):
    m=np.array(summary[key]['matrix']); pr=m/m.sum(axis=1,keepdims=True)
    panel(ax,'abc'[ix],title);im=ax.imshow(pr,vmin=0,vmax=1,cmap=cm)
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f'{m[i,j]:,}\n{pr[i,j]:.1%}',ha='center',va='center',fontsize=8,color=WHITE if pr[i,j]>.65 else INK)
    ax.set_xticks(range(3),labels,rotation=40,ha='right')
    ax.set_yticks(range(3),labels if ix==0 else ['', '', ''])
    ax.set_xlabel('Decisión');ax.tick_params(length=0)
axes[0].set_ylabel('Clase real');cb=f.colorbar(im,ax=axes,shrink=.70,location='right',pad=.04);cb.set_label('Proporción por clase real');pct(cb.ax)
save(f,'03_confusion')
# 4 Classwise decisions, separated correctness from abstention. Real Retener means expected abstention;
# for org/inorg show intended send, wrong destination, abstention.
records=[]
for key in order:
    for ver in ['R12','R13']:
        mm=pd.DataFrame(matrix_rows);mm=mm[(mm.luz==key)&(mm.version==ver)]
        for c in ['organico','inorganico','retener']:
            rr=mm[mm.real==c].set_index('decision').n
            total=rr.sum()
            correct=int(rr[c]); wrong=int(rr[['organico','inorganico']].sum()-(correct if c!='retener' else 0)); held=int(rr['retener'])
            records.append(dict(luz=key,version=ver,clase=c,total=total,correcto=correct,envio_erroneo=wrong,retencion=held))
C=pd.DataFrame(records);C.to_csv(E/'decisiones_por_clase.csv',index=False)
f,axes=plt.subplots(1,3,figsize=(8.6,3.45),layout='constrained')
for i,(ax,c,title) in enumerate(zip(axes,['organico','inorganico','retener'],labels)):
    panel(ax,'abc'[i],title)
    tab=C[(C.clase==c)&(C.version=='R13')].set_index('luz').loc[order]
    x=np.arange(3)
    vals=[tab.correcto/tab.total,tab.envio_erroneo/tab.total] if c=='retener' else [tab.correcto/tab.total,tab.envio_erroneo/tab.total,tab.retencion/tab.total]
    cols=[GREY,RED] if c=='retener' else [NAVY,RED,GREY]
    bottom=np.zeros(3)
    for values,color in zip(vals,cols):
        ax.bar(x,values,bottom=bottom,color=color,width=.55)
        for j,v in enumerate(values):
            if v>=.07:ax.text(j,bottom[j]+v/2,f'{v:.1%}',ha='center',va='center',fontsize=7.3,color=WHITE if color in [NAVY,RED] else INK)
        bottom+=values.to_numpy()
    ax.set(xticks=x,xticklabels=['Normal','Atenuada','Sin luz'],ylim=(0,1.02),yticks=np.linspace(0,1,5))
    ax.tick_params(axis='x',labelrotation=20);pct(ax);ax.text(.5,-.21,f'n = {tab.total.iloc[0]:,} por condición',transform=ax.transAxes,ha='center',fontsize=8)
axes[0].set_ylabel('Proporción de la clase real')
f.legend(handles=[Patch(facecolor=NAVY,label='Envío correcto'),Patch(facecolor=RED,label='Envío erróneo'),Patch(facecolor=GREY,label='Retención (correcta para Retener)')],loc='outside lower center',ncol=3,frameon=False)
save(f,'04_decisiones_clase')
# 5 coverage and conditional error comparison + disjoint groups.
f,axs=plt.subplots(1,2,figsize=(7.4,3.4),layout='constrained')
for i,(metric,title) in enumerate([('cobertura','Cobertura de envío'),('riesgo_ruta','Error entre envíos')]):
    ax=axs[i];panel(ax,'ab'[i],title)
    for v,style,color in [('R12','--','#737b80'),('R13','-',NAVY if i==0 else RED)]:
        tab=D[D.version==v].set_index('luz').loc[order]
        yy=tab[metric].astype(float);xx=np.arange(3)
        ax.plot(xx,yy,style,color=color,marker='o',ms=4,lw=1.3,label=v)
        for x,y in zip(xx,yy):
            if pd.notna(y) and not (y==0 and v=='R12'):ax.annotate(f'{y:.1%}',(x,y),xytext=(0,8 if v=='R13' else -13),textcoords='offset points',ha='center',fontsize=8,color=color)
    ax.set(xticks=np.arange(3),xticklabels=['Normal','Atenuada','Sin luz'],xlim=(-.3,2.3),ylim=(0,.8 if i==0 else .15))
    if i==1:ax.text(2,.02,'Sin envíos\n(no definido)',ha='center',fontsize=8)
    pct(ax);ax.set_yticks(np.arange(0,.81,.2) if i==0 else np.arange(0,.151,.03));legend(ax,loc='upper right')
save(f,'05_cobertura_comparativa')
# 6 calibration thresholds and special subsets.
cal=[]
for condition,records in q['calibration'].items():
    for cl,r in zip(['Orgánico','Inorgánico'],records):
        cal.append({'condicion':condition,'clase':cl,**r})
cal=pd.DataFrame(cal);cal.to_csv(E/'calibracion.csv',index=False)
f,axs=plt.subplots(1,2,figsize=(7.8,3.7),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
a=axs[0];panel(a,'a','Umbrales y precisión en calibración')
y=np.arange(4)
for i,r in cal.iterrows():
    a.hlines(i,r.threshold,r.precision,color=GREY,lw=1.5)
    a.plot(r.threshold,i,'|',ms=10,mew=1.4,color=INK)
    a.plot(r.precision,i,'o',ms=4,color=NAVY)
    a.text(r.precision+.006,i,f'{r.precision:.1%}',va='center',fontsize=8)
a.set_yticks(y,[f'{r.clase} · {"normal" if r.condicion=="normal" else "degradada"}\n{r.predicciones} pred. / {r.fotos_unicas} fotos' for _,r in cal.iterrows()]);a.invert_yaxis()
a.set(xlim=(.72,1.035),xlabel='Umbral / precisión',xticks=[.75,.80,.85,.9,.95,1]);pct(a,'x')
a.legend(handles=[Line2D([0],[0],color=INK,marker='|',linestyle='None',label='Umbral'),Line2D([0],[0],color=NAVY,marker='o',linestyle='None',label='Precisión')],loc='lower left',bbox_to_anchor=(0,-.30),ncol=2,frameon=False)
a=axs[1];panel(a,'b','Casos críticos con luz normal')
tests=[('Cáscaras de plátano\n(correctos)',13,[q['comparison']['normal'][v]['Alpha plátano']['correct'] for v in ['R12','R13']]),
       ('Mezclas externas\n(erróneos)',9,[sum(mix['results'][v]['normal'][k] for k in ('bad_organic','bad_inorganic')) for v in ['R12','R13']])]
for i,(name,n,vals) in enumerate(tests):
    for j,(v,val) in enumerate(zip(['R12','R13'],vals)):
        yy=i+(j-.5)*.29;a.barh(yy,val/n,height=.22,color=GREY if j==0 else NAVY if i==0 else RED)
        a.text(val/n+.02,yy,f'{val}/{n}',va='center',fontsize=8)
a.set_yticks([0,1],[v[0] for v in tests]);a.invert_yaxis();a.set(xlim=(0,.55),xlabel='Proporción de la muestra',xticks=[0,.1,.2,.3,.4,.5]);pct(a,'x')
a.legend(handles=[Patch(facecolor=GREY,label='R12'),Patch(facecolor=NAVY,label='R13 correcto'),Patch(facecolor=RED,label='R13 erróneo')],loc='lower left',bbox_to_anchor=(0,-.30),ncol=2,frameon=False)
save(f,'06_calibracion_casos')
print(f'OK: 6 figuras, familia {family}; comprobaciones de datos superadas.')
