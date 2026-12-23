"""Figura de comparación exploratoria de dos preprocesamientos de cámara."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from matplotlib.ticker import PercentFormatter
R=Path(__file__).resolve().parents[1];F=R/'evidence/figures'
f=R/'assets/fonts/IBMPlexSans_400Regular.ttf';fontManager.addfont(str(f));fontManager.addfont(str(f).replace('400Regular','700Bold'))
plt.rcParams.update({'font.family':FontProperties(fname=str(f)).get_name(),'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'pdf.fonttype':42,'svg.fonttype':'path','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
q=[json.loads((R/'evidence'/f).read_text()) for f in ('simulacion_ESP32_CAM_R13.json','simulacion_ESP32_CAM_R13_recorte.json')]
names=['Normal','JPEG intenso','Luz atenuada','Sombra lateral','Movimiento','Sin luz']
fig,axs=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained');x=np.arange(len(names));w=.34
for j,(d,lab,c) in enumerate(zip(q,['Ajuste con bandas','Recorte central'],['#8da7ba','#234a64'])):
 data=list(d['profiles'].values())
 for ci,a in enumerate(axs):
  values=[v['sequence_consensus']['matrix'][ci][ci]/sum(v['sequence_consensus']['matrix'][ci]) for v in data]
  a.bar(x+(j-.5)*w,values,w,label=lab,color=c)
  for n,v in enumerate(values):
   if v:a.text(x[n]+(j-.5)*w,v,f'{v:.0%}',ha='center',va='bottom',fontsize=7)
for a,t,n in zip(axs,['(a) Orgánico','(b) Inorgánico'],[101,256]):
 a.set(title=t,ylabel='Proporción de rutas correctas',xticks=x,xticklabels=names,ylim=(0,1.04));a.tick_params(axis='x',rotation=25);a.yaxis.set_major_formatter(PercentFormatter(1));a.set_axisbelow(True);a.grid(axis='y',color='#dcdcdc',lw=.5);a.text(.01,.98,f'n = {n} escenas por condición',transform=a.transAxes,ha='left',va='top',fontsize=8)
axs[0].legend(frameon=False,fontsize=8,loc='upper right')
for ext in ['png','pdf','svg']:fig.savefig(F/f'08_recorte_camara.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
