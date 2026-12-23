"""Figura de resultados simulados QVGA/JPEG a partir de registros, no genera métricas."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
from matplotlib.ticker import PercentFormatter
R=Path(__file__).resolve().parents[1]
f=R/'assets/fonts/IBMPlexSans_400Regular.ttf'
fontManager.addfont(str(f));fontManager.addfont(str(f).replace('400Regular','700Bold'))
plt.rcParams.update({'font.family':FontProperties(fname=str(f)).get_name(),'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'pdf.fonttype':42,'svg.fonttype':'path','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
q=json.loads((R/'evidence/simulacion_ESP32_CAM_R13.json').read_text())
names=['Normal','JPEG intenso','Luz atenuada','Sombra lateral','Movimiento','Sin luz']
fig,axs=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained')
x=np.arange(len(names));w=.34
for j,(k,label,color) in enumerate([('frame_metrics','Fotograma individual','#8da7ba'),('sequence_consensus','Consenso de 3','#234a64')]):
 data=list(q['profiles'].values())
 for a,key in zip(axs,['coverage','conditional_error']):
  y=[np.nan if z[k][key] is None else z[k][key] for z in data]
  bars=a.bar(x+(j-.5)*w,y,w,label=label,color=color)
  for n,v in enumerate(y):
   if not np.isnan(v) and v>0:a.text(x[n]+(j-.5)*w,v,v.__format__('.1%'),ha='center',va='bottom',fontsize=7,color='#222222')
for a,title,label in zip(axs,['(a) Cobertura de envío','(b) Envíos erróneos entre envíos'],['Proporción','Proporción']):
 a.set(title=title,ylabel=label,xticks=x,xticklabels=names);a.tick_params(axis='x',rotation=25);a.yaxis.set_major_formatter(PercentFormatter(1));a.set_axisbelow(True);a.grid(axis='y',color='#dcdcdc',lw=.5)
axs[0].set_ylim(0,1);axs[0].legend(loc='upper right',frameon=False,fontsize=8)
top=max(z['frame_metrics']['conditional_error'] or 0 for z in q['profiles'].values());top=max(top,max(z['sequence_consensus']['conditional_error'] or 0 for z in q['profiles'].values()))
axs[1].set_ylim(0,max(.025,top*1.28));axs[1].text(5,axs[1].get_ylim()[1]*.15,'No definido\n(sin envíos)',ha='center',fontsize=8)
for ext in ['png','pdf','svg']:fig.savefig(R/'evidence/figures'/f'07_simulacion_camara.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
