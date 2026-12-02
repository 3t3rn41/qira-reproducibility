"""Plot the model-family summaries of the saved conditional reversal curves."""
from itertools import chain

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image

from qira_data import HERE, read, save

MODELS={'qwen8':'Qwen3-VL-8B','phi':'Phi-4-multimodal','gemma4b':'Gemma-3-4B-IT'}
STYLES=(('#0072B2','o','-','#0072B2'),('#5B4C87','s','--','#5B4C87'),
        ('#B04B00','^','-.','#B04B00'))


def run():
    data=read(HERE/'QIRA_MARGIN_ANALYSIS.json')['primary_model_task_cells']
    cells={m:[(k.split('/')[1],x['nonparametric_curves']) for k,x in data.items()
              if k.split('/')[2]==m and k.endswith('/RTN4')] for m in MODELS}
    grids={}
    for model,items in cells.items():
        family=[]
        for rowset in zip(*(curves for _,curves in items)):
            margin=rowset[0]['margin']
            assert all(x['margin']==margin for x in rowset)
            qualified=[(name,row) for (name,_),row in zip(items,rowset)
                       if all(v['probability'] is not None for v in row['energy_cells'])]
            curves=[float(np.mean([row['energy_cells'][i]['probability'] for _,row in qualified]))
                    if len(qualified)>=2 else None for i in range(3)]
            family.append({'margin':margin,'source_count':len(qualified),'sources':[s for s,_ in qualified],
                           'probabilities_low_mid_high':curves})
        grids[model]=family
    save('QIRA_MARGIN_CURVE_DATA.json',{'source': 'QIRA_MARGIN_ANALYSIS.json',
          'estimator':'Same eligible sources across energy tertiles at a margin, source means equally weighted. Two sources minimum.',
          'model_data':grids, 'status':'HISTORICAL_DESCRIPTIVE'})
    ceiling=max(max(x for x in point['probabilities_low_mid_high'] if x is not None)
                for point in chain.from_iterable(grids.values()) if point['source_count']>=2)
    limit=min(1,.1*np.ceil(ceiling*10+.2))
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#242B34','xtick.color':'#242B34','ytick.color':'#242B34',
                         'pdf.fonttype':42}):
        fig,axes=plt.subplots(1,3,figsize=(10.3,3.65),sharey=True)
        fig.subplots_adjust(left=.074,right=.986,top=.755,bottom=.251,wspace=.16)
        fig.text(.016,.964,'Strict rank reversals under RTN-W4',fontsize=17,weight='bold',va='top',color='#17263A')
        fig.text(.016,.879,'Historical four-option panels  |  Local estimates by BF16 margin and within-panel energy tertile',
                 fontsize=9.1,va='top',color='#3E4A57')
        lines=[]
        for ax,(model,series) in zip(axes,grids.items()):
            for i,(color,mark,style,fill) in enumerate(STYLES):
                x=[p['margin'] for p in series]
                y=[p['probabilities_low_mid_high'][i] for p in series]
                line,=ax.plot(x,y,color=color,marker=mark,linestyle=style,markerfacecolor=fill,
                              lw=1.7,ms=4.4,label=('Low','Middle','High')[i])
                if ax is axes[0]:
                    lines.append(line)
            ax.set_title(MODELS[model],loc='left',weight='bold',fontsize=10.1,pad=8)
            ax.set_xscale('log',base=10)
            ax.set_xticks([.1,.25,.5,1,2,5],labels=['0.1','0.25','0.5','1','2','5'])
            ax.set_xlim(.052,8.7)
            ax.set_ylim(0,limit)
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(axis='y',alpha=.25,linewidth=.7)
            ax.set_axisbelow(True)
            ax.set_xlabel('Absolute BF16 gap (logits, log scale)',fontsize=8.3)
        axes[0].set_ylabel('Estimated strict reversal probability',fontsize=8.5)
        fig.legend(handles=lines,title='Energy tertile',ncol=3,loc='lower left',
                   bbox_to_anchor=(.061,.026),frameon=False,fontsize=8.3,title_fontsize=8.3)
        fig.text(.39,.076,'A marker requires at least two sources with support in all three energy groups.',
                 fontsize=7.5,color='#465265',va='center')
        png=HERE/'QIRA_MARGIN_CURVES.png'
        fig.savefig(png,facecolor='white',dpi=220,metadata={'Description':'RTN-W4 strict reversal versus BF16 gap by model and energy tertile.'})
        plt.close(fig)
    with Image.open(png) as im:
        assert im.size==(2266,803) and im.info['dpi'][0]>219
        im.verify()


if __name__=='__main__':
    run()
