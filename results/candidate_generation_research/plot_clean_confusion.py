"""Clean thesis matrix; verified counts, vector pcolormesh, original plots intact."""
from pathlib import Path
import os,csv,hashlib,xml.etree.ElementTree as ET
OUT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(OUT.parents[1]/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 protected=[OUT/'confusion_all.png',OUT/'confusion_all.svg',OUT/'original_v2_confusion_counts.csv'];before={p:sha(p) for p in protected}
 with (OUT/'original_v2_confusion_counts.csv').open() as f:row=next(r for r in csv.DictReader(f) if r['level']=='all')
 values=[[int(row['tp']),int(row['fn'])],[int(row['fp']),int(row['tn_conditional'])]]
 assert values==[[8662,35030],[18002,5634]]
 font=Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf')
 if font.is_file():font_manager.fontManager.addfont(str(font));family=font_manager.FontProperties(fname=str(font)).get_name()
 else:family='DejaVu Serif'
 plt.rcParams.update({'font.family':family,'font.size':11,'axes.labelsize':11,'xtick.labelsize':11,'ytick.labelsize':11,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none'})
 fig,ax=plt.subplots(figsize=(5.9,4.2),layout='constrained')
 # Same verified arrangement and blue colormap as the original plotting code.
 ax.pcolormesh([-.5,.5,1.5],[-.5,.5,1.5],values,cmap='Blues',shading='flat',edgecolors='white',linewidth=1.2,rasterized=False)
 ax.set_xlim(-.5,1.5);ax.set_ylim(1.5,-.5);ax.set_aspect('equal')
 labels=[['TP','FN'],['FP','TN']]
 for i in range(2):
  for j in range(2):
   number=f'{values[i][j]:,}'.replace(',',' ')
   ax.text(j,i,labels[i][j]+'\n'+number,ha='center',va='center',fontsize=15,linespacing=1.4,color='white' if (i,j)==(0,1) else '#111111')
 ax.set_xticks([0,1],['У TOP-5','Поза TOP-5']);ax.set_yticks([0,1],['Позитивне в еталоні','Не позитивне в еталоні'])
 ax.set_xlabel('Результат ранжування',labelpad=7);ax.set_ylabel('Статус за автоматичним еталоном',labelpad=8)
 ax.tick_params(length=0,pad=7)
 for spine in ax.spines.values():spine.set_color('#333333');spine.set_linewidth(.7)
 assert [t.get_text() for t in ax.texts]==['TP\n8 662','FN\n35 030','FP\n18 002','TN\n5 634']
 assert not ax.get_title() and ax.get_legend() is None and not fig.texts
 for ext in ['png','svg']:fig.savefig(OUT/f'confusion_all_clean.{ext}',dpi=300,bbox_inches='tight',pad_inches=.035)
 plt.close(fig)
 svg=(OUT/'confusion_all_clean.svg').read_text();assert '<image' not in svg
 texts=[''.join(node.itertext()) for node in ET.fromstring(svg).iter() if node.tag.endswith('}text')]
 allowed=['У TOP-5','Поза TOP-5','Результат ранжування','Позитивне в еталоні','Не позитивне в еталоні','Статус за автоматичним еталоном','TP','8 662','FN','35 030','FP','18 002','TN','5 634']
 assert sorted(texts)==sorted(allowed),(texts,allowed)
 with Image.open(OUT/'confusion_all_clean.png') as im:assert abs(im.info['dpi'][0]-300)<1;print('PNG',im.size,'DPI',im.info['dpi'])
 for p,h in before.items():assert sha(p)==h
 print('All4 counts/positions,14 permitted text elements,full vector SVG,originals unchanged; font:',family)
if __name__=='__main__':main()
