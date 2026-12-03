"""Figure 4.5 from immutable full-development trial observations."""
from pathlib import Path
import os,csv,json,hashlib
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
source=ROOT/'results/scientific-coco-v2-development/final_freeze/final_weight_search.csv'
before=hashlib.sha256(source.read_bytes()).hexdigest()
rows=[r for r in csv.DictReader(source.open()) if r['phase']=='final_training_refit']
assert len(rows)==680 and all(r['fold']=='all_development' and int(r['n_training_images'])==4000 for r in rows)
rows.sort(key=lambda r:int(r['trial']))
x=np.array([int(r['trial']) for r in rows]);y=np.array([float(r['training_ndcg']) for r in rows])
assert list(x)==list(range(680)) and np.isfinite(y).all() and ((y>=0)&(y<=1)).all()
selected=[r for r in rows if r['seed']=='45' and r['trial']=='475'];assert len(selected)==1
selected=selected[0];cfg=json.loads((ROOT/'configs/experiment.v2.final.json').read_text())
assert all(float(selected[c])==cfg['weights'][c] for c in cfg['weights'])
assert float(selected['training_ndcg'])==.4243944835700093
best=float(y.max());winners=x[y==best].tolist()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.labelsize':12,'svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white'})
fig,ax=plt.subplots(figsize=(9.2,5.2))
ax.scatter(x,y,s=10,color='#798b9a',alpha=.4,linewidths=0,label='Окремі випробування',rasterized=False)
ax.step(x,np.maximum.accumulate(y),where='post',color='#233f58',linewidth=2,label='Накопичене найкраще значення',zorder=3)
ax.scatter([475],[float(selected['training_ndcg'])],marker='D',s=60,color='#9a4b32',edgecolors='white',linewidths=.8,zorder=5,label='Вибрана конфігурація Proposed v2')
ax.annotate('Proposed v2: випробування 475\nNDCG@5 = 0,424394',(475,best),xytext=(325,best+.038),fontsize=10,arrowprops={'arrowstyle':'-','color':'#9a4b32','lw':.8})
ax.set(title='Динаміка пошуку вагових коефіцієнтів Proposed v2',xlabel='Номер випробування',ylabel='NDCG@5 на всій development-вибірці')
ax.set_xlim(-8,687);ax.set_ylim(max(0,float(y.min())-.015),best+.07)
ax.set_xticks([0,100,200,300,400,500,600,679])
ax.grid(axis='y',color='#d9d9d9',linewidth=.5);ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower left',frameon=False,fontsize=9)
fig.tight_layout()
for ext in ('png','svg'):fig.savefig(OUT/f'figure_4_5_weight_optimization.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
assert hashlib.sha256(source.read_bytes()).hexdigest()==before
meta={'source':str(source.relative_to(ROOT)),'source_sha256':before,'phase':'final_training_refit','fold':'all_development','n_trials':680,'trial_range':[0,679],'seeds':[42,43,44,45,46],'initial_ndcg':float(y[0]),'best_ndcg':best,'global_best_trials_in_this_phase':winners,'selected_seed':45,'selected_trial':475,'selected_weights':cfg['weights'],'score_type':'full-development training objective, not OOF evaluation','neural_inference_calls':0}
(OUT/'figure_4_5_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
(OUT/'figure_4_5_NOTES.md').write_text('''# Рисунок 4.5

Відображено лише 680 записів phase=final_training_refit, fold=all_development: trial 0–679, seed 42–46 (136 записів на seed). Поле training_ndcg — цільова метрика на всіх 4000 development зображеннях / 12000 CEFR-записах. Інші 6800 fold-level записів не використовувалися. Номери trial у CSV глобальні для цієї фази, тому перезапуск нумерації не потрібний.

Початковий trial 0 (equal weights): 0.39104597015323633. Вибраний seed=45, trial=475: 0.4243944835700093; exact weights збігаються з configs/experiment.v2.final.json. Це також глобальний максимум серед саме цих 680 випробувань (не твердження про безперервний глобальний оптимум). Seed вибирали згідно з inner-validation/modal procedure; фінальний рядок не підбирали за blind holdout.

Число 0.4243944835700093 у цьому CSV є full-development training score. Збережене final_development_metrics.csv містить чисельно таке саме OOF NDCG, але це окрема процедура/тип оцінювання; його не слід називати OOF на графіку пошуку. Накопичений максимум не є validation learning curve. Падіння окремих trial scores очікуване для Dirichlet/random simplex search; вони не є погіршенням вже вибраного incumbent.

Науковий висновок: пошук підвищив найкраще знайдене development NDCG@5 від 0.391046 до 0.424394 та досяг плато накопиченого максимуму після trial 475. Це демонструє перебіг скінченного пошуку за незмінної архітектури, а не доводить глобальну оптимальність або узагальнення на тестових даних.

Відтворення: `.venv-v2/bin/python results/section_4_2_4_figures/plot_weight_optimization.py`. Перевірено phase/fold/count/trial uniqueness, finite bounded scores, exact frozen weights та незмінний SHA-256 вихідного CSV. Моделі не запускалися.
''')
print(json.dumps(meta,ensure_ascii=False,indent=2))
