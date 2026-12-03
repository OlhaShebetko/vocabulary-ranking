"""Development-only exact count-scale sensitivity; no detector/caption/CLIP calls."""
from pathlib import Path
import sys,json,csv,statistics,math
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from vocabulary_ranking.v2.development import load_development
from vocabulary_ranking.datasets.tuning import require_development
from vocabulary_ranking.evaluation.checkpoints import file_hash,digest
from vocabulary_ranking.criteria.visual import VisualRelevanceScorer
from vocabulary_ranking.config import VisualRelevanceConfig,VisualRelevanceWeights
from vocabulary_ranking.models import DetectedObject,VocabularyCandidate
from vocabulary_ranking.v2.method import SpacyEnglish
from vocabulary_ranking.evaluation.metrics import precision_at_k,recall_at_k,f1_at_k,ndcg_at_k,average_precision
TAUS=(.1,.2,.5,1.,2.,5.);OUT=Path(__file__).parent

def changed_visual(parts,n,tau,weights):
    if tau<=0 or not math.isfinite(tau):raise ValueError('Invalid tau')
    vals=dict(parts);vals['count']=n/(n+tau) if n else 0.
    return min(1.,max(0.,sum(vals[k]*weights[k] for k in ('confidence','area','count','position'))))

def main():
    if (OUT/'tau_sensitivity.csv').exists():raise FileExistsError('Completed sensitivity is protected')
    cfgpath=ROOT/'configs/experiment.v2.final.json';cfg=json.loads(cfgpath.read_text());before=file_hash(cfgpath)
    assert before=='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041'
    prior=ROOT/'results/scientific-coco-v2-development/tuning';ev=prior.parent/'development_evidence'
    manifest=json.loads((prior/'fold_manifest.json').read_text());binding=json.loads((prior/'score_cache/binding.json').read_text());eb=json.loads((ev/'binding.json').read_text())
    dataset=ROOT/'data/dataset_a.json';split=ROOT/'data/splits/dataset_a_split.json'
    assert file_hash(dataset)==manifest['dataset_sha256'] and file_hash(split)==manifest['original_split_sha256']
    part=load_development(dataset,split);require_development(part);refs={s.sample_id:s.reference_relevance for s in part.samples};groups={s.group_id for s in part.samples}
    assert len(refs)==12000 and len(groups)==4000 and sorted(eb['development_ids'])==sorted(refs)
    normalizer=SpacyEnglish();scorer=VisualRelevanceScorer(VisualRelevanceConfig(**{**cfg['base']['visual'],'weights':VisualRelevanceWeights(**cfg['base']['visual']['weights'])}),normalizer=normalizer)
    weights=cfg['weights'];iw=cfg['base']['visual']['weights'];assert cfg['base']['visual']['count_scale']==2 and cfg['architecture']['normalization_strategy']=='identity'
    raw={};hashes={}
    for p in ev.glob('*.json'):
        if p.name=='binding.json':continue
        d=json.loads(p.read_text());assert d['key']['group'] in groups and d['key']['binding']==digest(eb) and d['payload_hash']==digest(d['payload'])
        g=d['key']['group'];assert g not in raw;raw[g]=d;hashes[str(p)]=file_hash(p)
    assert set(raw)==groups
    values={t:{m:[] for m in ('precision','recall','f1','ndcg','map')} for t in TAUS};seen=set();checks=0
    metrics=(precision_at_k,recall_at_k,f1_at_k,ndcg_at_k)
    records=[]
    for p in sorted((prior/'score_cache').glob('*.json')):
        if p.name=='binding.json':continue
        d=json.loads(p.read_text());unit=d['payload'];g=unit['group_id'];assert g in groups and g not in seen and d['binding']==digest(binding) and d['payload_hash']==digest(unit);seen.add(g);hashes[str(p)]=file_hash(p)
        objects=[DetectedObject(**{**o,'bbox':tuple(o['bbox'])}) for o in raw[g]['payload']['objects']]
        base=unit['variants']['v1_candidates|A2'];pieces={}
        for word,score in zip(base['words'],base['scores']):
            v=scorer.evaluate(VocabularyCandidate(word=word,sources=()),objects)
            assert abs(v.final_score-score[0])<1e-12,(g,word,v.final_score,score[0]);checks+=1
            pieces[word]=({'confidence':v.sub_scores.confidence,'area':v.sub_scores.area,'count':v.sub_scores.count,'position':v.sub_scores.position},v.instance_count)
        for level in ('A2','B1','B2'):
            sid=g+'_'+level;pool=unit['variants']['v1_candidates|'+level];assert sid in refs and pool['words']==base['words'];gold=refs[sid]
            for tau in TAUS:
                totals={}
                for word,s in zip(pool['words'],pool['scores']):
                    assert all(math.isfinite(x) and 0<=x<=1 for x in s)
                    vis=changed_visual(*pieces[word],tau,iw);assert 0<=vis<=1
                    if tau==2:assert abs(vis-s[0])<1e-12
                    totals[word]=sum(x*weights[c] for x,c in zip([vis,*s[1:]],('visual','semantic','cefr','educational','context')))
                semantic=dict(zip(pool['words'],(s[1] for s in pool['scores'])))
                order=sorted(pool['words'],key=lambda w:(-totals[w],-semantic[w],w))
                vals=[f(order,gold,5) for f in metrics]+[average_precision(order,gold)]
                for name,v in zip(values[tau],vals):assert math.isfinite(v) and 0<=v<=1;values[tau][name].append(v)
                records.append(dict(sample_id=sid,group_id=g,target_level=level,tau=tau,**dict(zip(values[tau],vals)),top5=json.dumps(order[:5])))
    assert seen==groups
    result=[dict(tau=t,n_images=4000,n_samples=12000,**{m:statistics.mean(v) for m,v in values[t].items()}) for t in TAUS]
    # Original frozen development vector equals every selected outer-fold vector.
    saved=list(csv.DictReader((prior.parent/'final_freeze/final_development_metrics.csv').open()))
    for r in saved:assert abs(result[4][r['metric']]-float(r['mean']))<1e-12
    assert file_hash(cfgpath)==before
    for p,h in hashes.items():assert file_hash(p)==h
    for filename,rows in [('tau_sensitivity.csv',result),('per_sample.csv',records)]:
        with (OUT/filename).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot(TAUS,[r['ndcg'] for r in result],marker='o');ax.set_xscale('log');ax.set_xticks(TAUS,labels=[str(t) for t in TAUS]);ax.set_xlabel('Count-scale tau');ax.set_ylabel('Development macro NDCG@5');ax.grid(alpha=.3);fig.tight_layout();fig.savefig(OUT/'tau_sensitivity.png',dpi=180);plt.close(fig)
    (OUT/'metadata.json').write_text(json.dumps(dict(config_sha256=before,weights=weights,source_sha256=hashes,visual_baseline_checks=checks,model_inference_calls=0,n_images=4000,n_samples=12000,development_only=True),indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
