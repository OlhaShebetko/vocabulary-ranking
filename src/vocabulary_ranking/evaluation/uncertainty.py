"""Seeded image-cluster uncertainty; descriptive evaluation, never tuning."""
from collections import defaultdict
from itertools import product
import random
from statistics import mean

METRICS=('precision','recall','f1','ndcg','average_precision')


def _quantile(values, q):
    values=sorted(values); position=(len(values)-1)*q
    low=int(position);high=min(low+1,len(values)-1)
    return values[low]+(values[high]-values[low])*(position-low)


def clustered_intervals(rows, *, seed=42, resamples=1000):
    if isinstance(resamples,bool) or not isinstance(resamples,int) or resamples<2:
        raise ValueError('resamples must be an integer >=2')
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:groups[row['ranking_method']][row.get('image_id',row['sample_id'])].append(row)
    intervals={};per_image=[]
    for method,images in sorted(groups.items()):
        keys=sorted(images);rng=random.Random(seed)
        totals=[tuple(sum(r[m] for r in images[k]) for m in METRICS) for k in keys]
        sizes=[len(images[k]) for k in keys]
        for key in keys:
            per_image.append({'image_id':key,'ranking_method':method,'n_levels':len(images[key]),
                              **{m:mean(r[m] for r in images[key]) for m in METRICS}})
        distributions={m:[] for m in METRICS}
        for _ in range(resamples):
            selected=[rng.randrange(len(keys)) for _ in keys]
            denominator=sum(sizes[i] for i in selected)
            for j,m in enumerate(METRICS):distributions[m].append(sum(totals[i][j] for i in selected)/denominator)
        intervals[method]={m:(_quantile(v,.025),_quantile(v,.975)) for m,v in distributions.items()}
    paired=[]
    proposed=groups.get('proposed',{})
    for method,images in sorted(groups.items()):
        if method=='proposed':continue
        if set(images)!=set(proposed):raise ValueError('Paired comparisons require the same physical images')
        keys=sorted(images)
        for metric in METRICS:
            deltas=[]
            for key in keys:
                p={r['sample_id']:r[metric] for r in proposed[key]}
                b={r['sample_id']:r[metric] for r in images[key]}
                if set(p)!=set(b):raise ValueError('Paired comparisons require matching image/level samples')
                deltas.append(mean(p[s]-b[s] for s in sorted(p)))
            observed=mean(deltas) if deltas else None
            low=high=p_value=None
            if deltas:
                rng=random.Random(seed)
                boot=[mean(rng.choice(deltas) for _ in deltas) for _ in range(resamples)]
                low,high=_quantile(boot,.025),_quantile(boot,.975)
                if len(deltas)>=2:
                    if len(deltas)<=10:
                        null=[abs(mean(d*s for d,s in zip(deltas,signs))) for signs in product((-1,1),repeat=len(deltas))]
                        p_value=sum(v>=abs(observed)-1e-12 for v in null)/len(null)
                    else:
                        null=[abs(mean(d*rng.choice((-1,1)) for d in deltas)) for _ in range(resamples)]
                        p_value=(1+sum(v>=abs(observed)-1e-12 for v in null))/(resamples+1)
            paired.append({'baseline':method,'metric':metric,'n_images':len(deltas),'mean_paired_delta':observed,
                           'ci95_low':low,'ci95_high':high,'two_sided_sign_flip_p':p_value})
    family=len(paired)
    for row in paired:
        row['bonferroni_adjusted_p']=min(1,row['two_sided_sign_flip_p']*family) if row['two_sided_sign_flip_p'] is not None else None
    return intervals,per_image,paired
