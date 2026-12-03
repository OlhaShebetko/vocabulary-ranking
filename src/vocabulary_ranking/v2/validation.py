"""Grouped development validation and transparent, vectorized ranking search.

This module never loads a neural model. Numeric ranking preserves the existing
weighted ranker's exact ties (Semantic, then alphabetic); pure baselines break
ties alphabetically. AP uses the entire available ranking, not AP@5.
"""
from dataclasses import dataclass
import random
import numpy as np

from ..config import RankingWeights
from ..datasets.schema import require_development, DataLeakageError
from ..evaluation.metrics import _scaled_gain

CRITERIA = ('visual','semantic','cefr','educational','context')
METRICS = ('precision','recall','f1','ndcg','map')


def grouped_folds(partition, n_folds=5, seed=42):
    require_development(partition)
    groups={}
    hashes={}
    for s in partition.samples:
        group=s.group_id
        if not group or not s.image_sha256:raise DataLeakageError('Explicit image group/hash required')
        if s.image_sha256 in hashes and hashes[s.image_sha256]!=group:
            raise DataLeakageError('Physical image hash belongs to different groups')
        hashes[s.image_sha256]=group
        groups.setdefault(group,[]).append(s)
    if isinstance(n_folds,bool) or not isinstance(n_folds,int) or not 2<=n_folds<=len(groups):raise ValueError('Invalid fold count')
    for rows in groups.values():
        if sorted(s.target_level.value for s in rows)!=['A2','B1','B2'] or len({s.image_sha256 for s in rows})!=1 or len({str(s.image) for s in rows})!=1:
            raise DataLeakageError('Image CEFR variants must be complete and identical')
    keys=sorted(groups);random.Random(seed).shuffle(keys)
    folds=[sorted(keys[i::n_folds]) for i in range(n_folds)]
    assert len(set(g for f in folds for g in f))==len(groups)
    return folds


def search_bank(seeds, trials, expert):
    """Per seed: equal/expert/v1/vertices plus bounded seeded simplex draws.

    Half draws use all five criteria; half uniformly select a nonempty support
    mask, then Dirichlet(1) within it. Exact zero weights are valid for every
    criterion symmetrically; Context is neither forced nor penalized.
    """
    if isinstance(trials,bool) or not isinstance(trials,int) or trials<1:raise ValueError('Positive trials required')
    result=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        anchors=[('equal',np.ones(5)/5),('expert',np.array([.25,.25,.2,.15,.15])),('v1',np.array(expert)),
                 *[(f'vertex_{c}',np.eye(5)[i]) for i,c in enumerate(CRITERIA)]]
        for kind,w in anchors:result.append((seed,kind,w))
        for i in range(trials):
            mask=31 if i%2==0 else int(rng.integers(1,32))
            support=np.array([bool(mask&(1<<j)) for j in range(5)])
            w=np.zeros(5);w[support]=rng.dirichlet(np.ones(support.sum()))
            result.append((seed,'dirichlet_full' if mask==31 else 'dirichlet_sparse',w))
    for _,_,w in result:RankingWeights(*w)
    return result


@dataclass
class RankingTable:
    words: list
    scores: np.ndarray
    hits: np.ndarray
    gains: np.ndarray
    idcg: np.ndarray
    reference_sizes: np.ndarray
    counts: np.ndarray

    @classmethod
    def from_records(cls, records, samples, k=5):
        width=max(1,max((len(r['words']) for r in records),default=0));n=len(records)
        scores=np.zeros((n,width,5));hits=np.zeros((n,width));gains=np.zeros((n,width));idcg=np.zeros(n);sizes=np.zeros(n);counts=np.zeros(n,int);words=[]
        for i,(r,s) in enumerate(zip(records,samples)):
            order=sorted(range(len(r['words'])),key=lambda j:r['words'][j])
            w=[r['words'][j] for j in order];words.append(w);counts[i]=len(w)
            if len(set(w))!=len(w):raise ValueError('Duplicate words')
            x=np.asarray(r['scores'],float).reshape((-1,5))[order]
            if not np.isfinite(x).all() or (x<0).any() or (x>1).any():raise ValueError('Invalid criterion scores')
            scores[i,:len(w)]=x
            ref=s.reference_relevance;maximum=max(ref.values(),default=0)
            sizes[i]=sum(g>0 for g in ref.values())
            for j,word in enumerate(w):
                g=ref.get(word,0);hits[i,j]=g>0;gains[i,j]=_scaled_gain(g,maximum) if maximum>0 else 0
            idcg[i]=sum(_scaled_gain(g,maximum)/np.log2(rank+2) for rank,g in enumerate(sorted(ref.values(),reverse=True)[:k])) if maximum>0 else 0
        return cls(words,scores,hits,gains,idcg,sizes,counts)

    def orders(self,weights,indices=None,*,baseline=False):
        RankingWeights(*weights)
        ids=np.arange(len(self.words)) if indices is None else np.asarray(indices,int)
        x=self.scores[ids]
        total=np.zeros(x.shape[:2])
        for j in range(5):total+=x[:,:,j]*weights[j] # same left-to-right sum as weighted_sum
        total=np.clip(total,0,1);total[np.arange(x.shape[1])[None,:]>=self.counts[ids,None]]=-np.inf
        pre=np.broadcast_to(np.arange(x.shape[1]),total.shape)
        if not baseline:pre=np.argsort(-x[:,:,1],axis=1,kind='stable')
        order=np.argsort(-np.take_along_axis(total,pre,axis=1),axis=1,kind='stable')
        return np.take_along_axis(pre,order,axis=1)

    def metrics(self,weights,indices=None,*,baseline=False,k=5):
        ids=np.arange(len(self.words)) if indices is None else np.asarray(indices,int)
        order=self.orders(weights,ids,baseline=baseline)
        hit=np.take_along_axis(self.hits[ids],order,axis=1)
        gain=np.take_along_axis(self.gains[ids],order,axis=1)
        tp=hit[:,:k].sum(1);p=tp/k;r=np.divide(tp,self.reference_sizes[ids],out=np.zeros(len(ids)),where=self.reference_sizes[ids]>0)
        f=np.divide(2*p*r,p+r,out=np.zeros(len(ids)),where=p+r>0)
        dcg=(gain[:,:k]/np.log2(np.arange(min(k,gain.shape[1]))+2)).sum(1)
        ndcg=np.divide(dcg,self.idcg[ids],out=np.zeros(len(ids)),where=self.idcg[ids]>0)
        numerator=((hit.cumsum(1)/(np.arange(hit.shape[1])+1))*hit).sum(1)
        ap=np.divide(numerator,self.reference_sizes[ids],out=np.zeros(len(ids)),where=self.reference_sizes[ids]>0)
        return np.column_stack((p,r,f,np.clip(ndcg,0,1),ap))

    def objectives(self,bank,indices,k=5,batch=16):
        """Mean training NDCG only; never accepts validation objectives."""
        ids=np.asarray(indices,int);x=self.scores[ids];pre=np.argsort(-x[:,:,1],axis=1,kind='stable');results=[]
        valid=np.arange(x.shape[1])[None,:]<self.counts[ids,None]
        discounts=np.log2(np.arange(min(k,x.shape[1]))+2)
        for start in range(0,len(bank),batch):
            w=np.asarray([r[2] for r in bank[start:start+batch]])
            total=np.zeros((len(w),len(ids),x.shape[1]))
            for j in range(5):total+=w[:,j,None,None]*x[None,:,:,j]
            np.clip(total,0,1,out=total);total[:,~valid]=-np.inf
            ordered=np.take_along_axis(total,pre[None,:,:],axis=2)
            rank=np.argsort(-ordered,axis=2,kind='stable')[:,:,:k]
            actual=np.take_along_axis(np.broadcast_to(pre,total.shape),rank,axis=2)
            gains=np.take_along_axis(np.broadcast_to(self.gains[ids],total.shape),actual,axis=2)
            dcg=(gains/discounts).sum(2)
            ndcg=np.divide(dcg,self.idcg[ids][None,:],out=np.zeros_like(dcg),where=self.idcg[ids][None,:]>0)
            results.extend(np.clip(ndcg,0,1).mean(1))
        return np.array(results)


def clustered_bootstrap(per_image,seed=42,resamples=2000,alpha=.05):
    """Percentile CI over physical-image mean metrics, all CEFR levels together.

    For paired comparisons pass image-level differences, never independently
    resample the two methods or the three CEFR rows. Equal three-level groups
    make the image mean and sample macro mean identical.
    """
    a=np.asarray(per_image,float)
    if not len(a) or resamples<2 or not 0<alpha<1:raise ValueError('Invalid bootstrap input')
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(resamples):draws.append(a[rng.integers(0,len(a),len(a))].mean(axis=0))
    return np.quantile(draws,[alpha/2,1-alpha/2],axis=0)


def image_cluster_means(samples,values):
    """Collapse exactly three target rows to each physical-image cluster."""
    a=np.asarray(values,float)
    if len(a)!=len(samples) or not np.isfinite(a).all():raise ValueError('Invalid metric rows')
    groups={}
    for i,s in enumerate(samples):groups.setdefault(s.group_id,[]).append(i)
    keys=sorted(groups)
    for indices in groups.values():
        if sorted(samples[i].target_level.value for i in indices)!=['A2','B1','B2']:raise DataLeakageError('Bootstrap requires complete image variants')
    return keys,np.array([a[groups[g]].mean(axis=0) for g in keys])
