"""Isolated inference-only admission policy; no references/datasets/tuning imports."""
DIRECT=frozenset({'detector','caption_noun','caption_verb','caption_adjective','context_scene_labels','context_actions','context_roles','context_attributes'})
def select_indices(base_words,pool_words,pool_scores,pool_sources,known_cefr,known_frequency,budget,margin):
 """Preserve every frozen base candidate; admit bounded directly evidenced extras.

 C_sem=(cosine+1)/2. Extras must have direct input provenance, be locally
 annotated in both lexical resources, and score >= max base C_sem - margin.
 This is image-conditioned CLIP gating, NOT text-similarity synonym invention.
 No label/ground-truth input is accepted. Alphabetical breaks semantic ties.
 """
 if budget<0 or margin<0:raise ValueError('Invalid admission parameters')
 if not (len(pool_words)==len(pool_scores)==len(pool_sources)) or len(set(pool_words))!=len(pool_words):raise ValueError('Invalid pool')
 index={w:i for i,w in enumerate(pool_words)}
 if len(set(base_words))!=len(base_words) or not set(base_words)<=set(pool_words):raise ValueError('Base not preserved')
 threshold=max((pool_scores[index[w]][1] for w in base_words),default=1.)-margin
 extras=[w for w,s in zip(pool_words,pool_sources) if w not in base_words and DIRECT.intersection(s) and w in known_cefr and w in known_frequency and pool_scores[index[w]][1]>=threshold]
 extras.sort(key=lambda w:(-pool_scores[index[w]][1],w))
 return [index[w] for w in list(base_words)+extras[:budget]]
