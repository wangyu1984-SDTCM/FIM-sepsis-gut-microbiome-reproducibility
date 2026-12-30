"""Exhaustive, patient-aligned screening of clinical and bacterial/fungal features."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import rankdata

from scan import A, CORE, Y, ROOT, bh, coefficients, cohort, group_matrix, read_metadata, resid, scaled

sys.path.insert(0, str(ROOT / 'work/public_icu'))
from anaerobe_fungal_baseline import load_local_depth, normalize_facultative, predictor
from scan_fungal_family_pairs import RAW, UNKNOWN, local_table
from scan_taxonomic_grid import aggregate, key, lineage_maps
from verify_diversity_followup import indexed_archive


OUT = ROOT / 'outputs/临床_细菌_真菌全量相关'
SCOPES = {'ICU64': np.arange(len(Y)), 'Sepsis34': np.flatnonzero(Y == 1),
          'ICU_control30': np.flatnonzero(Y == 0), 'No_presampling_ABX46': np.flatnonzero(A == 0)}
TAXA_FILES = {'B': '细菌_相对丰度表.xlsx', 'F': '物种相对丰度表_分层汇总.xlsx'}
NATIVE = {'B': ('phylum','genus','species'), 'F': ('phylum','family','genus','species')}
EXCLUDED_FIELDS = {
    'subject_id': '患者标识', 'matched_pair_id': '匹配组标识',
    'sampling_datetime': '日期原值', 'sepsis_onset_datetime': '日期原值', 'abx_start_datetime': '日期原值',
    'hours_from_admission': '现有值与发病至采样相同，入院时点未核',
    'hours_abx_to_sampling': '用药间隔时点待核', 'abx_cumulative_hours': '用药时长口径待核',
    'abx_before_sampling': '与 abx_used_pre_sampling 重复',
}
ADJUST = ('group','age','sex','charlson_index','abx_used_pre_sampling','ITS_depth')
BLOCK_ORDER = {'C': 0, 'B': 1, 'F': 2}
POSTHOC_BALANCE = 'Previously_selected_PCT_balance'
PAIR_DTYPE = [('i','i4'),('j','i4'),('block','U2'),('n','i2'),('groups','i2'),
              ('raw_r','f8'),('partial_r','f8'),('p','f8'),('testable','?')]
MIN_PATIENTS = 12
MIN_BINARY = 4
CHUNK = 2048


@dataclass
class Feature:
    label: str
    block: str
    kind: str
    source: str
    values: np.ndarray
    rank: str = ''
    lineage: str = ''
    alternative: np.ndarray | None = None


def clinical_features(rows, depth):
    result, excluded = [], []
    for field in rows[0]:
        series = pd.Series([r.get(field) for r in rows], dtype=object)
        series = series.replace(['NA', 'N/A', ''], np.nan)
        good = series.notna().to_numpy()
        counts = series.value_counts()
        if field in EXCLUDED_FIELDS or len(counts) < 2:
            excluded.append(dict(field=field, observed=int(good.sum()), reason=EXCLUDED_FIELDS.get(field,'无变异/无记录')))
            continue
        numeric = pd.to_numeric(series, errors='coerce')
        if numeric.notna().sum() == good.sum() and len(counts) > 2:
            result.append(Feature(field, 'C', 'numeric', field, numeric.to_numpy(dtype=float)))
            continue
        levels = sorted(counts.index, key=str)
        if len(levels) == 2:
            levels = [next((item for item in levels if item in ('yes','positive','Sep','M',1)), levels[-1])]
        for level in levels:
            encoded = np.where(good, series.eq(level).to_numpy(dtype=float), np.nan)
            result.append(Feature(f'{field}={level}', 'C', 'binary', field, encoded))
    result.append(Feature('ITS_depth', 'C', 'numeric', 'ITS_depth', depth))
    return result, excluded


def microbiome_features(include_lineage, min_proportion, min_detection):
    features, trace = [], []
    _, report_index = indexed_archive()
    for view, filename in TAXA_FILES.items():
        tables = {r: local_table(RAW / filename, r, CORE.IDS) for r in NATIVE[view]}
        sources = {r:'原表' for r in tables}
        missing = [r for r in ('class_', 'order', 'family') if r not in tables]
        if include_lineage:
            g = tables['genus'].copy()
            g.columns = g.columns.map(key)
            assert g.columns.is_unique
            maps = lineage_maps(view, missing)
            for rank in missing:
                tables[rank] = aggregate(g, maps[rank])
                sources[rank] = '已核定属谱系汇总'
        for rank, frame in tables.items():
            raw = frame.to_numpy(dtype=float)
            assert (raw >= 0).all() and np.isfinite(raw).all()
            z = np.log(raw+1e-6)
            z -= z.mean(axis=1,keepdims=True)
            trace.append(dict(block=view, rank=rank, source=sources[rank], rows=len(frame.columns),
                              median_named_mass=np.median(raw.sum(axis=1)),
                              pass_all=int((detected(raw,min_proportion).sum(axis=0)>=min_detection).sum())))
            for j, name in enumerate(frame.columns):
                actual_name = str(name)
                assert not UNKNOWN.search(actual_name)
                features.append(Feature(f'{view}:{rank}:{actual_name}', view,'taxon',f'{view}:{rank}',
                                        raw[:,j],rank,sources[rank],z[:,j]))
        matrix = tables['genus'].to_numpy(dtype=float)
        covered = matrix.sum(axis=1)
        assert np.all(covered > 0)
        p = matrix / covered[:,None]
        h = -xlogy(p,p).sum(1)
        richness = (matrix >= .0001).sum(axis=1)
        entropy_denominator = np.log(np.maximum((p>0).sum(1), 1))
        roots = np.sqrt(p)
        roots -= roots.mean(axis=0)
        axes = np.linalg.svd(roots,full_matrices=False)[2][:2]
        axes *= np.sign(axes[np.arange(2),np.argmax(np.abs(axes),axis=1)])[:,None]
        index = dict(Shannon=h, Simpson=1-np.square(p).sum(axis=1), Dominance=p.max(axis=1),
                     Richness_at_0p01pct=richness, Named_genus_mass=covered,
                     Pielou=np.divide(h,entropy_denominator,out=np.zeros_like(h),where=entropy_denominator>0),
                     Hellinger_PC1=roots@axes[0], Hellinger_PC2=roots@axes[1])
        genus = tables['genus'].rename(columns=str.casefold)
        if view == 'B':
            strict, facultative, ratio = predictor(normalize_facultative(genus,'local'))
            index.update(Strict_anaerobe7=strict, Facultative2=facultative, Strict_vs_facultative=ratio)
        if view == 'F':
            rep = report_index.loc[CORE.IDS]
            for name in ('Shannon','Simpson','Pielou_e','Observed_species','Chao1',"Good's_coverage"):
                index['ITS_report_'+name] = rep[name].to_numpy(dtype=float)
            pct_contrast = np.log(genus[['fusarium','cladosporium','candida']].to_numpy()+1e-6)
            index[POSTHOC_BALANCE] = pct_contrast[:,:2].mean(axis=1)-pct_contrast[:,2]
        for name, values in index.items():
            kind='posthoc_index' if name == POSTHOC_BALANCE else 'index'
            features.append(Feature(f'{view}:index:{name}',view,kind,f'{view}:index',values))
        print(f'{view} features and abundance loaded', flush=True)
    return features, trace


def detected(values, threshold):
    return values > 0 if threshold == 0 else values >= threshold


def adjust_values(rows, depth):
    return dict(group=Y, age=np.array([r['age'] for r in rows],float),
                sex=np.array([r['sex']=='M' for r in rows],float),
                charlson_index=np.array([r['charlson_index'] for r in rows],float),
                abx_used_pre_sampling=A, ITS_depth=depth)


def project(nuisance, ix, exclude=(), extra=()):
    keys = [key for key in ADJUST if key not in exclude]
    x = np.column_stack([np.ones(len(ix))] + [nuisance[k][ix] for k in keys] + [v[ix] for v in extra])
    u,s,_ = np.linalg.svd(x, full_matrices=False)
    q = u[:, s > s[0]*1e-11]
    return q, (q*q).sum(axis=1)


def encoding_ok(matrix, columns, ix, features, detection, minimum):
    x = matrix[np.ix_(ix,columns)]
    good = np.ptp(x,axis=0)>1e-12
    for kind, thresh in (('taxon',minimum),('binary',MIN_BINARY)):
        selected = np.array([features[j].kind == kind for j in columns])
        if selected.any():
            have = detected(x[:,selected], detection).sum(axis=0) if kind=='taxon' else x[:,selected].sum(axis=0)
            good[selected] &= have >= thresh
            if kind == 'binary':
                good[selected] &= len(ix)-have >= thresh
    return good


def mask_buckets(scope, features, matrix, threshold, min_detection):
    groups = defaultdict(list)
    chosen, exclusion = [], {}
    for j,item in enumerate(features):
        mask = np.isfinite(matrix[scope,j])
        index = scope[mask]
        reason = ''
        v = item.values[index]
        if not len(index):
            reason = '无记录'
        elif np.ptp(v) <= 1e-12:
            reason = '无变异'
        elif item.kind == 'taxon' and detected(v,threshold).sum() < min_detection:
            reason = '超过丰度阈值的人数不足'
        elif item.kind == 'binary' and min(v.sum(),len(v)-v.sum())<MIN_BINARY:
            reason = '分组人数不足'
        elif len(index) < MIN_PATIENTS:
            reason = '记录人数不足'
        if reason:
            exclusion[j] = reason
            continue
        chosen.append(j)
        self_cov = item.source if item.kind in ('binary','numeric') and item.source in ADJUST else ''
        groups[(item.block,mask.tobytes(),self_cov)].append(j)
    return groups, chosen, exclusion


def ranks_for(values):
    return scaled(rankdata(values, axis=0))


def pair_indices(xlen, ylen, self_pair):
    if self_pair:
        return np.triu_indices(xlen,k=1)
    return np.repeat(np.arange(xlen),ylen), np.tile(np.arange(ylen),xlen)


def pair_scan(scope, matrix, features, nuisance, threshold, minimum):
    buckets, chosen, exclusion = mask_buckets(scope,features,matrix,threshold,minimum)
    posthoc = np.array([item.kind == 'posthoc_index' for item in features])
    rows = []
    for (left_key,left),(right_key,right) in combinations_with_replacement(buckets.items(),2):
        i = np.frombuffer(left_key[1],dtype=bool) & np.frombuffer(right_key[1],dtype=bool)
        ix = scope[i]
        if len(ix)<MIN_PATIENTS:
            continue
        ids = np.asarray(left); jds = np.asarray(right)
        ids = ids[encoding_ok(matrix,ids,ix,features,threshold,minimum)]
        jds = jds[encoding_ok(matrix,jds,ix,features,threshold,minimum)]
        if len(ids)*len(jds)==0:
            continue
        x,y = (ranks_for(matrix[np.ix_(ix,column)]) for column in (ids,jds))
        q,h = project(nuisance,ix,(left_key[2],right_key[2]))
        if len(ix)-q.shape[1]-1<4:
            continue
        xr,yr = resid(x,q),resid(y,q)
        base_groups = group_matrix(ix)
        if len(base_groups)<8:
            continue
        block = ''.join(sorted((left_key[0],right_key[0]), key=BLOCK_ORDER.get))
        lp,rp = pair_indices(len(ids),len(jds),left_key==right_key)
        for start in range(0,len(lp),CHUNK):
            l,r = lp[start:start+CHUNK],rp[start:start+CHUNK]
            a,b = xr[:,l],yr[:,r]
            aa,bb = np.square(a).sum(0),np.square(b).sum(0)
            keep = (aa>1e-9)&(bb>1e-9)
            a,b,l,r,aa,bb = a[:,keep],b[:,keep],l[keep],r[keep],aa[keep],bb[keep]
            if not len(l):
                continue
            cor = np.clip((a*b).sum(0)/np.sqrt(aa*bb),-1,1)
            raw = np.clip((x[:,l]*y[:,r]).mean(0),-1,1)
            p1 = coefficients(a,b,base_groups,q.shape[1],h[:,None])[1]
            p2 = coefficients(b,a,base_groups,q.shape[1],h[:,None])[1]
            testable = (np.max(h[:,None]+a*a/aa,axis=0)<.95)&(np.max(h[:,None]+b*b/bb,axis=0)<.95)&(abs(cor)<1-1e-8)
            left_id,right_id = ids[l],jds[r]
            testable &= ~posthoc[left_id] & ~posthoc[right_id]
            p = np.where(testable,np.maximum(p1,p2),1.)
            swapped = BLOCK_ORDER[left_key[0]]>BLOCK_ORDER[right_key[0]]
            out = np.empty(len(l),dtype=PAIR_DTYPE)
            out['i'],out['j'] = (right_id,left_id) if swapped else (left_id,right_id)
            out['block'],out['n'],out['groups'] = block,len(ix),len(base_groups)
            out['raw_r'],out['partial_r'],out['p'],out['testable'] = raw,cor,p,testable
            rows.append(out)
    return np.concatenate(rows) if rows else np.empty(0,dtype=PAIR_DTYPE),chosen,exclusion


def describe_pairs(arr, features):
    data = pd.DataFrame.from_records(arr)
    name=np.array([v.label for v in features])
    kind=np.array([v.kind for v in features])
    source=np.array([v.source for v in features])
    data.insert(0,'left',name[arr['i']])
    data.insert(1,'right',name[arr['j']])
    data['left_kind']=kind[arr['i']]
    data['right_kind']=kind[arr['j']]
    data['same_source']=source[arr['i']]==source[arr['j']]
    data['q_block'] = data.groupby('block',sort=False)['p'].transform(lambda x: bh(x.to_numpy()))
    data['q_scope'] = bh(data.p.to_numpy())
    return data


def interaction_scan(cols, features, matrix, nuisance, min_proportion, minimum, clinical):
    label, target, adjustment = clinical
    ix = np.flatnonzero((Y==1)&np.isfinite(target))
    if len(ix) < MIN_PATIENTS:
        return pd.DataFrame()
    if any(not np.isfinite(v[ix]).all() for v in adjustment):
        raise ValueError(f'Missing prespecified covariate for {label}')
    q,h = project(nuisance,ix,extra=adjustment)
    group = group_matrix(ix)
    y = resid(ranks_for(target[ix]),q)
    selected = []
    for realm in 'BF':
        a = np.asarray([j for j in cols if features[j].block==realm])
        selected.append(a[encoding_ok(matrix,a,ix,features,min_proportion,minimum)])
    output = []
    posthoc = np.array([item.kind == 'posthoc_index' for item in features])
    for form in ('rank','CLR_rank'):
        e = [np.column_stack([(features[j].alternative if form=='CLR_rank' and features[j].alternative is not None
                              else features[j].values)[ix] for j in a]) for a in selected]
        ranks = [ranks_for(v) for v in e]
        residual = [resid(a,q) for a in ranks]
        l,r = pair_indices(len(ranks[0].T),len(ranks[1].T),False)
        rawB,rawF = [matrix[np.ix_(ix,a)] for a in selected]
        for start in range(0,len(l),CHUNK):
            bi,fi = l[start:start+CHUNK],r[start:start+CHUNK]
            b_tax = np.array([features[j].kind=='taxon' for j in selected[0][bi]])
            f_tax = np.array([features[j].kind=='taxon' for j in selected[1][fi]])
            bs,fs = detected(rawB[:,bi],min_proportion),detected(rawF[:,fi],min_proportion)
            support = (bs&fs).sum(axis=0)
            # The table retains descriptive coefficients for all variance-supported pairs.
            reliable = (~b_tax | (bs.sum(axis=0)>=8)) & (~f_tax | (fs.sum(axis=0)>=8))
            reliable &= ~(b_tax & f_tax) | (support>=5)
            reliable &= ~posthoc[selected[0][bi]] & ~posthoc[selected[1][fi]]
            a,b = residual[0][:,bi],residual[1][:,fi]
            aa = np.square(a).sum(0)
            b = b - a*np.divide((a*b).sum(0),aa,out=np.zeros_like(aa),where=aa>1e-9)
            bb = np.square(b).sum(0)
            keep = (aa>1e-9)&(bb>1e-9)
            a,b,aa,bb,bi,fi,support,reliable,b_tax,f_tax = [v[...,keep] for v in
                (a,b,aa,bb,bi,fi,support,reliable,b_tax,f_tax)]
            if not len(bi):
                continue
            w = resid(scaled(ranks[0][:,bi]*ranks[1][:,fi]),q)
            w -= a*((w*a).sum(0)/aa)+b*((w*b).sum(0)/bb)
            yr = y[:,None]-a*((a*y[:,None]).sum(0)/aa)-b*((b*y[:,None]).sum(0)/bb)
            hh = h[:,None]+a*a/aa+b*b/bb
            ww,yy = np.square(w).sum(0),np.square(yr).sum(0)
            testable = reliable & (ww>1e-9)&(yy>1e-9)
            testable &= np.max(hh+np.divide(w*w,ww,out=np.zeros_like(w),where=ww>1e-9),axis=0)<.95
            coef,p = coefficients(w,yr,group,q.shape[1]+2,hh)
            effect = np.divide((w*yr).sum(0),np.sqrt(ww*yy),out=np.zeros_like(ww),where=(ww>1e-9)&(yy>1e-9))
            output.append(pd.DataFrame(dict(target=label, form=form, i=selected[0][bi],j=selected[1][fi],
                    n=len(ix), detected_b=bs.sum(0)[keep], detected_f=fs.sum(0)[keep],
                    taxon_pair=b_tax&f_tax, codetected=np.where(b_tax&f_tax,support,-1),
                    coefficient=coef, partial_r=effect, testable=testable, p=np.where(testable,p,1.))))
    result = pd.concat(output,ignore_index=True)
    result['q_target_form'] = result.groupby('form')['p'].transform(lambda v:bh(v.to_numpy()))
    result.insert(2,'bacteria', [features[j].label for j in result.i])
    result.insert(3,'fungi', [features[j].label for j in result.j])
    return result


def interaction_effect(left, right, target, nuisance, ix, adjustment):
    q,_ = project(nuisance,ix,extra=adjustment)
    main = ranks_for(np.column_stack([left[ix],right[ix]]))
    base = np.c_[q,main]
    basis,s,_ = np.linalg.svd(base,full_matrices=False)
    basis = basis[:,s>s[0]*1e-11]
    values = np.c_[scaled(main.prod(axis=1)),ranks_for(target[ix])]
    x,y = resid(values,basis).T
    denom=np.linalg.norm(x)*np.linalg.norm(y)
    return float((x@y)/denom) if denom>1e-10 else np.nan


def shortlist_review(focused, features, nuisance, endpoints):
    ranked = focused[focused.form.eq('rank') & focused.testable]
    clr = focused[focused.form.eq('CLR_rank') & focused.testable]
    dual = ranked.merge(clr,on=['target','i','j'],suffixes=('_rank','_clr'))
    dual = dual[dual.partial_r_rank*dual.partial_r_clr>0].copy()
    dual['max_raw_p'] = dual[['p_rank','p_clr']].max(axis=1)
    rows=[]
    for label, target, adjustment in endpoints:
        index=np.flatnonzero((Y==1)&np.isfinite(target))
        current=dual[dual.target.eq(label)].nsmallest(12,'max_raw_p')
        for row in current.itertuples():
            pair = [features[row.i],features[row.j]]
            arrays = [[f.alternative if f.alternative is not None and use_clr else f.values for f in pair]
                      for use_clr in (False,True)]
            original=np.array([row.partial_r_rank,row.partial_r_clr])
            verified = [interaction_effect(*data,target,nuisance,index,adjustment) for data in arrays]
            np.testing.assert_allclose(verified, original, atol=1e-9)
            deletion = np.array([[interaction_effect(*data,target,nuisance,index[index!=which],adjustment)
                                  for data in arrays] for which in index])
            impact=np.nanmax(np.abs(deletion-original),axis=1)
            drop=index[np.argsort(-impact)[:2]]
            kept=index[~np.isin(index,drop)]
            without_two=[interaction_effect(*data,target,nuisance,kept,adjustment) for data in arrays]
            rows.append(dict(target=label,bacteria=row.bacteria_rank,fungi=row.fungi_rank,n=len(index),
                             min_detect_B=row.detected_b_rank if pair[0].kind=='taxon' else None,
                             min_detect_F=row.detected_f_rank if pair[1].kind=='taxon' else None,
                             codetected=row.codetected_rank if row.taxon_pair_rank else None,
                             r_rank=original[0],r_clr=original[1],max_raw_p=row.max_raw_p,
                             q_rank=row.q_target_form_rank,q_clr=row.q_target_form_clr,
                             loo_rank_min=np.nanmin(deletion[:,0]),loo_rank_max=np.nanmax(deletion[:,0]),
                             loo_clr_min=np.nanmin(deletion[:,1]),loo_clr_max=np.nanmax(deletion[:,1]),
                             two_most_influential_removed_rank=without_two[0],
                             two_most_influential_removed_clr=without_two[1]))
    return pd.DataFrame(rows)


def load_raw_rank_matrix(scope, matrix, path):
    # Optional descriptives for all variable rows, including ultra-low abundance rows.
    keep = [j for j in range(matrix.shape[1]) if np.isfinite(matrix[scope,j]).sum()>=3
            and np.nanstd(matrix[scope,j])>1e-12]
    values=matrix[np.ix_(scope,keep)]
    masks=defaultdict(list)
    for j,col in enumerate(values.T):
        masks[np.isfinite(col).tobytes()].append(j)
    result = np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(keep),len(keep)))
    for (am,a),(bm,b) in combinations_with_replacement(masks.items(),2):
        m=np.frombuffer(am,dtype=bool)&np.frombuffer(bm,dtype=bool)
        if m.sum()<3:
            result[np.ix_(a,b)]=np.nan
            if am!=bm:
                result[np.ix_(b,a)]=np.nan
            continue
        x,y = [ranks_for(values[np.ix_(m,ks)]).astype('float32') for ks in (a,b)]
        for start in range(0,len(a),256):
            step=slice(start,start+256)
            sub=x[:,step]
            cor=np.clip(sub.T@y/m.sum(),-1,1)
            cor[(sub.std(0)==0)[:,None] | (y.std(0)==0)[None,:]]=np.nan
            result[np.ix_(a[step],b)]=cor
            if am!=bm:
                result[np.ix_(b,a[step])]=cor.T
    result.flush()
    return keep


def run(args):
    cohort.verified_inputs()
    depth=np.log(load_local_depth(CORE.IDS))
    rows=read_metadata()
    clinical,excluded=clinical_features(rows,depth)
    microbes,trace=microbiome_features(not args.native_only,args.min_abundance,args.min_detections)
    features = clinical + microbes
    matrix = np.column_stack([f.values for f in features])
    assert len(set(v.label for v in features))==len(features) and matrix.shape[0]==64
    nuisance=adjust_values(rows,depth)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(trace).to_csv(out/'丰度来源与覆盖.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(excluded).to_csv(out/'临床字段排除.csv',index=False,encoding='utf-8-sig')
    cov_rows, summary, leaders = [],[],[]
    for label in args.scopes:
        ix = SCOPES[label]
        pairs, chosen, exclusion = pair_scan(ix,matrix,features,nuisance,args.min_abundance,args.min_detections)
        df = describe_pairs(pairs,features)
        df.to_csv(out/f'{label}_全量相关.csv.gz',index=False,encoding='utf-8-sig',float_format='%.9g',compression='gzip')
        for block,g in df.groupby('block'):
            summary.append(dict(scope=label,block=block,n_population=len(ix),pairs=len(g),testable=int(g.testable.sum()),
                                q_block_05=int(g.q_block.le(.05).sum()),q_scope_05=int(g.q_scope.le(.05).sum())))
            if block in ('CB','CF','BF','CC'):
                leaders.append(g.sort_values(['q_block','p']).head(75).assign(scope=label))
        for j,f in enumerate(features):
            value=f.values[ix]; finite=np.isfinite(value)
            cov_rows.append(dict(scope=label,id=j,feature=f.label,kind=f.kind,rank=f.rank,source=f.lineage or f.source,
                                 observed=int(finite.sum()), detected_five_rule=(int(detected(value[finite],args.min_abundance).sum()) if f.kind=='taxon' else None),
                                 eligible=(j not in exclusion),reason=exclusion.get(j,'')))
        if label in args.raw_all:
            keep=load_raw_rank_matrix(ix,matrix,out/f'{label}_未筛稀有项原始相关矩阵.npy')
            pd.DataFrame(dict(matrix_index=np.arange(len(keep)), feature_id=keep,
                              name=[features[j].label for j in keep])).to_csv(
                out/f'{label}_未筛稀有项矩阵索引.csv',index=False,encoding='utf-8-sig')
        print(f'{label}: {len(chosen)} eligible features, {len(df)} pairs',flush=True)
        if label == 'Sepsis34':
            outcome_fields = ('pct_ng_ml','crp_mg_l','sofa_at_sampling','sofa_resp','sofa_cardio','sofa_liver',
                              'sofa_renal','sofa_coag','sofa_neuro','apache2','death_28d=yes','death_inhospital=yes',
                              'secondary_infection=yes','blood_culture_result=positive','lactate_mmol_l','icu_los_days')
            clinical_slice = df[df.left.isin(outcome_fields)&df.block.isin(('CB','CF'))]
            clinical_slice.sort_values('p').groupby(['left','block']).head(10).to_csv(
                out/'病例内临床重点关联_按指标前10.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(cov_rows).to_csv(out/'全字段覆盖.csv.gz',index=False,encoding='utf-8-sig',compression='gzip')
    pd.DataFrame(summary).to_csv(out/'配对覆盖汇总.csv',index=False,encoding='utf-8-sig')
    pd.concat(leaders,ignore_index=True).to_csv(out/'相关候选_前75每类.csv',index=False,encoding='utf-8-sig')
    numeric=lambda name: pd.to_numeric(pd.Series([r.get(name) for r in rows]),errors='coerce').to_numpy()
    endpoints = (
            ('PCT_adjusted_CRP',numeric('pct_ng_ml'),(np.log1p(numeric('crp_mg_l')),)),
            ('SOFA',numeric('sofa_at_sampling'),()),
        )
    focused=pd.concat([interaction_scan(range(len(features)),features,matrix,nuisance,
        args.min_abundance,args.min_detections, clinical) for clinical in endpoints],ignore_index=True)
    focused.to_csv(out/'病例内PCT与SOFA_跨界交互.csv.gz',index=False,encoding='utf-8-sig',
                   compression='gzip',float_format='%.9g')
    focus_summary=focused.groupby(['target','form']).agg(
        n_patients=('n','first'),pairs=('p','size'),testable=('testable','sum'),
        q_05=('q_target_form',lambda x:int(x.le(.05).sum()))).reset_index()
    focus_summary.to_csv(out/'病例内交互覆盖汇总.csv',index=False,encoding='utf-8-sig')
    focused.sort_values(['q_target_form','p']).groupby(['target','form']).head(60).to_csv(
        out/'病例内交互候选_前60.csv',index=False,encoding='utf-8-sig')
    shortlist_review(focused,features,nuisance,endpoints).to_csv(
        out/'病例内跨表示候选与删人复核.csv',index=False,encoding='utf-8-sig')
    print('Case-only PCT and SOFA interaction checks finished',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--scopes',nargs='+',choices=SCOPES,default=list(SCOPES))
    p.add_argument('--min-abundance',type=float,default=.0001,help='Abundance proportion. 0.0001 means 0.01%%.')
    p.add_argument('--min-detections',type=int,default=5)
    p.add_argument('--native-only',action='store_true',help='Omit ranks requiring reference-based genus aggregation.')
    p.add_argument('--raw-all',nargs='+',choices=SCOPES,default=[],
                   help='Write the descriptive rank matrix without detectability filtering. Uses several GB.')
    args=p.parse_args()
    if not (0<=args.min_abundance<=1 and args.min_detections>=2):
        p.error('Expected --min-abundance in [0,1] and --min-detections >=2')
    if not set(args.raw_all)<=set(args.scopes):
        p.error('Every --raw-all scope must also appear in --scopes')
    run(args)


if __name__=='__main__':
    main()
