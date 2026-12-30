"""Discovery scan of available genus profiles and clinical variables."""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
OUT = ROOT / 'outputs/菌群与临床全量探索_20261113'
sys.path.insert(0, str(ROOT / 'work/clinical_return'))
from prepare_table import A, CORE, Y, cohort, read_metadata
from scipy.stats import rankdata, t
from scipy.spatial.distance import cdist, pdist
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold

EXCLUDED = {
    'subject_id': '标识', 'matched_pair_id': '划分单位', 'sampling_datetime': '采样日期，非临床表型',
    'sepsis_onset_datetime': '日期原值，使用已有间隔', 'abx_start_datetime': '日期原值，给药间隔待核',
    'abx_before_sampling': '与采前用药字段重复', 'hours_from_admission': '本队列与发病至采样间隔相同，入院时间未核',
    'hours_abx_to_sampling': '给药间隔与时间戳存在差异', 'abx_cumulative_hours': '给药时长口径待核',
    'abx_names': '联合处方类别过散', 'antifungal_names': '无记录', 'blood_culture_organism': '菌名按同人种级另行核对过，单菌种病例少',
}
SEED = 20261113


def finite_values(rows, name):
    return np.array([row.get(name) if row.get(name) not in (None, '', 'NA') else None for row in rows], object)


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum(1., np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return q


def resid(x, q):
    return x - q @ (q.T @ x)


def scaled(x):
    x = x - x.mean(axis=0)
    return x / np.where(x.std(axis=0)>1e-12, x.std(axis=0), 1.)


def covariates(rows, depth, ix, name):
    variables = {'group':Y, 'abx_used_pre_sampling':A, 'age':np.array([r['age'] for r in rows], float),
                 'sex':np.array([r['sex']=='M' for r in rows], float),
                 'charlson_index':np.array([r['charlson_index'] for r in rows],float), 'ITS_depth':depth}
    columns = [np.ones(len(ix))]
    for key, values in variables.items():
        if key != name and np.ptp(values[ix])>1e-12:
            columns.append(values[ix])
    x = np.column_stack(columns)
    assert np.linalg.matrix_rank(x)==x.shape[1]
    return x


def targets(rows):
    fields, out = [], []
    for name in rows[0]:
        values = finite_values(rows, name)
        ix = np.flatnonzero(values != None)
        counts = Counter(values[ix])
        field = {'field':name, 'n_all':len(ix), 'n_sepsis':int(Y[ix].sum()), 'distinct':len(counts),
                 'screened':[], 'reason':EXCLUDED.get(name,'')}
        fields.append(field)
        if field['reason'] or len(ix)<24 or len(counts)<2:
            field['reason'] = field['reason'] or ('记录不足 24 例' if len(ix)<24 else '无变异')
            continue
        numeric = all(isinstance(x,(int,float)) for x in values[ix])
        if name == 'group':
            variants = [('Sep', (values=='Sep').astype(float), True)]
        elif numeric:
            encoded = np.full(len(Y), np.nan)
            encoded[ix] = values[ix].astype(float)
            variants = [('',encoded,False)]
        else:
            levels = sorted(counts, key=str)
            if len(levels)==2:
                levels = [next((x for x in levels if x in ('yes','positive','M','hospital')), levels[-1])]
            variants = [(str(k),(values==k).astype(float),True) for k in levels]
        for label, y, binary in variants:
            for domain, select in [('ICU',ix),('Sep',ix[Y[ix]==1])]:
                if len(select)<24 or (name=='group' and domain=='Sep') or np.ptp(y[select])<=0:
                    continue
                if binary and min(np.sum(y[select]),len(select)-np.sum(y[select]))<5:
                    continue
                if domain=='ICU' and name!='group':
                    yc, yn = y[select[Y[select]==1]], y[select[Y[select]==0]]
                    if min(len(yc),len(yn))<5:
                        continue
                    if binary and (np.ptp(yc)==0 or np.ptp(yn)==0):
                        continue
                tag = name + ('='+label if label else '') + '@'+domain
                field['screened'].append(tag)
                out.append({'tag':tag,'field':name,'category':label,'ix':select,'y':y[select], 'binary':binary,'domain':domain})
        if not field['screened']:
            field['reason']='结局两侧人数不足、无变异或组间无覆盖'
    return fields, out


def profiles(ix, minimum=5, representation='rank'):
    x = {}
    for view in 'BF':
        raw = CORE.X[view][ix]
        keep = (raw>=.0001).sum(0)>=minimum
        raw = raw[:,keep]
        if representation=='rank':
            p = rankdata(raw,axis=0)
        else:
            p = np.log(raw+1e-6)
            p -= p.mean(1, keepdims=True)
        x[view]=(scaled(p), raw, np.asarray(CORE.NAMES[view])[keep])
    return x


def group_matrix(ix):
    g = CORE.GROUPS[ix]
    return (np.unique(g)[:,None]==g).astype(float)


def coefficients(x, y, groups, nuisance_rank, nuisance_leverage):
    # FWL coefficient and cluster sandwich with finite-sample correction.
    xx = np.einsum('ij,ij->j',x,x)
    yy = np.broadcast_to(y[:,None],x.shape) if y.ndim==1 else y
    beta = np.divide(np.einsum('ij,ij->j',x,yy),xx, out=np.zeros_like(xx),where=xx>1e-9)
    err = yy - x*beta
    count, n = groups.shape
    scale = (count/(count-1))*((n-1)/(n-nuisance_rank-1))
    h = nuisance_leverage + np.divide(x*x,xx,out=np.zeros_like(x),where=xx>1e-9)
    ok = (xx>1e-9)&(np.max(h,axis=0)<.95)
    score = x*err/np.maximum(1-h,.05)
    se = np.divide(np.sqrt(scale*np.square(groups @ score).sum(0)),xx,out=np.zeros_like(xx),where=ok)
    stat = np.divide(beta,se,out=np.zeros_like(beta),where=se>1e-12)
    p = 2*t.sf(abs(stat),count-1)
    return beta, p


def pair_chunks(n_left,n_right,within=False):
    i,j = np.triu_indices(n_left,1) if within else (np.repeat(np.arange(n_left),n_right),np.tile(np.arange(n_right),n_left))
    for start in range(0,len(i),768):
        yield i[start:start+768],j[start:start+768]


def record(family, target, left, right, beta, p, n):
    return {'family':family, 'target':target, 'feature_1':str(left), 'feature_2':str(right),
            'n':int(n), 'effect':float(beta), 'p':float(p)}


def scan_taxa(target, rows, depth, output):
    ix, y, tag = target['ix'], target['y'], target['tag']
    n = len(ix)
    z = covariates(rows,depth,ix,target['field'])
    q, _ = np.linalg.qr(z)
    h = np.square(q).sum(1)[:,None]
    y = resid(scaled(y if target['binary'] else rankdata(y)),q)
    if np.linalg.norm(y)<1e-8:
        return
    gm = group_matrix(ix)
    panel = profiles(ix)
    for v,(transformed,p,names) in panel.items():
        whole = CORE.X[v][ix]
        shannon = -np.sum(whole*np.log(np.where(whole>0,whole,1)),axis=1)
        additional = np.column_stack([shannon,whole.max(1),(whole>=.0001).sum(1)])
        feats = np.column_stack([transformed,scaled(rankdata(additional,axis=0))])
        beta, pvals = coefficients(resid(feats,q),y,gm,z.shape[1],h)
        labels = [*names, *[v+':'+k for k in ('Shannon','Dominance','Richness')]]
        output.extend(record('clinical_taxon' if j<len(names) else 'clinical_diversity',tag,name,'',b,pv,n)
                      for j,(name,b,pv) in enumerate(zip(labels,beta,pvals)))
        # Distance-based effect of the clinical variable on square-root compositions.
        response = resid(np.sqrt(whole),q)
        u = y / np.linalg.norm(y)
        effect = np.square(u @ response).sum() / np.square(response).sum()
        output.append(record('clinical_community',tag,v,'',effect,1.,n))
    if n<28:
        return
    b,braw,bnames = panel['B']
    f,fraw,fnames = panel['F']
    br,fr = resid(b,q),resid(f,q)
    for i,j in pair_chunks(b.shape[1],f.shape[1]):
        valid = ((braw[:,i]>=.0001).sum(0)>=8) & ((fraw[:,j]>=.0001).sum(0)>=8)
        valid &= ((braw[:,i]>=.0001)&(fraw[:,j]>=.0001)).sum(0)>=5
        i,j = i[valid],j[valid]
        x1,x2 = br[:,i],fr[:,j]
        a = np.square(x1).sum(0)
        x2 = x2 - x1*(np.divide((x1*x2).sum(0),a,out=np.zeros_like(a),where=a>1e-9))
        d = np.square(x2).sum(0)
        valid = (a>1e-9)&(d>1e-9)
        i,j,x1,x2,a,d = i[valid],j[valid],x1[:,valid],x2[:,valid],a[valid],d[valid]
        cross = resid(scaled(b[:,i]*f[:,j]),q)
        cross -= x1*((x1*cross).sum(0)/a) + x2*((x2*cross).sum(0)/d)
        yr = y[:,None]-x1*((x1*y[:,None]).sum(0)/a)-x2*((x2*y[:,None]).sum(0)/d)
        keep = np.square(cross).sum(0)>1e-9
        leverage = h + x1[:,keep]**2/a[keep] + x2[:,keep]**2/d[keep]
        beta,p = coefficients(cross[:,keep],yr[:,keep],gm,z.shape[1]+2,leverage)
        output.extend(record('clinical_interaction',tag,bnames[a],fnames[b],c,pv,n) for a,b,c,pv in zip(i[keep],j[keep],beta,p))


def scan_edges(ix, rows, depth, tag, output):
    z = covariates(rows,depth,ix,'')
    q, _ = np.linalg.qr(z)
    h = np.square(q).sum(1)[:,None]
    groups = group_matrix(ix)
    panel = profiles(ix)
    for vl,vr in ('BF','BB','FF'):
        left,_,nl = panel[vl]
        right,_,nr = panel[vr]
        left,right = resid(left,q),resid(right,q)
        for i,j in pair_chunks(len(nl),len(nr),vl==vr):
            b,p = coefficients(left[:,i],right[:,j],groups,z.shape[1],h)
            xnorm = np.linalg.norm(left[:,i],axis=0)
            ynorm = np.linalg.norm(right[:,j],axis=0)
            keep = (xnorm>1e-8)&(ynorm>1e-8)
            r = b[keep]*xnorm[keep]/ynorm[keep]
            output.extend(record('edge_'+vl+vr,tag,nl[a],nr[b],c,pv,len(ix)) for a,b,c,pv in zip(i[keep],j[keep],r,p[keep]))


def save_csv(name, records):
    if not records:
        return
    path = OUT/name
    open_file = gzip.open if name.endswith('.gz') else open
    with open_file(path,'wt',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def kernel(train,test,linear=False):
    center = train.mean(0)
    scale = np.maximum(train.std(0),.10)
    tr,te = (train-center)/scale,(test-center)/scale
    distances = pdist(tr,'sqeuclidean')
    width = np.median(distances[distances>0])
    if linear:
        size = np.mean(np.einsum('ij,ij->i',tr,tr))
        return (tr@tr.T)/size,(te@tr.T)/size
    return np.exp(-cdist(tr,tr,'sqeuclidean')/width),np.exp(-cdist(te,tr,'sqeuclidean')/width)


def fit_predictions(ix, y, binary, rows, depth, name, tr, te, representation, additional=None, linear=False):
    z = covariates(rows,depth,ix,name)
    if additional is not None:
        z = np.column_stack([z,additional[ix]])
    return fit_composition_models(ix, y, binary, z, tr, te, representation, linear)


def fit_clinical_baseline(design, y, tr, te):
    train,test = design[tr].copy(),design[te].copy()
    train[:,1:], test[:,1:] = cohort.scale(train[:,1:],test[:,1:])
    penalty = np.diag([0., *np.ones(train.shape[1]-1)])
    beta = np.linalg.solve(train.T@train+penalty,train.T@y[tr])
    return y[tr] - train @ beta, test @ beta


def composition_inputs(ix, tr, te, view, representation):
    train,test = CORE.X[view][ix[tr]],CORE.X[view][ix[te]]
    keep = (train >= .0001).sum(0) >= max(3, int(np.ceil(len(tr) * .15)))
    train,test = train[:,keep],test[:,keep]
    if representation == 'sqrt':
        train,test = np.sqrt(train),np.sqrt(test)
    else:
        train,test = np.log(train + 1e-6),np.log(test + 1e-6)
        train -= train.mean(1, keepdims=True)
        test -= test.mean(1, keepdims=True)
    return train, test, np.asarray(CORE.NAMES[view])[keep]


def fit_composition_models(ix, y, binary, design, tr, te, representation, linear=False):
    residual, base = fit_clinical_baseline(design, y, tr, te)
    kernels = {view: kernel(*composition_inputs(ix, tr, te, view, representation)[:2], linear)
               for view in 'BF'}
    b,bt=kernels['B']; f,ft=kernels['F']
    values={'clinical':base}
    for label, (k,kt) in {'B':(b,bt),'F':(f,ft),'BF_add':(b+f,bt+ft),
                           'BF_joint':(b+f+b*f,bt+ft+bt*ft)}.items():
        values[label]=base+kt@np.linalg.solve(k+np.eye(len(tr)),residual)
    return {k:np.clip(v,0,1) if binary else v for k,v in values.items()}


def learn_target(target,rows,depth,representation,additional=None,linear=False,include_errors=False):
    ix,y,binary,name = (target[k] for k in ('ix','y','binary','field'))
    groups = CORE.GROUPS[ix]
    errors = {k:[] for k in ('clinical','B','F','BF_add','BF_joint')}
    if include_errors:
        errors['intercept_only'] = []
    for repeat in range(3):
        folds = StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=SEED+repeat).split(y,y,groups) if binary else GroupKFold(n_splits=4,shuffle=True,random_state=SEED+repeat).split(y,groups=groups)
        heldout = {k:np.full(len(ix),np.nan) for k in errors}
        for tr,te in folds:
            assert not set(groups[tr])&set(groups[te])
            if binary and np.ptp(y[tr])==0:
                return None
            p=fit_predictions(ix,y,binary,rows,depth,name,tr,te,representation,additional,linear)
            denom = 1. if binary else y[tr].std()**2
            if denom<=1e-12:
                return None
            if include_errors:
                p['intercept_only'] = y[tr].mean()
            for k,v in p.items():
                heldout[k][te] = (v-y[te])**2/denom
        for k,v in heldout.items():
            assert np.isfinite(v).all()
            errors[k].append(v)
    def diff(a,b):
        return np.mean(np.array(errors[a])-np.array(errors[b]),axis=1)
    result={'target':target['tag'],'representation':representation,'n':len(ix),'metric':'Brier' if binary else 'normalized_MSE'}
    result.update({k:float(np.mean(v)) for k,v in errors.items()})
    for a,b,label in [('B','clinical','B_gain'),('F','clinical','F_gain'),('BF_add','B','F_given_B'),
                      ('BF_add','F','B_given_F'),('BF_joint','BF_add','joint_gain'),('BF_joint','clinical','joint_vs_clinical')]:
        d=diff(a,b)
        result[label]=float(d.mean())
        result[label+'_better_repeats']=int((d<0).sum())
    if include_errors:
        return result, {k:np.asarray(v).mean(0) for k,v in errors.items()}
    return result


def run(archive):
    cohort.verified_inputs()
    reads,source=cohort.read_depth(archive)
    depth=np.log(reads)
    rows=read_metadata()
    field_list, candidates=targets(rows)
    all_rows=[]
    for target in candidates:
        scan_taxa(target,rows,depth,all_rows)
    for label,ix in [('ICU',np.arange(len(Y))),('Sep',np.flatnonzero(Y==1))]:
        scan_edges(ix,rows,depth,label,all_rows)
    families=Counter(r['family'] for r in all_rows)
    for family in families:
        selected=[r for r in all_rows if r['family']==family]
        for r,q in zip(selected,bh([r['p'] for r in selected])):
            r['q_family']=float(q)
    actual=[r for r in all_rows if r['family']!='clinical_community']
    for r,q in zip(actual,bh([r['p'] for r in actual])):
        r['q_scan']=float(q)
    save_csv('全量关联.csv.gz',sorted(actual,key=lambda r:(r['q_scan'],r['p'])))
    save_csv('整体组成效应.csv',[{k:v for k,v in r.items() if k not in ('p','q_family')} for r in all_rows if r['family']=='clinical_community'])
    save_csv('临床字段纳入清单.csv',[{**r,'screened':'; '.join(r['screened'])} for r in field_list])
    print('scan',families,'q_family',Counter(r['family'] for r in actual if r['q_family']<=.05), 'q_global',Counter(r['family'] for r in actual if r['q_scan']<=.05),flush=True)
    ai=[]
    for target in candidates:
        for rep in ('sqrt','clr'):
            result=learn_target(target,rows,depth,rep)
            if result:
                ai.append(result)
    save_csv('AI临床目标扫描.csv',ai)
    summary={'source':source,'clinical_fields_n':len(field_list),'targets_n':len(candidates), 'counts':dict(families),
             'q_family_hits':dict(Counter(r['family'] for r in actual if r['q_family']<=.05)),
             'q_scan_hits':dict(Counter(r['family'] for r in actual if r['q_scan']<=.05)),
             'leaders':{f:sorted((r for r in actual if r['family']==f),key=lambda r:r['p'])[:25] for f in families if f!='clinical_community'},
             'AI':ai}
    (WORK/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print('AI evaluated rows',len(ai),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report_archive',type=Path)
    run(p.parse_args().report_archive)
