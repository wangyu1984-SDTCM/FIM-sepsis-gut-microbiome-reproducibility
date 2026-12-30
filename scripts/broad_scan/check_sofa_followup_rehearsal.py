"""Evaluate a supplied SOFA follow-up sheet as a source-unverified rehearsal."""

from pathlib import Path
import argparse
import hashlib
import io
import sys

import numpy as np
import pandas as pd

from scan import A, CORE, ROOT, SEED, Y, GroupKFold, cohort, fit_clinical_baseline, fit_composition_models, read_metadata

sys.path.insert(0, str(ROOT / 'work/public_icu'))
from anaerobe_fungal_baseline import load_local_depth


TIMEPOINTS = (24, 48, 72)
OUT = ROOT / 'outputs/SOFA轨迹预跑_来源待核'
INPUT = Path('private_data/SOFA_trajectory_supplement.csv')


def study_id(series):
    digits = series.astype(str).str.extract(r'^(?:sep[- ]*0*(\d+)|0*(\d+)[- ]*sep)$', flags=2)
    assert digits.notna().any(axis=1).all()
    return 'SEP' + digits.fillna('').sum(axis=1).str.zfill(3)


def bind_source(content, metadata, index):
    source = pd.read_csv(io.BytesIO(content), dtype={'subject_id':str})
    source['_id'] = study_id(source['subject_id'])
    assert source['_id'].is_unique
    keep = metadata.iloc[index].copy()
    keep['_id'] = study_id(keep['subject_id'])
    paired = keep.merge(source.drop(columns=['subject_id']), on='_id', validate='one_to_one',
                        how='left', suffixes=('_original',''))
    convert = lambda text: pd.to_datetime(text, errors='raise', format='mixed')
    assert convert(paired['sampling_datetime']).eq(convert(paired['sampling_datetime_original'])).all()
    assert (paired['group'] == paired['group_original']).all()
    assert paired['group'].eq('Sep').all()
    now = pd.to_numeric(paired['sofa_at_sampling']).to_numpy(dtype=float)
    scores = paired[[f'sofa_{h}h_post_sampling' for h in TIMEPOINTS]].to_numpy(dtype=float)
    offsets = np.column_stack([(convert(paired[f'sofa_{h}h_post_datetime']) -
                                convert(paired['sampling_datetime'])).dt.total_seconds()/3600 for h in TIMEPOINTS])
    assert len(now)==34 and np.isfinite(scores).all() and np.isfinite(offsets).all()
    assert ((0 <= scores) & (scores <= 24) & (scores == np.rint(scores))).all()
    assert (offsets[:,0]>0).all() and (np.diff(offsets,axis=1)>0).all()
    return now, scores, offsets


def benchmark(index, now, outcomes, design):
    group = CORE.GROUPS[index]
    all_predictions = {}
    b = CORE.X['B'][index,CORE.NAMES['B'].index('B:Bifidobacterium')]
    f = CORE.X['F'][index,CORE.NAMES['F'].index('F:Alternaria')]
    fixed = np.sqrt(np.c_[b,f])
    for j, h in enumerate(TIMEPOINTS):
        y = outcomes[:,j] - now
        for repeat in range(3):
            split = GroupKFold(n_splits=4, shuffle=True, random_state=SEED+repeat)
            for train,test in split.split(y,groups=group):
                assert not (set(group[train])&set(group[test]))
                pred = fit_composition_models(index, y, False, design, train, test,'clr',linear=True)
                pred['sampling_SOFA_only'] = fit_clinical_baseline(np.c_[np.ones(len(y)),now],y,train,test)[1]
                pred['no_change'] = np.zeros(len(test))
                center,spread=fixed[train].mean(0),fixed[train].std(0)
                z=(fixed-center)/np.where(spread>1e-12,spread,1.)
                pred['fixed_pair_additive'] = fit_clinical_baseline(np.c_[design,z],y,train,test)[1]
                pred['fixed_pair_with_product'] = fit_clinical_baseline(np.c_[design,z,z.prod(1)],y,train,test)[1]
                for model,value in pred.items():
                    all_predictions.setdefault((h,model),np.full((3,len(y)),np.nan))[repeat,test] = value
    assert all(np.isfinite(v).all() for v in all_predictions.values())
    return b,f,all_predictions


def performance(predictions, change, groups):
    membership=np.unique(groups)[:,None]==groups
    draws=np.random.default_rng(SEED+222).integers(len(membership),size=(6000,len(membership)))
    count=membership.sum(1)[draws].sum(1)
    rows=[]
    for col,h in enumerate(TIMEPOINTS):
        y=change[:,col]
        base=np.abs(predictions[h,'clinical']-y)
        for (time, model), pred in predictions.items():
            if time!=h:
                continue
            abs_error=np.abs(pred-y)
            gain=(base-abs_error).mean(0)
            permutation=(membership@gain)[draws].sum(1)/count
            lo,hi=np.quantile(permutation,[.025,.975])
            gain_vs_no_change=(np.abs(y)-abs_error).mean(0)
            no_change_draws=(membership@gain_vs_no_change)[draws].sum(1)/count
            ncl,nch=np.quantile(no_change_draws,[.025,.975])
            rows.append(dict(hours=h,model=model,n=len(y),mae=abs_error.mean(),
                             rmse=np.sqrt(np.square(pred-y).mean()),gain_mae=gain.mean(),
                             low=lo,high=hi,patients_improved=int((gain>0).sum()),
                             repeats_better=int((base.mean(1)>abs_error.mean(1)).sum()),
                             gain_vs_no_change_mae=gain_vs_no_change.mean(),
                             no_change_low=ncl,no_change_high=nch))
    return pd.DataFrame(rows)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--input',type=Path,default=INPUT)
    args=arg.parse_args()
    cohort.verified_inputs()
    metadata=pd.DataFrame(read_metadata())
    index=np.flatnonzero(Y==1)
    content=args.input.read_bytes()
    now, outcomes, offsets=bind_source(content,metadata,index)
    columns=metadata.iloc[index]
    x=np.c_[np.ones(len(now)),now,columns['age'].astype(float),columns['charlson_index'].astype(float),
             A[index],np.log(load_local_depth(CORE.IDS[index]))]
    b,f,pred=benchmark(index,now,outcomes,x)
    change=outcomes-now[:,None]
    results=performance(pred,change,CORE.GROUPS[index])
    summary=[]
    for j,h in enumerate(TIMEPOINTS):
        y=outcomes[:,j]; d=change[:,j]
        summary.append(dict(hours=h,n=len(y),median_score=np.median(y),median_change=np.median(d),
                            lower=int((d<0).sum()),unchanged=int((d==0).sum()),higher=int((d>0).sum()),
                            time_min=offsets[:,j].min(),time_max=offsets[:,j].max()))
    OUT.mkdir(parents=True,exist_ok=True)
    results.to_csv(OUT/'留出误差_仅预跑.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(OUT/'轨迹描述_仅预跑.csv',index=False,encoding='utf-8-sig')
    trace = dict(path=str(args.input),sha256=hashlib.sha256(content).hexdigest(),
                 n=len(now),median_baseline=float(np.median(now)),co_detected=int(((b>=.0001)&(f>=.0001)).sum()),
                 provenance='source_unverified_rehearsal')
    pd.Series(trace).to_csv(OUT/'输入与配对核查.csv',encoding='utf-8-sig')
    print(trace)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(results.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
