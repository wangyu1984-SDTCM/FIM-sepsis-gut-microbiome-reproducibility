"""Review one previously nominated PCT interaction in all and co-detected cases."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

from scan import A, CORE, ROOT, Y, cohort, read_metadata, scaled

sys.path.insert(0, str(ROOT / 'work/public_icu'))
from anaerobe_fungal_baseline import load_local_depth
from scan_fungal_family_pairs import RAW, local_table


OUT = ROOT / 'outputs/PCT固定菌对_共检出复核'
CUTOFF = 1e-4
BACTERIUM = 'Butyrivibrio'
FUNGUS = 'Aspergillus_penicillioides'


def abundance(path, rank, taxon, ids):
    frame = local_table(path, rank, ids)
    column = next(c for c in frame if c.casefold() == taxon.casefold())
    values = frame[column].to_numpy()
    logs = np.log(frame.to_numpy() + 1e-6)
    clr = np.log(values + 1e-6) - logs.mean(axis=1)
    return values, clr


def rank_scaled(values):
    return scaled(rankdata(values, axis=0))


def summarize(y, base, interaction):
    nuisance = np.c_[np.ones(len(y)), base]
    u, sv, _ = np.linalg.svd(nuisance, full_matrices=False)
    q = u[:, sv > sv[0] * 1e-10]
    df = len(y)-q.shape[1]-1
    xr = interaction - q @ (q.T @ interaction)
    yr = y - q @ (q.T @ y)
    xx, yy = xr @ xr, yr @ yr
    if df < 2 or min(xx, yy) < 1e-10:
        return dict(r=np.nan, beta=np.nan, lo=np.nan, hi=np.nan, df=df, leverage=np.nan)
    beta = (xr @ yr)/xx
    r = beta * np.sqrt(xx/yy)
    leverage = np.square(q).sum(1)+xr*xr/xx
    if (leverage >= 1 - 1e-8).any():
        lo, hi = np.nan, np.nan
    else:
        residual = yr-xr*beta
        se = np.linalg.norm(xr*residual/(1-leverage))/xx
        width = t.ppf(.975,df)*se
        lo, hi = beta-width,beta+width
    return dict(r=r, beta=beta, lo=lo, hi=hi, df=df, leverage=leverage.max())


def fit(ix, features, outcome, controls, style):
    terms = rank_scaled(features[ix])
    product = scaled(terms.prod(1))
    y = rank_scaled(outcome[ix]) if style == 'rank_PCT' else scaled(np.log1p(outcome[ix]))
    return summarize(y,np.column_stack([terms,scaled(controls[ix])]),product)


def stability(index, features, outcome, controls, style, original):
    vals = np.array([fit(index[index!=i],features,outcome,controls,style)['r'] for i in index])
    k = np.flatnonzero(np.isfinite(vals))
    dropping = k[np.argsort(-np.abs(vals[k]-original))[:2]]
    retained = index[~np.isin(index,index[dropping])]
    deletion = vals[k]
    return dict(loo_low=deletion.min(),loo_high=deletion.max(),
                loo_same=int((np.sign(deletion)==np.sign(original)).sum()),
                loo_n=len(deletion),minus_two=fit(retained,features,outcome,controls,style)['r'])


def detection_partition(b, f, measurements, pct, controls, label):
    b = rank_scaled(b)
    # F abundance ranks are centered within detected samples, then zero outside that stratum.
    intensity = np.zeros(len(f))
    intensity[f] = rank_scaled(measurements[f])
    z = f.astype(float)
    product_presence, product_intensity = scaled(b*z), scaled(b*intensity)
    common = np.column_stack([b,z,intensity,scaled(controls)])
    y = rank_scaled(pct)
    return [
        dict(term='bacteria_by_fungal_detection', abundance=label,
             **summarize(y,np.c_[common,product_intensity],product_presence)),
        dict(term='bacteria_by_fungal_abundance_among_detected', abundance=label,
             **summarize(y,np.c_[common,product_presence],product_intensity)),
    ]


def main():
    cohort.verified_inputs()
    metadata = pd.DataFrame(read_metadata())
    pct_all = pd.to_numeric(metadata['pct_ng_ml'],errors='coerce').to_numpy()
    ix = np.flatnonzero((Y==1)&np.isfinite(pct_all))
    assert len(ix) == 26 and len(np.unique(CORE.GROUPS[ix])) == 26
    old = metadata.iloc[ix]
    pct = pct_all[ix]
    crp = np.log1p(pd.to_numeric(old['crp_mg_l']).to_numpy())
    creat = np.log(pd.to_numeric(old['creatinine']).to_numpy())
    renal = pd.to_numeric(old['sofa_renal']).to_numpy()
    abx = A[ix].astype(float)
    use = dict(CRP=crp[:,None], CRP_ABX=np.c_[crp,abx],
               CRP_ABX_creatinine=np.c_[crp,abx,creat], CRP_ABX_renal_SOFA=np.c_[crp,abx,renal])
    ids=CORE.IDS[ix]
    depth = np.log(load_local_depth(ids))
    original_controls = np.column_stack([
        crp, abx, depth, pd.to_numeric(old['age']), old['sex'].eq('M'),
        pd.to_numeric(old['charlson_index']),
    ])
    use.update(
        CRP_ABX_creatinine_ITS_depth=np.c_[crp, abx, creat, depth],
        original_screen=original_controls,
        original_screen_creatinine=np.c_[original_controls, creat],
    )
    assert all(np.isfinite(control).all() for control in use.values())
    b,bc = abundance(RAW/'细菌_相对丰度表.xlsx','genus',BACTERIUM,ids)
    f,fc = abundance(RAW/'物种相对丰度表_分层汇总.xlsx','species',FUNGUS,ids)
    b_present,f_present = b>=CUTOFF, f>=CUTOFF
    both = b_present&f_present
    assert both.sum()==13
    subgroups = {'all':np.arange(26), 'both_detected':np.flatnonzero(both)}
    forms = {'relative_rank':np.c_[b,f], 'CLR_rank':np.c_[bc,fc]}

    rows = []
    for scope, index in subgroups.items():
        for form, features in forms.items():
            for adjust, controls in use.items():
                styles=('rank_PCT','log1p_PCT') if adjust=='CRP_ABX_creatinine' else ('rank_PCT',)
                for style in styles:
                    out = fit(index,features,pct,controls,style)
                    sensitivities = {}
                    if adjust in ('CRP_ABX_creatinine','CRP_ABX_renal_SOFA'):
                        sensitivities = stability(index,features,pct,controls,style,out['r'])
                    rows.append(dict(scope=scope,n=len(index), abundance=form, adjustment=adjust,
                                     outcome=style, **out, **sensitivities))
    legacy = [row['r'] for row in rows if row['scope'] == 'all' and row['adjustment'] == 'original_screen']
    np.testing.assert_allclose(legacy, [-0.6303792568, -0.6682188407], atol=1e-8)
    all_f_detected = f_present
    detection = [r for form,v in forms.items() for r in detection_partition(
        v[:,0],all_f_detected,v[:,1],pct,use['CRP_ABX_creatinine'],form)]
    summary = []
    for scope,index in subgroups.items():
        summary.append(dict(scope=scope,n=len(index),b_detected=int(b_present[index].sum()),
                            f_detected=int(f_present[index].sum()),co_detected=int(both[index].sum()),
                            antibiotic_before=int(abx[index].sum()),renal_SOFA_0=int((renal[index]==0).sum()),
                            renal_SOFA_1=int((renal[index]==1).sum()),renal_SOFA_2plus=int((renal[index]>=2).sum()),
                            creatinine_min=float(np.exp(creat[index].min())),
                            creatinine_median=float(np.median(np.exp(creat[index]))),
                            creatinine_max=float(np.exp(creat[index].max()))))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in [('共检出与临床覆盖',summary),('固定交互逐层调整',rows),('检出与丰度拆解',detection)]:
        pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(pd.DataFrame(rows)[['scope','abundance','adjustment','outcome','r','beta','lo','hi','leverage','loo_low','loo_high','minus_two']].round(4).to_string(index=False))
    print(pd.DataFrame(detection).round(4).to_string(index=False))


if __name__=='__main__':
    main()
