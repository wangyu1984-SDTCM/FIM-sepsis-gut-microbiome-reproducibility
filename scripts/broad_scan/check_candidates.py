"""Follow up scan-ranked candidates using relevant clinical covariates."""

import argparse
import json
from pathlib import Path

import numpy as np

from scan import CORE, SEED, WORK, Y, cohort, covariates, learn_target, profiles, read_metadata, save_csv, scaled, targets
from scipy.stats import rankdata


def interaction_check(candidate, target, rows, depth):
    ix, y = target['ix'], target['y']
    z = covariates(rows,depth,ix,target['field'])
    group = CORE.GROUPS[ix]
    indices = [CORE.NAMES[v].index(candidate['feature_'+str(j)]) for j,v in enumerate('BF',1)]
    present = [CORE.X[v][ix,i]>=.0001 for v,i in zip('BF',indices)]
    both_present = present[0] & present[1]
    evidence = {}
    for rep in ('rank','clr'):
        panel = profiles(ix,representation=rep)
        b,f = [panel[v][0][:,panel[v][2].tolist().index(candidate['feature_'+str(j)])]
               for j,v in enumerate('BF',1)]
        x = np.column_stack([z,b,f,scaled(b*f)])
        out = scaled(y if target['binary'] else rankdata(y))
        full = np.linalg.lstsq(x,out,rcond=None)[0][-1]
        refits = [np.linalg.lstsq(x[group!=g],out[group!=g],rcond=None)[0][-1] for g in np.unique(group)]
        evidence[rep] = {'effect':float(full),'leave_group_out_range':[float(min(refits)),float(max(refits))]}
        if both_present.sum() >= 24 and np.linalg.matrix_rank(x[both_present]) == x.shape[1]:
            evidence[rep]['effect_both_detected'] = float(np.linalg.lstsq(x[both_present],out[both_present],rcond=None)[0][-1])
    evidence['support'] = [int(g.sum()) for g in (*present,both_present)]
    if target['binary']:
        evidence['joint_support_outcome_positive'] = int((both_present & (y==1)).sum())
    return {**candidate, 'diagnostics':evidence}


def run(archive):
    cohort.verified_inputs()
    reads,_ = cohort.read_depth(archive)
    depth = np.log(reads)
    rows = read_metadata()
    _, definitions = targets(rows)
    by_tag = {r['tag']:r for r in definitions}
    old = json.loads((WORK/'summary.json').read_text(encoding='utf8'))
    q_hits = [r for r in old['leaders']['clinical_interaction'] if r['q_family']<=.05]
    interactions = [interaction_check(r,by_tag[r['target']],rows,depth) for r in q_hits]
    assert all(np.isclose(r['effect'],r['diagnostics']['rank']['effect'],atol=1e-9) for r in interactions)

    case = Y==1
    # Both time and SOFA are case-only. Zeros in other rows are never used for these contrasts.
    hours = np.array([float(r['hours_from_onset']) if yes else 0. for r,yes in zip(rows,case)])
    sofa = np.array([float(r['sofa_at_sampling']) if yes else 0. for r,yes in zip(rows,case)])
    crp = np.log1p([float(r['crp_mg_l']) for r in rows])
    culture_anchor = np.array([r['onset_anchor']=='culture_first' for r in rows],float)
    sources = np.array([r['infection_source'] for r in rows])
    site = np.column_stack([sources==s for s in ('lung','abdomen','urinary')])
    candidates = [
        ('hours_from_onset@Sep','SOFA、起算依据和感染来源',np.column_stack([sofa,culture_anchor,site]),False),
        ('blood_culture_result=positive@Sep','SOFA、CRP、距发病采样时长和感染来源',np.column_stack([sofa,crp,hours,site]),False),
        ('pct_ng_ml@ICU','CRP 与 PCT 对数尺度',crp[:,None],True),
        ('pct_ng_ml@Sep','CRP、SOFA、距发病采样时长与 PCT 对数尺度',np.column_stack([crp,sofa,hours]),True),
        ('icu_los_days@Sep','SOFA 与住院时长对数尺度',sofa[:,None],True),
    ]
    result = []
    for tag, description, adjust, transform in candidates:
        target = dict(by_tag[tag])
        if transform:
            target['y'] = np.log1p(target['y'])
        assert np.isfinite(adjust).all()
        models = []
        for rep in ('sqrt','clr'):
            model, errors = learn_target(target,rows,depth,rep,adjust,include_errors=True)
            _, linear = learn_target(target,rows,depth,rep,adjust,linear=True,include_errors=True)
            groups = CORE.GROUPS[target['ix']]
            model['conditional_diagnostics'] = {}
            for label,d in [('F_given_B',errors['BF_add']-errors['B']),
                            ('F_only_vs_clinical',errors['F']-errors['clinical']),
                            ('BF_add_vs_clinical',errors['BF_add']-errors['clinical']),
                            ('BF_add_vs_intercept_only',errors['BF_add']-errors['intercept_only']),
                            ('nonlinear_BF_vs_linear_BF',errors['BF_add']-linear['BF_add']),
                            ('joint_vs_additive',errors['BF_joint']-errors['BF_add'])]:
                model['conditional_diagnostics'][label] = {'delta':float(d.mean()),
                    'interval':cohort.conditional_interval(d,groups,np.random.default_rng(SEED)),
                    'leave_group_out_range':[float(f([d[groups!=g].mean() for g in np.unique(groups)])) for f in (min,max)]}
            if tag == 'pct_ng_ml@ICU':
                for diagnosis, label in ((0,'control'),(1,'sepsis')):
                    mask = Y[target['ix']] == diagnosis
                    for k in ('clinical','B','F','BF_add'):
                        model[f'{label}_error_{k}'] = float(errors[k][mask].mean())
            models.append(model)
        result.append({'target':tag,'additional':description,'models':models})
    summary = {'interaction':interactions,'targeted_learning':result}
    (WORK/'candidate_checks.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    records = []
    extra_columns = ['control_error_'+k for k in ('clinical','B','F','BF_add')]
    extra_columns += ['sepsis_error_'+k for k in ('clinical','B','F','BF_add')]
    for item in result:
        for model in item['models']:
            basic = {k:v for k,v in model.items() if k != 'conditional_diagnostics'}
            basic.update({k:model.get(k,'') for k in extra_columns})
            for comparison,diagnostic in model['conditional_diagnostics'].items():
                records.append({**basic, 'extra_adjustment':item['additional'], 'comparison':comparison,
                                'difference':diagnostic['delta'], 'conditional_lower':diagnostic['interval'][0],
                                'conditional_upper':diagnostic['interval'][1],
                                'lowest_without_one_group':diagnostic['leave_group_out_range'][0],
                                'highest_without_one_group':diagnostic['leave_group_out_range'][1]})
    save_csv('模型候选复核.csv',records)
    for r in interactions:
        print(r['target'], r['feature_1'], r['feature_2'], r['diagnostics'])
    for c in result:
        print(c['target'],[(r['representation'],*(round(r[k],4) for k in ('clinical','B','F','BF_add','BF_joint','F_given_B','joint_gain')),r['F_given_B_better_repeats']) for r in c['models']])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_archive',type=Path)
    run(parser.parse_args().report_archive)
