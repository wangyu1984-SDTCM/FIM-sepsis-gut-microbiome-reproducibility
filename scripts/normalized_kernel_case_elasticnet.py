"""Normalized combined-kernel sensitivity using the manuscript's case-only PCT folds."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'work/broad_scan'))
import scan
from check_pct_nonlinear_crp import curvature
OUT=ROOT/'outputs/FIM脓毒症肠道微生态论文/reviewer_revision_202612'
ARCHIVE=Path(__file__).resolve().parents[2]

def norm_combo(k,kt):
    s=float(np.mean(np.diag(k))); assert s>0
    return k/s,kt/s,s

def fit_norm(ix,y,design,tr,te,rep,linear=False):
    residual,base=scan.fit_clinical_baseline(design,y,tr,te)
    kernels={}
    for view in 'BF':
        a,b,_=scan.composition_inputs(ix,tr,te,view,rep)
        kernels[view]=scan.kernel(a,b,linear=linear)
    b,bt=kernels['B']; f,ft=kernels['F']
    add,addt,addscale=norm_combo(b+f,bt+ft)
    joint,jointt,jointscale=norm_combo(b+f+b*f,bt+ft+bt*f) if False else (None,None,None)
    values={'clinical':base,'B':base+bt@np.linalg.solve(b+np.eye(len(tr)),residual),
            'F':base+ft@np.linalg.solve(f+np.eye(len(tr)),residual),
            'BF_add':base+addt@np.linalg.solve(add+np.eye(len(tr)),residual)}
    return values, {'add_mean_diag_before':addscale}

def run_target(ix,y,design,crp,rep,label):
    groups=scan.CORE.GROUPS[ix]; errors={m:np.full((3,len(ix)),np.nan) for m in ('clinical','B','BF_add')}; constants=[]
    for repeat in range(3):
        for fold,(tr,te) in enumerate(scan.GroupKFold(n_splits=4,shuffle=True,random_state=scan.SEED+repeat).split(y,groups=groups),1):
            spline=curvature(crp,tr); x=np.column_stack([design,spline])
            p,diag=fit_norm(ix,y,x,tr,te,rep,linear=False)
            var=y[tr].var()
            for m in errors: errors[m][repeat,te]=(p[m]-y[te])**2/var
            constants.append({'baseline':label,'representation':rep,'repeat':repeat+1,'fold':fold,'combined_kernel_mean_diag':diag['add_mean_diag_before']})
    rows=[]
    for m in errors:
        rows.append({'baseline':label,'representation':rep,'model':m,'n':len(ix),'scaled_mse_normalized':float(errors[m].mean())})
    deltas=[]
    for m,ref in [('BF_add','B'),('BF_add','clinical')]:
        d=(errors[m]-errors[ref]).mean(0)
        deltas.append({'baseline':label,'representation':rep,'model':m,'reference':ref,'n':len(ix),
                       'delta_BF_minus_reference_normalized':float(d.mean()),'patients_lower_error':int((d<0).sum())})
    return rows,deltas,constants

def main():
    scan.cohort.verified_inputs(); reads,_=scan.cohort.read_depth(ARCHIVE); rows=scan.read_metadata(); _,defs=scan.targets(rows)
    target=next(t for t in defs if t['tag']=='pct_ng_ml@Sep'); ix,y0=target['ix'],np.log1p(target['y']); y=y0
    crp=np.log1p([float(rows[i]['crp_mg_l']) for i in ix])
    clinical=scan.covariates(rows,np.log(reads),ix,target['field'])
    lean=np.column_stack([np.ones(len(ix)),crp])
    full=np.column_stack([clinical,crp,*[[float(rows[i][name]) for i in ix] for name in ('sofa_at_sampling','hours_from_onset')]])
    all_rows=[]; all_d=[]; all_c=[]
    for label,design in [('crp_only',lean),('clinical_adjusted',full)]:
        for rep in ('sqrt','clr'):
            a,b,c=run_target(ix,y,design,crp,rep,label); all_rows+=a; all_d+=b; all_c+=c
    pd.DataFrame(all_rows).to_csv(OUT/'normalized_kernel_case_elasticnet_errors.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(all_d).to_csv(OUT/'normalized_kernel_case_elasticnet_contrasts.csv',index=False,encoding='utf-8-sig')
    (OUT/'normalized_kernel_case_elasticnet_diagnostics.json').write_text(json.dumps(all_c,ensure_ascii=False,indent=2),encoding='utf8')
    print(pd.DataFrame(all_rows).to_string(index=False)); print(pd.DataFrame(all_d).to_string(index=False))

if __name__=='__main__': main()
