"""Focused detection-threshold sensitivity for the reported SOFA and PCT candidates."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'work/broad_scan'))
import full_pairwise as fp
from scan import cohort
OUT=ROOT/'outputs/FIM脓毒症肠道微生态论文/reviewer_revision_202612'
ARCHIVE=Path(__file__).resolve().parents[2]

def main():
    cohort.verified_inputs()
    depth,_=cohort.read_depth(ARCHIVE)
    rows=fp.read_metadata()
    clinical,_=fp.clinical_features(rows,np.log(depth))
    microbes,_=fp.microbiome_features(True,1e-4,5)
    features=clinical+microbes
    by={f.label:f for f in features}
    nuisance=fp.adjust_values(rows,np.log(depth))
    sofa=np.array([float(r['sofa_at_sampling']) if r['sofa_at_sampling'] not in ('NA','',None) else np.nan for r in rows])
    sofa_ix=np.flatnonzero((fp.Y==1)&np.isfinite(sofa))
    pct=np.array([float(r['pct_ng_ml']) if r['pct_ng_ml'] not in ('NA','',None) else np.nan for r in rows])
    pct_ix=np.flatnonzero((fp.Y==1)&np.isfinite(pct))
    candidates=[
        ('SOFA','B:species:Bacteroides mucinivorans','F:index:ITS_report_Shannon',sofa_ix,sofa,()),
        ('PCT_adjusted_CRP','B:genus:Butyrivibrio','F:species:Aspergillus_penicillioides',pct_ix,pct,(np.log1p(np.array([float(r['crp_mg_l']) for r in rows])),)),
    ]
    out=[]
    for target,left_name,right_name,ix,y,adjustment in candidates:
        left=by[left_name]; right=by[right_name]
        for form in ('rank','CLR_rank'):
            lvals=left.values if form=='rank' or left.alternative is None else left.alternative
            rvals=right.values if form=='rank' or right.alternative is None else right.alternative
            ldet=lvals[ix] if left.kind!='taxon' else left.values[ix]
            rdet=rvals[ix] if right.kind!='taxon' else right.values[ix]
            l_present=left.values[ix]>=1e-4 if left.kind=='taxon' else np.ones(len(ix),bool)
            r_present=right.values[ix]>=1e-4 if right.kind=='taxon' else np.ones(len(ix),bool)
            counts=(int(l_present.sum()),int(r_present.sum()),int((l_present&r_present).sum()))
            for min_taxon in (5,8,10,12):
                for min_co in (5,8,10,12,13):
                    eligible=(counts[0]>=min_taxon and counts[1]>=min_taxon and counts[2]>=min_co)
                    r_all=fp.interaction_effect(lvals,rvals,y,nuisance,ix,adjustment)
                    if eligible and left.kind=='taxon' and right.kind=='taxon':
                        sub=ix[l_present&r_present]
                        r_joint=fp.interaction_effect(lvals,rvals,y,nuisance,sub,adjustment) if len(sub)>=12 else np.nan
                    elif eligible:
                        r_joint=np.nan
                    else:
                        r_joint=np.nan
                    out.append({'target':target,'form':form,'minimum_taxon_detections':min_taxon,
                                'minimum_co_detections':min_co,'detected_left':counts[0],
                                'detected_right':counts[1],'co_detected':counts[2],
                                'eligible_under_rule':eligible,'n_all':len(ix),'partial_r_all':r_all,
                                'partial_r_co_detected':r_joint,'co_detected_n_used':int((l_present&r_present).sum())})
    df=pd.DataFrame(out)
    df.to_csv(OUT/'reported_candidate_detection_threshold_sensitivity.csv',index=False,encoding='utf-8-sig')
    summary=df[df.eligible_under_rule].groupby(['target','form'],as_index=False).agg(
        detected_left=('detected_left','first'),detected_right=('detected_right','first'),co_detected=('co_detected','first'),
        eligible_rules=('eligible_under_rule','sum'),r_all=('partial_r_all','first'),r_co_detected=('partial_r_co_detected','first'))
    summary.to_csv(OUT/'reported_candidate_detection_threshold_summary.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False))

if __name__=='__main__':main()
