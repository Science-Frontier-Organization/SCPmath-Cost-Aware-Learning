"""Only the pre-existing frozen work. Reuse the original selection and analysis entry points."""
from common import require

# New research, historical smoke checks, census simulations and old training never appear here.
PHASES={
 'tune512':('batch','tune'),
 'select_base':('select_causal',),
 'select_effects':('effects_audit','select'),
 'select_marginal':('marginal_audit','select'),
 'audit_tune_base':('causal_audit','tune'),
 'audit_tune_effects':('effects_audit','tune'),
 'audit_tune_marginal':('marginal_audit','tune'),
 'testinit':('causal_train','testinit'),
 'initial_exact':('confirm_all','validate'),
 'confirm512':('batch','confirm'),
 'cal_holdout':('cal_forward','test2'),
 'cal_features':('cal_features','test2'),
 'scatter':('quota_collect','collect'),
 'time64':('engine','time'),
 'time512':('marginal_train','time'),
 'timecal':('cal_time','runs'),
 'catalog_tune':('catalog_execute','tune'),
 'catalog_pairs':('catalog_execute','runs'),
 'prior_tune':('prior_execute','tune'),
 'prior_pairs':('prior_execute','runs'),
 'audit_lm_time':('lm_audit','time'),
 'audit_base_confirm':('causal_audit','confirm'),
 'audit_base_time':('causal_audit','time'),
 'audit_effects_confirm':('effects_audit','confirm'),
 'audit_effects_time':('effects_audit','time'),
 'audit_marginal_confirm':('marginal_audit','confirm'),
 'audit_marginal_time':('marginal_audit','time'),
 'lm_report':('lm_summary',),
 'base_report':('causal_summary',),
 'effects_report':('effects_summary',),
 'marginal_report':('marginal_summary',),
 'lm_net':('net_evidence','lm'),
 'base_net':('net_evidence','causal'),
 'effects_net':('net_evidence','effects'),
 'marginal_net':('net_evidence','marginal'),
 'cal_report':('cal_report','run'),
 'quota_report':('quota_report','fresh'),
 'catalog_report':('catalog_times','report'),
 'prior_report':('prior_times','report'),
 'cal_timing_report':('cal_time','report'),
}
BATCH={'tune512','confirm512'}
TIMED={'time64','time512','timecal','catalog_tune','catalog_pairs','prior_tune','prior_pairs'}
ACCEL=BATCH|{'cal_holdout','scatter'}
SEALED={'testinit','initial_exact','confirm512','cal_holdout','cal_features','scatter',
    'audit_base_confirm','audit_effects_confirm','audit_marginal_confirm','base_report',
    'effects_report','marginal_report','cal_report','quota_report'}
def steps(until):
    names=list(PHASES)
    require(until in names,'unknown stage')
    return names[:names.index(until)+1]
def verify_pipeline():
    from common import PROJECT
    for phase,(name,*args) in PHASES.items():
        if name!='batch':require((PROJECT/'frontier'/(name+'.py')).is_file(),'missing entry point '+name)
    require(steps('testinit')[-2]=='audit_tune_marginal','holdout dependency')
    require(len(PHASES)==len(set(PHASES.values())),'duplicate computation')
    require(sum(c==('marginal_train','time') for c in PHASES.values())==1,'timing interleaving')
    require(all(c not in (('causal_train','time'),('effects_train','time')) for c in PHASES.values()),'duplicate time runs')
    require(steps('marginal_report').index('effects_report')>steps('marginal_report').index('base_report'),'report dependency')
