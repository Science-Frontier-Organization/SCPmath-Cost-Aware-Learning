"""Inventory every original Python entry point and its prospective execution path. AST only."""
from pathlib import Path
import ast,sys,collections,csv,io,json,re,argparse
from common import BASE,PROJECT,read,require,atomic,digest
from pipeline import PHASES
GROUPS={
 'CUDA_TRAIN':('causal_train effects_train marginal_train confirm_all','Original sampling/bills/optimizer. Only tensor update and score are dispatched to CUDA.'),
 'CUDA_FORWARD':('cal_forward','Frozen forward on GPU, argmax, bins and loss head on CPU.'),
 'CUDA_GRAD':('causal_grad quota_collect catalog_replicate','GPU forward/autograd for fresh scatter, CPU float64 norms and cross-products. Old checkpoints never retrained.'),
 'CPU_TIME':('engine cal_time catalog_execute prior_execute','Formal CPU-only timing. Isolate runs and preserve randomized order.'),
 'CPU_POLICY':('cal_plan causal_policy effects_policy marginal_policy policy online token_calibration balance_flow balance_opt token_bounds chain quotas hard_catalog allocation catalog_eval catalog_inverse quota_model','Draws, stopping and finite allocation. Keep exact order, small solves and float64 on CPU.'),
 'CPU_REPORT':('cal_audit cal_common cal_features cal_report cal_trial causal_audit causal_summary effects_audit effects_summary lm_audit lm_summary marginal_audit marginal_summary net_evidence stats_pair catalog_times prior_times quota_report replication_report select_lm select_causal stage_tables','Existing integrity, data or paired statistical logic. No new trial generation.'),
 'CPU_EXACT':('certificate_check certificate_plan count_extended count_hard count_real countlaw decision_check decision_exact finite free_limit guard_exact joint_search limit_check mesh_check mesh_plan positive_check positive_plan positive_repair switch_check switch_plan task_tree tighten verify_cert_replay tree rare renewal robust competitive competition_control cross_allocate pilot_reuse pilots pilot_replay','Integer/rational/recurrence, small convex programs or bounded enumeration. Preserve precision.'),
 'FROZEN_ARRAY':('adam_batch adam_complete adam_complete_v1 adam_envelope adam_exact adam_full adam_joint adam_marginal adam_rare adam_summary bias binary_correct binary_debug binary_guard binary_guard_analysis binary_guard_report binary_integrate binary_lab binary_moments binary_net binary_parts binary_parts_v1 binary_read binary_tails causal_front causal_pilot catalog_extract conditional conditional_audit conditional_real cycle_replay effects_measure hidden hold512 hold64 holdouts_entry holdouts_extract marginal_gram marginal_integral net_check pair_balance pair_front pair_real probe quadratic real_envelope real_gradient score_tiles shadow shadow_report storygram synth_summary synthetic','Array or batched matrix work is a possible CUDA target. Original computations finished or diagnostic. No scheduling.'),
 'CPU_INPUT':('corpus causal_data score_exact utils','Existing splits, masks, I/O, CPU first-maximum equivalence.'),
 'WINDOWS_ARCHIVE':('resources preserve papers','Historical host helpers excluded from portable runtime.'),
}
def imports(tree):
    r=set()
    for n in ast.walk(tree):
        if isinstance(n,ast.ImportFrom):r.add((n.module or '').split('.')[0])
        if isinstance(n,ast.Import):r.update(a.name.split('.')[0] for a in n.names)
    return r
def scan(root):
    prior=read(root/'frontier/audit/prior_sha256.json')
    files={p.relative_to(root).as_posix():p for p in (root/'frontier').glob('*.py')}
    files.update({k:root/k for k in prior if k.endswith('.py')})
    require(len(files)==166,'incomplete source inventory')
    cls={}
    for label,(keys,why) in GROUPS.items():
        for key in keys.split():
            require(key not in cls,'duplicate '+key)
            cls[key]=(label,why)
    rows=[];graph={}
    for key,p in sorted(files.items()):
        raw=p.read_bytes();code=raw.decode('utf-8-sig')
        tree=ast.parse(code,filename=key)
        dep=imports(tree)
        if key.startswith('frontier/'):
            label,why=cls[p.stem]
            if label!='WINDOWS_ARCHIVE':graph[p.stem]=dep
        elif key=='gradient_test/model.py':
            label,why='CUDA_MODEL','Unchanged small decoder and checkpoint loader. Moved to device by runtime adapter.'
            graph['model']=dep
        else:
            label,why='LEGACY_CLOSED','Old results/diagnostics. No reruns. Model, gradient and matmul kernels may be tensorizable.'
        rows.append(dict(path=key,sha256=digest(p),lines=len(code.splitlines()),category=label,
            calls=sum(isinstance(n,ast.Call) for n in ast.walk(tree)),extra_imports=' '.join(sorted(dep-sys.stdlib_module_names)),
            windows_path=bool(re.search(r'[A-Za-z]:[\\/]',code)),reason=why))
    require(set(cls)=={p.stem for k,p in files.items() if k.startswith('frontier/')},'classification mismatch')
    def reach(todo):
        seen=set()
        while todo:
            k=todo.pop()
            if k in seen:continue
            seen.add(k);todo.extend(graph.get(k,set()))
        return seen
    called=reach([v[0] for v in PHASES.values() if v[0]!='batch']+['model','causal_grad','catalog_replicate'])
    needs=reach(list(graph))-set(graph)-sys.stdlib_module_names
    require(needs=={'torch','numpy','sentencepiece'},str(needs))
    require(not [v for v in rows if v['windows_path'] and v['category'] not in ('LEGACY_CLOSED','WINDOWS_ARCHIVE')],'absolute path dependency')
    for r in rows:r['active_import_or_entry']=r['category'] not in ('LEGACY_CLOSED','WINDOWS_ARCHIVE') and Path(r['path']).stem in called
    sums=dict(files=len(rows),runtime_modules=len(graph),active_or_imported=len(set(graph)&called),
        ast_categories=dict(collections.Counter(x['category'] for x in rows)),external_imports=sorted(needs))
    return rows,sums
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path)
    o=a.parse_args();rows,sums=scan(o.root.resolve());print(sums)
    if o.out:
        buf=io.StringIO(newline='')
        w=csv.DictWriter(buf,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        atomic(o.out/'code_audit.csv',buf.getvalue().encode('utf8'))
        atomic(o.out/'code_audit.json',sums)
