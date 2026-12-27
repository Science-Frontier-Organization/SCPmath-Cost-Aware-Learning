"""Reduce two public logs to numeric fields. Run once if rebuilding data/."""
from pathlib import Path
import csv
import gzip
import hashlib
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TMP = ROOT / 'tmp'
sys.path.insert(0, str(TMP / 'deps'))


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected data release: {path}')
    return path


def main():
    import duckdb
    DATA.mkdir(exist_ok=True)
    src = verify(TMP / 'math_samples.csv.gz',
                 '1d140c4373c837efb0e5761b55773dd51b3aea4745befa47a96d30ef20eaa364')
    names = {'pilot-20260924': 'Qwen3.5-9B', 'main-35b-20260924': 'Qwen3.5-35B-A3B',
             'main-nemotron-20260924': 'Nemotron-3-Nano-30B-A3B'}
    with gzip.open(src, 'rt', encoding='utf8') as f, (DATA/'single.csv').open('w', newline='') as out:
        wr = csv.writer(out)
        wr.writerow(('model', 'bench', 'mode', 'question', 'draw', 'tokens', 'correct', 'within_2048'))
        ids = {}
        for r in csv.DictReader(f):
            if (r['run'] not in names or r['label'] != 'M0' or r['when'] != 'u0'
                    or r['rule'] != 'first'):
                continue
            key = (r['bench'], r['task_id'])
            i = ids.setdefault(key, len(ids))
            wr.writerow([names[r['run']], r['bench'], r['mode'], i, r['draw'],
                         r['tokens'], r['correct'], r['within_2048']])
    src = verify(TMP / 'qwen/data/generations-00000-of-00001.parquet',
                 '7a626d7932bc2561407f54905c47d592d21af662d97cd23de90935a6dfa970b1')
    rows = duckdb.connect(':memory:').execute("""
        select run_id, question_index, sample_index, num_tokens, prediction_normalized,
               ground_truth_normalized, is_correct, k
        from read_parquet(?) order by 1, 2, 3
    """, [str(src)]).fetchall()
    ids = {}
    with (DATA/'votes.csv').open('w', newline='') as out:
        wr = csv.writer(out)
        wr.writerow(('run','question','draw','tokens','answer_id','correct','k'))
        for run, prompt, draw, cost, ans, truth, ok, k in rows:
            assert ans is not None and ok == (ans == truth)
            codes = ids.setdefault(prompt, {})
            code = codes.setdefault(ans, len(codes))
            wr.writerow((run, prompt, draw, cost, code, int(ok), k))
    assert len(ids) == 30 and len(rows) == 7680


if __name__ == '__main__':
    main()
