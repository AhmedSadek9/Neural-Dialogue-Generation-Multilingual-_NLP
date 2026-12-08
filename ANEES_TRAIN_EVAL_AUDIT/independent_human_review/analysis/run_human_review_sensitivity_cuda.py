"""Read-only post-hoc sensitivity evaluation of frozen Anees/Seq2Seq v1.0.
Run from the project root. CUDA-only, FP32, no training.
Optional SENSITIVITY_BATCH_SIZE environment variable (default 16).
"""
import os
import sys
import json
import csv
import math
import hashlib
import time
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

sys.dont_write_bytecode = True
os.environ['SEQ2SEQ_DEVICE'] = 'cuda'
ROOT = Path.cwd()
DATA = ROOT / 'data' / 'processed' / 'anees_v1'
MODEL = ROOT / 'models' / 'Seq2Seq_LSTM_v1.0'
OUT = ROOT.parent / 'ANEES_TRAIN_EVAL_AUDIT' / 'independent_human_review' / 'analysis'
PLAN = OUT / 'HUMAN_REVIEW_SENSITIVITY_PLAN.json'
BENCH = ROOT / 'experiments' / 'shared_test_evaluation' / 'test_generation_benchmark.jsonl'
EXPECTED = {
    'validation': (67710, '20fb3a3803f7ffde51c6666ca7d88cc2a2c1ace2795328cb1c97490b5b0601fb', 3.55468383),
    'test': (75427, '2f109e8b29174c138241497c4ed0f0fc87df2ff4e1d86ff29dc32f2cd34562f2', 3.566701542703676),
}
WEIGHT_HASH = 'e7c6c433fe0142f47475807510192f7100ede65dd357290a8b5b36d3e98ec3d7'
BENCH_HASH = '7b9caed82de0982372a9163c9e7c79c7105af220cfab8e7f3e9f8f562fa2317e'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

for path in [PLAN, BENCH, MODEL/'inference.py', MODEL/'model_weights.pt', MODEL/'tokenizer.json']:
    assert path.is_file(), f'Missing: {path}'
plan = json.loads(PLAN.read_text(encoding='utf-8-sig'))
assert plan['dataset_version'] == '1.0'
assert plan['status'] == 'planned_only'
assert plan['dataset_sha256']['train'] == sha(DATA/'train.jsonl')
assert plan['benchmark_sha256'] == sha(BENCH) == BENCH_HASH
assert sha(MODEL/'model_weights.pt') == WEIGHT_HASH
exclude = {s: {r['sample_id']:r for r in plan['excluded_'+s]} for s in EXPECTED}
assert len(exclude['validation']) == len(plan['excluded_validation']) == 18
assert len(exclude['test']) == len(plan['excluded_test']) == 12
assert set(exclude['validation']).isdisjoint(exclude['test'])
bench = [json.loads(x) for x in BENCH.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
assert len(bench) == len({r['sample_id'] for r in bench}) == 1000
assert not (set(exclude['test']) & {r['sample_id'] for r in bench})
assert plan['benchmark_overlap_ids'] == []
print('Plan, benchmark and frozen weights: PASS', flush=True)

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable. Check PyTorch CUDA installation and GPU driver. No CPU fallback.')
DEVICE = torch.device('cuda:0')
torch.cuda.set_device(DEVICE)
# Keep full precision; do not introduce mixed precision or TF32.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
BATCH = int(os.environ.get('SENSITIVITY_BATCH_SIZE', '16'))
assert 1 <= BATCH <= 32, 'Use a batch size between 1 and 32.'
print(f'CUDA device: {torch.cuda.get_device_name(DEVICE)} | Batch size: {BATCH} | FP32', flush=True)
free, total = torch.cuda.mem_get_info(DEVICE)
print(f'GPU memory: {free/2**30:.2f} GiB free / {total/2**30:.2f} GiB total', flush=True)
sys.path.insert(0, str(MODEL))
import inference as inf
assert inf.DEVICE.type == 'cuda'
assert all(p.device == DEVICE and p.dtype == torch.float32 for p in inf.model.parameters())
assert inf.model.training is False

def target(text):
    ids = inf.truncate_ids(inf.tokenizer.encode(text).ids, inf.MAX_TGT_LEN - 2)
    return [inf.BOS_ID] + ids + [inf.EOS_ID]

@torch.inference_mode()
def batch_losses(batch):
    sources = [torch.tensor(inf.encode_source(r['context'], r['input'], r['language']), dtype=torch.long) for r in batch]
    targets = [torch.tensor(target(r['response']), dtype=torch.long) for r in batch]
    # Packed LSTM sequence lengths stay on the CPU.
    lengths = torch.tensor([len(x) for x in sources], dtype=torch.long, device='cpu')
    src = pad_sequence(sources, batch_first=True, padding_value=inf.PAD_ID).to(DEVICE)
    tgt = pad_sequence(targets, batch_first=True, padding_value=inf.PAD_ID).to(DEVICE)
    labels = tgt[:, 1:]
    logits = inf.model(src, lengths, tgt[:, :-1])
    losses = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=inf.PAD_ID, reduction='none')
    nlls = losses.double().sum(1).cpu().tolist()
    counts = labels.ne(inf.PAD_ID).sum(1).cpu().tolist()
    assert all(n > 0 and math.isfinite(loss) for n, loss in zip(counts, nlls))
    return counts, nlls

# Test the actual teacher-forced path for both languages before the full scan.
smoke = {}
with (DATA / 'validation.jsonl').open(encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        smoke.setdefault(r['language'], r)
        if set(smoke) == {'ar', 'en'}:
            break
assert set(smoke) == {'ar', 'en'}
for lang in ('en', 'ar'):
    batch_losses([smoke[lang]])
batch_losses([smoke['en'], smoke['ar']])
torch.cuda.synchronize(DEVICE)
print('CUDA English, Arabic and mixed-language forward-pass smoke tests: PASS', flush=True)

# Each aggregate: sample count, valid target-token count, summed token NLL.
metrics = []
removed_details = []
results = {}

@torch.inference_mode()
def evaluate(split):
    expected_count, expected_hash, previous_loss = EXPECTED[split]
    path = DATA / (split+'.jsonl')
    assert sha(path) == expected_hash, f'Dataset hash mismatch: {split}'
    print(f'\n{split}: SHA-256 PASS; evaluating on CUDA...', flush=True)
    totals = defaultdict(lambda: [0, 0, 0.0])
    seen_ids = set()
    found = set()
    seen_lang = Counter()
    start = time.perf_counter()
    def add(scope, lang, tokens, nll):
        for group in ('all', lang):
            a = totals[(scope, group)]
            a[0] += 1
            a[1] += tokens
            a[2] += nll
    def process(batch):
        counts, nlls = batch_losses(batch)
        for r, n, loss in zip(batch, counts, nlls):
            assert n > 0 and math.isfinite(loss)
            sid, lang = r['sample_id'],r['language']
            add('original', lang, n, loss)
            if sid in exclude[split]:
                meta = exclude[split][sid]
                assert r['conversation_id'] == meta['conversation_id'] and lang == meta['language']
                found.add(sid)
                add('excluded', lang, n, loss)
                removed_details.append({'split':split, **meta, 'target_tokens':n, 'summed_nll':loss, 'token_loss':loss/n})
            else:
                add('sensitivity', lang, n, loss)
    batch = []
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            r = json.loads(line)
            assert r['split'] == split and r['language'] in ('ar','en')
            assert r['sample_id'] not in seen_ids
            seen_ids.add(r['sample_id'])
            seen_lang[r['language']] += 1
            batch.append(r)
            if len(batch) == BATCH:
                process(batch); batch = []
                if len(seen_ids) % 3200 == 0:
                    print(f'{split}: {len(seen_ids):,}/{expected_count:,}', flush=True)
    if batch: process(batch)
    assert len(seen_ids) == expected_count
    assert seen_lang == ({'en':34143,'ar':33567} if split=='validation' else {'en':37993,'ar':37434})
    assert found == set(exclude[split])
    assert sha(path) == expected_hash
    for lang in ('all','en','ar'):
        orig, kept, removed = [totals[(scope, lang)] for scope in ('original','sensitivity','excluded')]
        assert orig[0] == kept[0]+removed[0] and orig[1] == kept[1]+removed[1]
        assert math.isclose(orig[2],kept[2]+removed[2],rel_tol=1e-10,abs_tol=1e-8)
        for scope, values in [('original',orig),('sensitivity',kept),('excluded',removed)]:
            n,tok,nll = values
            loss = nll/tok if tok else None
            metrics.append({'split':split,'scope':scope,'language':lang,'samples':n,'target_tokens':tok,'summed_nll':nll,'loss':loss,'perplexity':math.exp(loss) if loss is not None else None})
    a,b = totals[('original','all')],totals[('sensitivity','all')]
    original, filtered = a[2]/a[1],b[2]/b[1]
    gap = original-previous_loss
    result = {'original_samples':a[0],'sensitivity_samples':b[0], 'excluded_samples':len(found),'original_loss':original,'sensitivity_loss':filtered,'delta_loss':filtered-original,'original_perplexity':math.exp(original),'sensitivity_perplexity':math.exp(filtered),'delta_perplexity':math.exp(filtered)-math.exp(original),'previous_colab_loss':previous_loss,'baseline_difference':gap,'baseline_reproduction_within_1e-4':abs(gap)<=1e-4,'elapsed_seconds':time.perf_counter()-start}
    print(json.dumps(result, indent=2), flush=True)
    return result

for split in EXPECTED: results[split] = evaluate(split)
assert sha(MODEL/'model_weights.pt') == WEIGHT_HASH
assert sha(BENCH) == BENCH_HASH
assert len(removed_details) == 30
stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
report = OUT / f'SENSITIVITY_EVALUATION_{stamp}.json'
metric_csv = OUT / f'SENSITIVITY_METRICS_{stamp}.csv'
removed_csv = OUT / f'SENSITIVITY_EXCLUDED_SAMPLE_LOSSES_{stamp}.csv'
for path, rows in [(metric_csv,metrics),(removed_csv,removed_details)]:
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row))); w.writeheader(); w.writerows(rows)
summary = {'status':'completed','dataset_version':'1.0','device':str(DEVICE),'gpu_name':torch.cuda.get_device_name(DEVICE),'precision':'FP32','tf32_enabled':False,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(DEVICE),'torch_version':torch.__version__,'batch_size':BATCH,'weight_sha256':WEIGHT_HASH,'plan_sha256':sha(PLAN),'benchmark_sha256':BENCH_HASH,'benchmark_samples':1000,'benchmark_overlap':0,'generation_evaluation_rerun':False,'scope':'post-hoc combined 30-sample conversation-specific exclusion; not exhaustive or a new blind test','source_adjudication':{'SUF_0302':'similar_topic_with_translation_error; en_train_15399 blind date, train manifest','SUF_0330':'unrelated_with_generic_response_overlap; en_train_3956 Get changed, not retained'},'human_verification':'40 targeted human labels supplied; four full-equivalence flags disputed, conservatively excluded in this post-hoc evaluation','results':results,'dataset_modified':False,'model_modified':False,'retraining':False,'metrics_csv':metric_csv.name,'excluded_sample_losses_csv':removed_csv.name}
with report.open('x',encoding='utf-8') as f: json.dump(summary,f,ensure_ascii=False,indent=2)
print('\nSENSITIVITY EVALUATION: COMPLETE')
print('Baseline reproduction:', 'PASS' if all(r['baseline_reproduction_within_1e-4'] for r in results.values()) else 'REVIEW REQUIRED')
print('Report:', report)
print('Metrics:', metric_csv)
print('Excluded sample losses:', removed_csv)
print('Dataset/model modifications: NONE | Retraining: NO')
