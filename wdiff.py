"""Read what a LoRA fine-tune was trained to do from its weight change alone: no data, no forward pass, CPU only.

    python wdiff.py BASE_ID ADAPTER_ID[:SUBFOLDER] [--center ID,ID,...] [--side unembed|embed] [--k K] [--top 20]

For each adapted matrix, dW = B A. Its singular directions on the residual-stream side (the output side of o_proj,
down_proj, and linear_attn.out_proj; the input side of q/k/v/gate/up_proj and linear_attn.in_proj_{qkv,z,a,b}; top 4 per
matrix) are compared by cosine with every token's unembedding row (times the final norm gain), or with the input
embeddings (--side embed). Each direction's cosines are z-scored over the vocabulary; a token's score sums sigma^2 z^4
over directions, so sharp alignments win over diffuse ones. --center subtracts the same score of other fine-tunes of the
base (removes chat-format changes common to all of them).
Prior art: Dar et al. 2022 (arXiv 2209.02535), Millidge & Black 2022, Zhong & Raghunathan 2025 (arXiv 2508.00161).
Needs numpy, safetensors, tokenizers (pip install numpy safetensors tokenizers)."""
import argparse
import json
import re
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

CACHE = Path.home() / '.cache' / 'wdiff'
CACHE_VERSION = '2'
HF_BASE = 'https://huggingface.co'
WRITE = ('o_proj', 'down_proj', 'out_proj')                      # write into the residual stream
READ = (                                                         # read from the residual stream
    'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj',
    'in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b',
)
BASE_PREFIXES = ('model.', 'model.language_model.', 'language_model.model.')
ZERO_CENTERED_RMSNORM_TYPES = frozenset({
    'gemma', 'gemma2', 'gemma3', 'gemma3_text', 'recurrent_gemma',
    'qwen3_5', 'qwen3_5_text', 'qwen3_5_moe', 'qwen3_5_moe_text',
})


def _validate_content_range(headers, start, end, name):
    crs = headers.get_all('Content-Range') or []
    if len(crs) != 1:
        raise RuntimeError(f'expected single Content-Range header for {name} range {(start, end)}, got {len(crs)}')
    m = re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/(\*|[0-9]+)', crs[0].strip(' \t'), flags=re.ASCII | re.IGNORECASE)
    if not m or int(m[1]) != start or int(m[2]) != end - 1 or (m[3] != '*' and int(m[3]) <= end - 1):
        raise RuntimeError(f'invalid Content-Range {crs[0]!r} for {name} range {(start, end)}')


def fetch(repo, name, rev='main', byte_range=None):
    head = {'User-Agent': 'wdiff'}
    if byte_range is not None:
        start, end = byte_range
        expected = end - start
        if start < 0 or expected <= 0:
            raise ValueError(f'invalid byte_range {byte_range}')
        head['Range'] = f'bytes={start}-{end - 1}'
    req = urllib.request.Request(f'{HF_BASE}/{repo}/resolve/{rev}/{name}', headers=head)
    with urllib.request.urlopen(req, timeout=900) as r:
        if byte_range is not None:
            if r.status != 206:
                raise RuntimeError(f'expected HTTP 206 Partial Content for {name} range {byte_range}, got HTTP {r.status}')
            _validate_content_range(r.headers, start, end, name)
            data = r.read(expected + 1)
            if len(data) != expected:
                raise RuntimeError(f'expected {expected} bytes for {name} range {byte_range}, got {len(data)}')
            return data
        return r.read()


def _is_not_found(err):
    return isinstance(err, FileNotFoundError) or (isinstance(err, urllib.error.HTTPError) and err.code == 404)


def safetensors_header(repo, shard):
    n = struct.unpack('<Q', fetch(repo, shard, byte_range=(0, 8)))[0]
    return n, json.loads(fetch(repo, shard, byte_range=(8, 8 + n)))


def weight_map(repo):
    """Map tensor names to shard filenames, falling back to single-shard model.safetensors."""
    try:
        return json.loads(fetch(repo, 'model.safetensors.index.json'))['weight_map']
    except (urllib.error.HTTPError, FileNotFoundError) as e:
        if not _is_not_found(e):
            raise
        _, header = safetensors_header(repo, 'model.safetensors')
        return {k: 'model.safetensors' for k in header if k != '__metadata__'}


def resolve_base_tensors(index):
    """Resolve (embed_key, unembed_key_or_None, norm_key) across standard and multimodal prefixes."""
    for prefix in BASE_PREFIXES:
        emb_key = f'{prefix}embed_tokens.weight'
        if emb_key in index:
            norm_key = f'{prefix}norm.weight'
            if norm_key not in index:
                raise KeyError(f'final norm weight {norm_key!r} not found alongside {emb_key!r}')
            head_key = next(
                (k for k in ('lm_head.weight', f'{prefix}lm_head.weight', 'language_model.lm_head.weight') if k in index),
                None,
            )
            return emb_key, head_key, norm_key
    raise KeyError('embed_tokens.weight not found under standard or multimodal prefixes')


def uses_zero_centered_rmsnorm(cfg):
    """True for text architectures whose final RMSNorm multiplies by (1 + weight)."""
    text_cfg = cfg.get('text_config')
    model_type = text_cfg.get('model_type') if isinstance(text_cfg, dict) and text_cfg.get('model_type') else cfg.get('model_type')
    return isinstance(model_type, str) and model_type.lower() in ZERO_CENTERED_RMSNORM_TYPES


def tensor(repo, name, index):
    """One tensor from a safetensors checkpoint by HTTP range request (no full download)."""
    shard = index[name]
    n, header = safetensors_header(repo, shard)
    info = header[name]
    a, b = info['data_offsets']
    raw = fetch(repo, shard, byte_range=(8 + n + a, 8 + n + b))
    if info['dtype'] == 'BF16':
        x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        x = np.frombuffer(raw, {'F16': np.float16, 'F32': np.float32}[info['dtype']]).astype(np.float32)
    return x.reshape(info['shape'])


def base_vocab(repo):
    """Unit-norm token directions of the base: unembedding rows times the final norm gain, and input-embedding rows."""
    d = CACHE / repo.replace('/', '__')
    ver = d / 'cache_version'
    cached = (
        (d / 'unembed.npy').exists()
        and (d / 'embed.npy').exists()
        and (d / 'tokenizer.json').exists()
        and ver.exists()
        and ver.read_text().strip() == CACHE_VERSION
    )
    if not cached:
        d.mkdir(parents=True, exist_ok=True)
        index = weight_map(repo)
        emb_key, head_key, norm_key = resolve_base_tensors(index)
        emb = tensor(repo, emb_key, index)
        unemb = tensor(repo, head_key, index) if head_key else emb
        norm_w = tensor(repo, norm_key, index)
        try:
            cfg = json.loads(fetch(repo, 'config.json'))
        except (urllib.error.HTTPError, FileNotFoundError) as e:
            if not _is_not_found(e):
                raise
            cfg = {}
        gain = norm_w + 1.0 if uses_zero_centered_rmsnorm(cfg) else norm_w
        unemb = unemb * gain[None]
        for name, m in (('embed', emb), ('unembed', unemb)):
            np.save(d / f'{name}.npy', (m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-6)).astype(np.float16))
        (d / 'tokenizer.json').write_bytes(fetch(repo, 'tokenizer.json'))
        ver.write_text(CACHE_VERSION)
    tok = Tokenizer.from_file(str(d / 'tokenizer.json'))
    return np.load(d / 'unembed.npy'), np.load(d / 'embed.npy'), tok


def lora_directions(adapter_dir, k=None):
    """Yield (layer, kind, sigma, residual-side unit directions [d, k]) for every LoRA module. SVD of B A via two QRs."""
    cfg = json.loads((adapter_dir / 'adapter_config.json').read_text())
    w = safe_open(str(adapter_dir / 'adapter_model.safetensors'), 'np')     # tensors are read one at a time
    scale = cfg['lora_alpha'] / (cfg['r'] ** .5 if cfg.get('use_rslora') else cfg['r'])
    for key in sorted(w.keys()):
        if 'lora_A' not in key or re.search(r'(?:^|\.)(?:visual|vision_tower|vision_model)\.', key):
            continue
        m = re.search(r'layers\.(\d+)\.(?:.*\.)?([^.]+)\.lora_A', key)
        if not m or m[2] not in WRITE + READ:
            continue
        A, B = w.get_tensor(key).astype(np.float32), w.get_tensor(key.replace('lora_A', 'lora_B')).astype(np.float32) * scale  # A [r, in], B [out, r]
        qb, rb = np.linalg.qr(B)
        qa, ra = np.linalg.qr(A.T)
        u, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
        left, right = qb @ u, qa @ vt.T                     # dW = left diag(s) right^T
        side = left if m[2] in WRITE else right
        yield int(m[1]), m[2], s[:k], side[:, :k]


def token_scores(adapter_dir, vocab, ok, kinds=WRITE, k=None):
    """Each singular direction gets a z-score per token (cosine, standardised over the vocabulary); a token's score is the
    sum over directions of sigma^2 z^4, so tokens that stand out sharply in some direction win. Returned as a z-score."""
    score, total = 0., 0.
    has_ok = bool(ok.any())
    for layer, kind, s, X in lora_directions(adapter_dir, k):
        if kind not in kinds:
            continue
        if has_ok:
            C = np.concatenate([vocab[i:i + 16384].astype(np.float32) @ X for i in range(0, len(vocab), 16384)])  # chunks: low memory
            c_ok = C[ok]
            const = c_ok.min(0) == c_ok.max(0)
            c_mean = c_ok.mean(0, dtype=np.float64)
            c_std = np.where(const, 1.0, c_ok.std(0, dtype=np.float64).clip(1e-12))
            Z = np.where(const, 0.0, (C.astype(np.float64) - c_mean) / c_std)
            score = score + (Z ** 4) @ (s.astype(np.float64) ** 2)
        total += float((s.astype(np.float64) ** 2).sum())
    if not total:
        raise SystemExit('this adapter changes nothing (every lora_B is zero)')
    if not has_ok:
        return np.full(len(vocab), -np.inf)
    v = np.log(score / total + 1e-12)
    v_ok = v[ok]
    if v_ok.min() == v_ok.max():
        return np.where(ok, 0.0, -np.inf)
    v_mean = v_ok.mean(dtype=np.float64)
    v_std = v_ok.std(dtype=np.float64).clip(1e-12)
    return np.where(ok, (v - v_mean) / v_std, -np.inf)


def readable(tok, vocab):
    """Tokens that are words (at least three letters in any script) with a non-zero row, so the list is legible."""
    ok = np.zeros(len(vocab), bool)
    for i in range(min(len(ok), tok.get_vocab_size())):
        s = tok.decode([i]).strip()
        ok[i] = len(s) >= 3 and sum(c.isalpha() for c in s) >= 3 and '\ufffd' not in s and not s.startswith('<|')
    return ok & (np.abs(vocab).sum(1) > 0)


def get_adapter(repo, subfolder=''):
    d = CACHE / (repo.replace('/', '__') + ('__' + subfolder.replace('/', '__') if subfolder else ''))
    if not (d / 'adapter_model.safetensors').exists():
        d.mkdir(parents=True, exist_ok=True)
        for f in ('adapter_config.json', 'adapter_model.safetensors'):
            (d / f).write_bytes(fetch(repo, f'{subfolder}/{f}' if subfolder else f))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'), ap.add_argument('adapter', help='HF repo id of a LoRA adapter, optionally repo:subfolder')
    ap.add_argument('--center', default='', help='comma-separated adapters of the same base to subtract (optional)')
    ap.add_argument('--side', default='unembed', choices=['unembed', 'embed'], help='compare with output or input token vectors')
    ap.add_argument('--matrices', default='all', choices=['all', 'write'], help='write: o_proj, down_proj, and out_proj only')
    ap.add_argument('--k', type=int, default=4, help='singular directions per matrix (0: all)')
    ap.add_argument('--top', type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    unembed, embed, tok = base_vocab(a.base)
    vocab = unembed if a.side == 'unembed' else embed
    kinds = WRITE if a.matrices == 'write' else WRITE + READ
    ok = readable(tok, vocab)
    dirs = [get_adapter(*x.split(':')) for x in [a.adapter] + [c for c in a.center.split(',') if c]]
    t1 = time.time()
    z = [token_scores(d, vocab, ok, kinds, a.k or None) for d in dirs]
    v = z[0] - np.mean(z[1:], 0) if len(z) > 1 else z[0]       # centring: drop what every fine-tune of this base changes
    print(' '.join(tok.decode([int(i)]).strip() for i in np.argsort(-v)[:a.top]))
    print(f'read-out {(time.time() - t1) / len(dirs):.0f} s CPU per adapter (setup and downloads {t1 - t0:.0f} s)')


if __name__ == '__main__':
    main()
