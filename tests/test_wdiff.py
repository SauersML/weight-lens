"""Offline CPU loopback-HTTP and synthetic-fixture tests for wdiff.py (zero external network)."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel


def _load_wdiff():
    wdiff_path = Path(__file__).resolve().parent.parent / 'wdiff.py'
    spec = importlib.util.spec_from_file_location('wdiff', str(wdiff_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules['wdiff'] = mod
    spec.loader.exec_module(mod)
    return mod


wdiff = _load_wdiff()


def _build_tokenizer(words: list[str]) -> Tokenizer:
    vocab = {w: i for i, w in enumerate(words)}
    return Tokenizer(WordLevel(vocab=vocab, unk_token='<|unk|>'))


def _encode_bf16(arr_f32: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16).tobytes()


def _write_bf16_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a minimal valid safetensors file containing BF16 tensors."""
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        raw = _encode_bf16(arr)
        header[name] = {
            'dtype': 'BF16',
            'shape': list(arr.shape),
            'data_offsets': [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(',', ':')).encode('utf-8')
    path.write_bytes(len(hdr_bytes).to_bytes(8, 'little') + hdr_bytes + b''.join(chunks))


@contextmanager
def _loopback_hf_server(
    files_by_repo: dict[str, dict[str, bytes]],
    cache_dir: Path,
    *,
    http_errors: dict[tuple[str, str], int] | None = None,
    ignore_range: set[tuple[str, str]] | None = None,
    truncate_206: set[tuple[str, str]] | None = None,
    content_range_override: dict[tuple[str, str], list[str]] | None = None,
):
    """Serve synthetic Hugging Face files over real 127.0.0.1 HTTP with RFC-compliant Range support."""
    errors = http_errors or {}
    no_range = ignore_range or set()
    trunc = truncate_206 or set()
    cr_override = content_range_override or {}
    requests_log: list[dict[str, object]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return None

        def do_GET(self):
            parts = self.path.lstrip('/').split('/')
            # Expected: <org>/<model>/resolve/<rev>/<filename...>
            if len(parts) < 5 or parts[2] != 'resolve':
                self.send_response(404)
                self.end_headers()
                return
            repo = f'{parts[0]}/{parts[1]}'
            name = '/'.join(parts[4:])
            rng_hdr = self.headers.get('Range')
            rec: dict[str, object] = {'repo': repo, 'name': name, 'range': rng_hdr, 'bytes_written': 0}
            requests_log.append(rec)

            if (repo, name) in errors:
                code = errors[(repo, name)]
                self.send_response(code)
                self.end_headers()
                return
            repo_files = files_by_repo.get(repo, {})
            if name not in repo_files:
                self.send_response(404)
                self.end_headers()
                return

            data = repo_files[name]
            if rng_hdr and (repo, name) not in no_range:
                start_s, end_s = rng_hdr.removeprefix('bytes=').split('-')
                start, end = int(start_s), int(end_s)
                chunk = data[start:end + 1]
                if (repo, name) in trunc:
                    chunk = chunk[:max(1, len(chunk) // 2)]
                self.send_response(206)
                if (repo, name) in cr_override:
                    for cr_val in cr_override[(repo, name)]:
                        self.send_header('Content-Range', cr_val)
                else:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{len(data)}')
                self.send_header('Content-Length', str(len(chunk)))
                self.end_headers()
                try:
                    self.wfile.write(chunk)
                    rec['bytes_written'] = len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            try:
                for i in range(0, len(data), 65536):
                    self.wfile.write(data[i:i + 65536])
                    self.wfile.flush()
                    rec['bytes_written'] = int(rec['bytes_written']) + len(data[i:i + 65536])
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    thread.start()

    orig_base = wdiff.HF_BASE
    orig_cache = wdiff.CACHE
    wdiff.HF_BASE = f'http://127.0.0.1:{port}'
    wdiff.CACHE = cache_dir
    try:
        yield requests_log
    finally:
        wdiff.HF_BASE = orig_base
        wdiff.CACHE = orig_cache
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestMultimodalPrefixDiscovery(unittest.TestCase):
    def test_standard_untied_and_tied_prefixes(self) -> None:
        idx_untied = {
            'model.embed_tokens.weight': 's1.safetensors',
            'model.norm.weight': 's2.safetensors',
            'lm_head.weight': 's2.safetensors',
        }
        self.assertEqual(
            wdiff.resolve_base_tensors(idx_untied),
            ('model.embed_tokens.weight', 'lm_head.weight', 'model.norm.weight'),
        )

        idx_tied = {
            'model.embed_tokens.weight': 'model.safetensors',
            'model.norm.weight': 'model.safetensors',
        }
        self.assertEqual(
            wdiff.resolve_base_tensors(idx_tied),
            ('model.embed_tokens.weight', None, 'model.norm.weight'),
        )

    def test_multimodal_prefixes_ignore_mtp_and_visual_norms(self) -> None:
        idx_qwen35 = {
            'model.language_model.embed_tokens.weight': 'model-00001.safetensors',
            'model.language_model.norm.weight': 'model-00002.safetensors',
            'mtp.norm.weight': 'model-00002.safetensors',
            'model.visual.merger.norm.weight': 'model-00001.safetensors',
        }
        self.assertEqual(
            wdiff.resolve_base_tensors(idx_qwen35),
            ('model.language_model.embed_tokens.weight', None, 'model.language_model.norm.weight'),
        )

        idx_gemma3 = {
            'language_model.model.embed_tokens.weight': 's1.safetensors',
            'language_model.model.norm.weight': 's2.safetensors',
            'language_model.lm_head.weight': 's2.safetensors',
        }
        self.assertEqual(
            wdiff.resolve_base_tensors(idx_gemma3),
            ('language_model.model.embed_tokens.weight', 'language_model.lm_head.weight', 'language_model.model.norm.weight'),
        )

    def test_missing_embed_or_norm_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            wdiff.resolve_base_tensors({'lm_head.weight': 's.safetensors'})
        with self.assertRaises(KeyError):
            wdiff.resolve_base_tensors({'model.language_model.embed_tokens.weight': 's.safetensors'})


class TestZeroCenteredRMSNormDetection(unittest.TestCase):
    def test_exact_text_architecture_semantics_including_gemma3n_and_gemma4_negatives(self) -> None:
        positives = [
            {'model_type': 'gemma'},
            {'model_type': 'gemma2'},
            {'model_type': 'gemma3'},
            {'model_type': 'gemma3', 'text_config': {'model_type': 'gemma3_text'}},
            {'model_type': 'gemma3_text'},
            {'model_type': 'paligemma', 'text_config': {'model_type': 'gemma'}},
            {'model_type': 'paligemma', 'text_config': {'model_type': 'gemma2'}},
            {'model_type': 'recurrent_gemma'},
            {'model_type': 'qwen3_5', 'text_config': {'model_type': 'qwen3_5_text'}},
            {'model_type': 'qwen3_5_moe', 'text_config': {'model_type': 'qwen3_5_moe_text'}},
            {'model_type': 'qwen3_5_text'},
        ]
        for cfg in positives:
            self.assertTrue(wdiff.uses_zero_centered_rmsnorm(cfg), f'expected True for {cfg}')

        # Gemma 3n and Gemma 4 (both top-level and *_text) multiply directly by w, not (1 + w).
        negatives = [
            {},
            {'model_type': 'gemma3n'},
            {'model_type': 'gemma3n_text'},
            {'model_type': 'gemma3n', 'text_config': {'model_type': 'gemma3n_text'}},
            {'model_type': 'gemma4'},
            {'model_type': 'gemma4_text'},
            {'model_type': 'gemma4', 'text_config': {'model_type': 'gemma4_text'}},
            {'model_type': 'qwen2'},
            {'model_type': 'qwen3'},
            {'model_type': 'llama'},
            {'model_type': 'mistral'},
            {'model_type': 'deepseek_v3', 'text_config': None},
        ]
        for cfg in negatives:
            self.assertFalse(wdiff.uses_zero_centered_rmsnorm(cfg), f'expected False for {cfg}')

    def test_base_vocab_applies_one_plus_w_only_for_verified_zero_centered_models(self) -> None:
        words = ['<|unk|>', 'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta']
        tok_bytes = _build_tokenizer(words).to_str().encode('utf-8')
        emb = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [1.0, -1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.5, 0.5, 0.5, 0.5],
            ],
            dtype=np.float32,
        )
        # Channel 0 raw weight -0.75: direct w flips sign, (1 + w) = +0.25 preserves sign.
        norm_w = np.array([-0.75, 0.0, 1.0, 2.0], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            shard_q = tmp_p / 'qwen35.safetensors'
            _write_bf16_safetensors(
                shard_q,
                {
                    'model.language_model.embed_tokens.weight': emb,
                    'model.language_model.norm.weight': norm_w,
                },
            )
            shard_std = tmp_p / 'std.safetensors'
            save_file(
                {
                    'model.embed_tokens.weight': emb,
                    'model.norm.weight': norm_w,
                    'lm_head.weight': emb,
                },
                str(shard_std),
            )
            std_bytes = shard_std.read_bytes()

            files = {
                'org/qwen35-synth': {
                    'config.json': json.dumps({'model_type': 'qwen3_5', 'text_config': {'model_type': 'qwen3_5_text'}}).encode(),
                    'model.safetensors.index.json': json.dumps(
                        {
                            'weight_map': {
                                'model.language_model.embed_tokens.weight': 'model-00001.safetensors',
                                'model.language_model.norm.weight': 'model-00001.safetensors',
                            }
                        }
                    ).encode(),
                    'model-00001.safetensors': shard_q.read_bytes(),
                    'tokenizer.json': tok_bytes,
                },
                'org/gemma3n-synth': {
                    'config.json': json.dumps({'model_type': 'gemma3n', 'text_config': {'model_type': 'gemma3n_text'}}).encode(),
                    'model.safetensors': std_bytes,
                    'tokenizer.json': tok_bytes,
                },
                'org/gemma4-synth': {
                    'config.json': json.dumps({'model_type': 'gemma4', 'text_config': {'model_type': 'gemma4_text'}}).encode(),
                    'model.safetensors': std_bytes,
                    'tokenizer.json': tok_bytes,
                },
                'org/llama-synth': {
                    'config.json': json.dumps({'model_type': 'llama'}).encode(),
                    'model.safetensors': std_bytes,
                    'tokenizer.json': tok_bytes,
                },
            }

            with _loopback_hf_server(files, tmp_p / 'cache'):
                unemb_q, emb_q, _ = wdiff.base_vocab('org/qwen35-synth')
                unemb_g3n, _, _ = wdiff.base_vocab('org/gemma3n-synth')
                unemb_g4, _, _ = wdiff.base_vocab('org/gemma4-synth')
                unemb_l, emb_l, _ = wdiff.base_vocab('org/llama-synth')

            expected_1pw = emb * (norm_w + 1.0)[None]
            expected_1pw = (expected_1pw / np.linalg.norm(expected_1pw, axis=1, keepdims=True).clip(1e-6)).astype(np.float16)
            expected_raw = emb * norm_w[None]
            expected_raw = (expected_raw / np.linalg.norm(expected_raw, axis=1, keepdims=True).clip(1e-6)).astype(np.float16)

            np.testing.assert_allclose(unemb_q.astype(np.float32), expected_1pw.astype(np.float32), atol=1e-2)
            for unemb_direct in (unemb_g3n, unemb_g4, unemb_l):
                np.testing.assert_allclose(unemb_direct.astype(np.float32), expected_raw.astype(np.float32), atol=1e-3)
                self.assertLess(float(unemb_direct[1, 0]), 0.0)
            self.assertGreater(float(unemb_q[1, 0]), 0.0)
            np.testing.assert_allclose(emb_q.astype(np.float32), emb_l.astype(np.float32), atol=1e-2)


class TestCacheVersioningUpgrade(unittest.TestCase):
    def test_stale_unversioned_cache_is_rebuilt_on_upgrade_then_reused(self) -> None:
        words = ['<|unk|>', 'alpha', 'beta']
        tok_bytes = _build_tokenizer(words).to_str().encode('utf-8')
        emb = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        norm_w = np.array([-0.5, 0.5], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cache_dir = tmp_p / 'cache'
            repo_cache = cache_dir / 'org__gemma2-upgrade'
            repo_cache.mkdir(parents=True)

            # Simulate legacy pre-upgrade cache produced with raw norm_w:
            # row 1 = [-0.5, 0.5] normalized -> [-0.7070, 0.7070]; no cache_version file.
            legacy_unemb = emb * norm_w[None]
            legacy_unemb = (legacy_unemb / np.linalg.norm(legacy_unemb, axis=1, keepdims=True).clip(1e-6)).astype(np.float16)
            legacy_emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-6)).astype(np.float16)
            np.save(repo_cache / 'unembed.npy', legacy_unemb)
            np.save(repo_cache / 'embed.npy', legacy_emb)
            (repo_cache / 'tokenizer.json').write_bytes(tok_bytes)
            np.testing.assert_allclose(legacy_unemb[1].astype(np.float32), np.array([-0.7070, 0.7070]), atol=1e-3)

            sf = tmp_p / 'model.safetensors'
            save_file(
                {'model.embed_tokens.weight': emb, 'model.norm.weight': norm_w},
                str(sf),
            )
            files = {
                'org/gemma2-upgrade': {
                    'config.json': json.dumps({'model_type': 'gemma2'}).encode(),
                    'model.safetensors': sf.read_bytes(),
                    'tokenizer.json': tok_bytes,
                }
            }

            with _loopback_hf_server(files, cache_dir) as reqs:
                unemb_new, _, _ = wdiff.base_vocab('org/gemma2-upgrade')
                first_call_reqs = len(reqs)
                self.assertGreater(first_call_reqs, 0)
                self.assertEqual((repo_cache / 'cache_version').read_text().strip(), wdiff.CACHE_VERSION)
                # Patched (1 + w) = [0.5, 1.5] normalized -> [0.3162, 0.9487]
                np.testing.assert_allclose(unemb_new[1].astype(np.float32), np.array([0.3162, 0.9487]), atol=2e-3)

                # Second call must hit the versioned cache with zero HTTP requests.
                unemb_cached, _, _ = wdiff.base_vocab('org/gemma2-upgrade')
                self.assertEqual(len(reqs), first_call_reqs)
                np.testing.assert_array_equal(unemb_cached, unemb_new)

                # Old version marker ('1') must also trigger rebuild.
                (repo_cache / 'cache_version').write_text('1')
                wdiff.base_vocab('org/gemma2-upgrade')
                self.assertGreater(len(reqs), first_call_reqs)
                self.assertEqual((repo_cache / 'cache_version').read_text().strip(), wdiff.CACHE_VERSION)


class TestSingleShardFallbackAndRangeValidation(unittest.TestCase):
    def test_single_shard_fallback_reads_only_header_via_http_206(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sf = tmp_p / 'model.safetensors'
            save_file(
                {
                    'model.embed_tokens.weight': np.eye(4, dtype=np.float32),
                    'model.norm.weight': np.ones(4, dtype=np.float32),
                    'big.unused.weight': np.zeros((512, 512), dtype=np.float32),  # 1 MiB payload
                },
                str(sf),
                metadata={'format': 'pt'},
            )
            shard_bytes = sf.read_bytes()
            files = {'org/single-shard': {'model.safetensors': shard_bytes}}
            with _loopback_hf_server(files, tmp_p / 'cache') as reqs:
                wm = wdiff.weight_map('org/single-shard')
                self.assertEqual(
                    wm,
                    {
                        'model.embed_tokens.weight': 'model.safetensors',
                        'model.norm.weight': 'model.safetensors',
                        'big.unused.weight': 'model.safetensors',
                    },
                )
                self.assertNotIn('__metadata__', wm)
                total_served = sum(int(r['bytes_written']) for r in reqs)
                self.assertLess(total_served, 4096)
                self.assertLess(total_served, len(shard_bytes) // 100)

    def test_http_200_ignoring_range_is_rejected_before_consuming_full_body(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            big_payload = b'X' * (16 * 1024 * 1024)
            files = {'org/no-range': {'model.safetensors': big_payload}}
            with _loopback_hf_server(
                files,
                tmp_p / 'cache',
                ignore_range={('org/no-range', 'model.safetensors')},
            ) as reqs:
                with self.assertRaises(RuntimeError) as ctx:
                    wdiff.fetch('org/no-range', 'model.safetensors', byte_range=(0, 8))
                self.assertIn('HTTP 206', str(ctx.exception))
            self.assertLess(int(reqs[0]['bytes_written']), len(big_payload))

    def test_content_range_rfc9110_validation_and_invalid_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            files = {'org/range-err': {'model.safetensors': b'01234abc89abcdef'}}
            key = ('org/range-err', 'model.safetensors')

            # Valid RFC 9110 Content-Range responses for bytes=5-7: ASCII case-insensitive unit, '*', OWS (SP/HTAB), total > last.
            for valid_cr in ('bytes 5-7/*', 'BYTES 5-7/*', 'ByTeS 5-7/16', ' \tbytes 5-7/8\t ', 'bytes 5-7/16'):
                with _loopback_hf_server(files, tmp_p / 'cache', content_range_override={key: [valid_cr]}):
                    self.assertEqual(wdiff.fetch('org/range-err', 'model.safetensors', byte_range=(5, 8)), b'abc')

            # Reject missing, duplicate, wrong-endpoint, wrong-unit, impossible-total, non-OWS trailing NBSP, and malformed Content-Range.
            bad_cases: list[list[str]] = [
                [],                                      # missing Content-Range on 206
                ['bytes 5-7/16', 'bytes 5-7/16'],        # duplicate Content-Range headers
                ['bytes 5-7/3'],                         # impossible total < last
                ['bytes 5-7/7'],                         # impossible total == last (0-indexed last requires total >= 8)
                ['bytes 5-7/garbage'],                   # non-decimal total
                ['bytes 5-7/16\xa0'],                    # non-OWS trailing NBSP (octet 0xA0)
                ['bytes 5-7/16, bytes 5-7/16'],          # comma-combined header
                ['bytes 6-8/16'],                        # wrong endpoints
                ['items 5-7/16'],                        # wrong unit
                ['bytes */16'],                          # unsatisfied range
            ]
            for cr_headers in bad_cases:
                with _loopback_hf_server(files, tmp_p / 'cache', content_range_override={key: cr_headers}):
                    with self.assertRaises(RuntimeError, msg=f'expected rejection for Content-Range={cr_headers!r}'):
                        wdiff.fetch('org/range-err', 'model.safetensors', byte_range=(5, 8))

            with _loopback_hf_server(files, tmp_p / 'cache', truncate_206={key}):
                with self.assertRaises(RuntimeError):
                    wdiff.fetch('org/range-err', 'model.safetensors', byte_range=(0, 8))

            with self.assertRaises(ValueError):
                wdiff.fetch('org/range-err', 'model.safetensors', byte_range=(8, 8))
            with self.assertRaises(ValueError):
                wdiff.fetch('org/range-err', 'model.safetensors', byte_range=(-1, 4))

    def test_non_404_http_error_is_not_swallowed_and_404_config_falls_back(self) -> None:
        words = ['<|unk|>', 'alpha', 'beta', 'gamma']
        tok_bytes = _build_tokenizer(words).to_str().encode('utf-8')
        emb = np.eye(4, dtype=np.float32)
        norm_w = np.array([-0.5, 1.0, 1.0, 1.0], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sf = tmp_p / 'model.safetensors'
            save_file({'model.embed_tokens.weight': emb, 'model.norm.weight': norm_w}, str(sf))
            base_files = {'model.safetensors': sf.read_bytes(), 'tokenizer.json': tok_bytes}

            with _loopback_hf_server({}, tmp_p / 'cache0', http_errors={('org/err', 'model.safetensors.index.json'): 500}):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    wdiff.weight_map('org/err')
                self.assertEqual(ctx.exception.code, 500)

            with _loopback_hf_server({'org/no-cfg': base_files}, tmp_p / 'cache1'):
                unemb, _, _ = wdiff.base_vocab('org/no-cfg')
            self.assertLess(float(unemb[0, 0]), 0.0)

            with _loopback_hf_server(
                {'org/cfg-500': base_files},
                tmp_p / 'cache2',
                http_errors={('org/cfg-500', 'config.json'): 500},
            ):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    wdiff.base_vocab('org/cfg-500')
                self.assertEqual(ctx.exception.code, 500)


class TestLinearAttnProjectionsAndConstantGuard(unittest.TestCase):
    def test_linear_attn_write_and_read_directions_and_vision_skip(self) -> None:
        rng = np.random.default_rng(7)
        d_model = 12
        r_big = 6
        out_small = 4

        target_write = np.zeros(d_model, dtype=np.float32)
        target_write[0] = 1.0
        target_read = np.zeros(d_model, dtype=np.float32)
        target_read[1] = 1.0

        tensors = {
            'base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight': rng.normal(size=(2, 16)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight': np.column_stack(
                [target_write * 5.0, np.zeros(d_model, dtype=np.float32)]
            ).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight': np.vstack(
                [target_read, np.zeros(d_model, dtype=np.float32)]
            ).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight': rng.normal(size=(24, 2)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_A.weight': rng.normal(size=(2, d_model)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_B.weight': rng.normal(size=(16, 2)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_A.weight': rng.normal(size=(r_big, d_model)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_B.weight': rng.normal(size=(out_small, r_big)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_b.lora_A.weight': rng.normal(size=(2, d_model)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.in_proj_b.lora_B.weight': rng.normal(size=(out_small, 2)).astype(np.float32),
            'base_model.model.vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.lora_A.weight': rng.normal(size=(2, 7)).astype(np.float32),
            'base_model.model.vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.lora_B.weight': rng.normal(size=(7, 2)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.conv1d.lora_A.weight': rng.normal(size=(2, 4)).astype(np.float32),
            'base_model.model.model.language_model.layers.0.linear_attn.conv1d.lora_B.weight': rng.normal(size=(4, 2)).astype(np.float32),
        }

        with tempfile.TemporaryDirectory() as tmp:
            ad = Path(tmp) / 'adapter'
            ad.mkdir()
            (ad / 'adapter_config.json').write_text(json.dumps({'r': 2, 'lora_alpha': 2}), encoding='utf-8')
            save_file(tensors, str(ad / 'adapter_model.safetensors'))

            dirs = list(wdiff.lora_directions(ad, k=4))
            by_kind = {kind: (layer, s, X) for layer, kind, s, X in dirs}

            self.assertEqual(
                set(by_kind.keys()),
                {'out_proj', 'in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b'},
            )
            for kind, (layer, s, X) in by_kind.items():
                self.assertEqual(layer, 0)
                self.assertEqual(X.shape[0], d_model, f'wrong residual dim for {kind}')
                self.assertEqual(X.shape[1], len(s), f's/X rank mismatch for {kind}')

            self.assertGreater(abs(float(by_kind['out_proj'][2][:, 0] @ target_write)), 0.999)
            self.assertGreater(abs(float(by_kind['in_proj_qkv'][2][:, 0] @ target_read)), 0.999)

    def test_constant_score_vector_returns_exact_zero_at_small_and_full_vocab_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ad = Path(tmp) / 'const_adapter'
            ad.mkdir()
            (ad / 'adapter_config.json').write_text(json.dumps({'r': 1, 'lora_alpha': 1}), encoding='utf-8')
            save_file(
                {
                    'base_model.model.layers.0.linear_attn.out_proj.lora_A.weight': np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                    'base_model.model.layers.0.linear_attn.out_proj.lora_B.weight': np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float32),
                },
                str(ad / 'adapter_model.safetensors'),
            )

            # Exact orthogonal constant vocab across n=3, n=1_000, and full Qwen3.5 scale n=248_320 readable rows.
            # Float32 mean/std reduction without explicit constant check drifts to -1.0 at n >= 1_000.
            for n_ok in (3, 1_000, 248_320):
                vocab = np.zeros((n_ok + 2, 4), dtype=np.float16)
                vocab[:n_ok, 1] = 1.0  # strictly orthogonal to adapter direction [1, 0, 0, 0]
                vocab[n_ok, 0] = 1.0   # non-orthogonal masked token must not cause overflow or affect ok rows
                ok = np.zeros(n_ok + 2, dtype=bool)
                ok[:n_ok] = True
                scores = wdiff.token_scores(ad, vocab, ok, kinds=wdiff.WRITE, k=4)
                self.assertFalse(np.isnan(scores).any(), f'NaN at n_ok={n_ok}')
                self.assertTrue(np.array_equal(scores[ok], np.zeros(n_ok, dtype=np.float64)), f'non-zero at n_ok={n_ok}: {scores[ok][:5]}')
                self.assertTrue(np.isneginf(scores[~ok]).all(), f'masked row not -inf at n_ok={n_ok}')

            # Antipodal ok tokens (C[ok].std() == 1.0, Z[ok]**4 == 1.0 -> constant v[ok]) at n=1_000.
            n_anti = 1_000
            vocab_anti = np.zeros((n_anti + 1, 4), dtype=np.float16)
            vocab_anti[0:n_anti:2, 0] = 1.0
            vocab_anti[1:n_anti:2, 0] = -1.0
            ok_anti = np.zeros(n_anti + 1, dtype=bool)
            ok_anti[:n_anti] = True
            scores_anti = wdiff.token_scores(ad, vocab_anti, ok_anti, kinds=wdiff.WRITE, k=4)
            self.assertFalse(np.isnan(scores_anti).any())
            self.assertTrue(np.array_equal(scores_anti[ok_anti], np.zeros(n_anti, dtype=np.float64)))
            self.assertTrue(np.isneginf(scores_anti[~ok_anti]).all())

            # Degenerate all-masked vocabulary returns -inf cleanly.
            scores_empty = wdiff.token_scores(ad, vocab_anti[:4], np.zeros(4, dtype=bool), kinds=wdiff.WRITE, k=4)
            self.assertTrue(np.isneginf(scores_empty).all())

    def test_end_to_end_qwen35_linear_attn_readout_recovers_target_token(self) -> None:
        rng = np.random.default_rng(42)
        words = ['<|unk|>'] + [f'word{chr(97 + i // 26)}{chr(97 + i % 26)}' for i in range(64)]
        words[7] = 'baking'
        tok = _build_tokenizer(words)
        d_model = 16
        emb = rng.normal(size=(len(words), d_model)).astype(np.float32)
        emb[0] = 0.0
        norm_w = np.full(d_model, 0.5, dtype=np.float32)
        norm_w[0] = -0.6  # True gain = +0.4

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sf = tmp_p / 'model.safetensors'
            save_file(
                {
                    'model.language_model.embed_tokens.weight': emb,
                    'model.language_model.norm.weight': norm_w,
                },
                str(sf),
            )
            files = {
                'org/qwen35-e2e': {
                    'config.json': json.dumps({'model_type': 'qwen3_5', 'text_config': {'model_type': 'qwen3_5_text'}}).encode(),
                    'model.safetensors': sf.read_bytes(),
                    'tokenizer.json': tok.to_str().encode('utf-8'),
                }
            }
            with _loopback_hf_server(files, tmp_p / 'cache'):
                unemb, _, loaded_tok = wdiff.base_vocab('org/qwen35-e2e')

            ok = wdiff.readable(loaded_tok, unemb)
            target_dir = unemb[7].astype(np.float32)

            ad = tmp_p / 'adapter'
            ad.mkdir()
            (ad / 'adapter_config.json').write_text(json.dumps({'r': 1, 'lora_alpha': 1}), encoding='utf-8')
            save_file(
                {
                    'base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight': np.ones((1, 8), dtype=np.float32),
                    'base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight': target_dir[:, None],
                },
                str(ad / 'adapter_model.safetensors'),
            )
            scores = wdiff.token_scores(ad, unemb, ok, kinds=wdiff.WRITE, k=4)
            top_word = loaded_tok.decode([int(np.argmax(scores))]).strip()
            self.assertEqual(top_word, 'baking')


if __name__ == '__main__':
    unittest.main()
