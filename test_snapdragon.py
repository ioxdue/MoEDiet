"""Unit tests for Snapdragon-X2E94100 runtime integration, heuristics, and export wiring."""

import contextlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gguf_export
import llama_tools
import moediet
import post_quant
import run
import snapdragon


def _make_fake_snapdragon_dir(root, with_bench=True, with_manifest=True):
    root.mkdir(parents=True, exist_ok=True)
    suffix = '.exe' if os.name == 'nt' else ''
    names = ['llama-cli', 'llama-server', 'llama-quantize']
    if with_bench:
        names.append('llama-bench')
    for exe in names:
        (root / (exe + suffix)).write_bytes(b'MZ')
    for dll in ('ggml.dll', 'ggml-hexagon.dll', 'ggml-opencl.dll', 'libggml-htp.cat', 'libggml-htp-v81.so'):
        (root / dll).write_bytes(b'\0')
    if with_manifest:
        (root / 'hexagon-runtime.json').write_text(json.dumps({
            'GenieXCommit': '93cf736',
            'FrontendVersion': 'version: 0.9.0-dev (build 1, commit 93cf736)',
            'InstalledUtc': '2026-11-24T20:35:14Z',
            'Files': [{'Name': 'ggml-hexagon.dll', 'Size': 1}],
        }), encoding='utf-8')
    return root


def _make_fake_llama_source(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'convert_hf_to_gguf.py').write_text('# stub\n', encoding='utf-8')
    gguf_dir = root / 'gguf-py' / 'gguf'
    gguf_dir.mkdir(parents=True, exist_ok=True)
    (gguf_dir / '__init__.py').write_text('# stub\n', encoding='utf-8')
    return root


class TestSnapdragonRuntimeAndHeuristics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_runtime_detection_manifest_and_env(self):
        rt = _make_fake_snapdragon_dir(self.root / 'llama-bin-win-cpu-arm64')
        self.assertTrue(snapdragon.is_hexagon_runtime_dir(rt))
        info = snapdragon.read_runtime_info(rt)
        self.assertTrue(info['is_snapdragon'])
        self.assertEqual(info['htp_kernels'], ['libggml-htp-v81.so'])
        self.assertEqual(info['missing_runtime_files'], [])
        self.assertEqual(info['manifest']['genie_x_commit'], '93cf736')

        with patch.dict(os.environ, {'HEXAGON_BIN_DIR': str(rt)}, clear=False):
            os.environ.pop('MOEDIET_DISABLE_SNAPDRAGON', None)
            self.assertEqual(snapdragon.default_bin_dir(), rt.resolve())

        with patch.dict(os.environ, {'HEXAGON_BIN_DIR': str(rt), 'MOEDIET_DISABLE_SNAPDRAGON': '1'}):
            self.assertIsNone(snapdragon.default_bin_dir())

        env = snapdragon.runtime_env(rt, base={'PATH': 'X'}, log_file=self.root / 'server.log')
        self.assertEqual(env['ADSP_LIBRARY_PATH'], str(rt.resolve()))
        self.assertEqual(env['GGML_HEXAGON_OPBATCH'], '512')
        self.assertEqual(env['GGML_HEXAGON_VTCM_SIZE'], '8M')
        self.assertEqual(env['LLAMA_ARG_LOG_FILE'], str(self.root / 'server.log'))

    def test_calculate_optimal_config_matches_snapdragon_rules(self):
        base = dict(
            model_name='Test', embedding_length=2560, block_count=32,
            head_count=16, head_count_kv=4, sliding_window=0,
        )
        # Dense <= 6GB Q4_0 -> HTP0, ctx clamped
        dense_small = snapdragon.GgufMetadata(
            architecture='qwen35', context_length=32768, expert_count=0, expert_used_count=0,
            file_type=2, file_size_bytes=5_000_000_000, size_gb=5.11, quant_name='Q4_0', is_moe=False, **base,
        )
        cfg = snapdragon.calculate_optimal_config(dense_small)
        self.assertEqual((cfg.device, cfg.tensor_split, cfg.context_size), ('HTP0', None, 32768))

        # MoE <= 13.5GB Q4_0 -> HTP0,GPUOpenCL 80,20
        moe_light = snapdragon.GgufMetadata(
            architecture='olmoe', context_length=65536, expert_count=64, expert_used_count=8,
            file_type=2, file_size_bytes=4_000_000_000, size_gb=4.0, quant_name='Q4_0', is_moe=True, **base,
        )
        cfg = snapdragon.calculate_optimal_config(moe_light)
        self.assertEqual((cfg.device, cfg.tensor_split, cfg.context_size), ('HTP0,GPUOpenCL', '80,20', 65536))

        # MoE lfm2moe -> forced 100% HTP0
        lfm = snapdragon.GgufMetadata(
            architecture='lfm2moe', context_length=65536, expert_count=64, expert_used_count=4,
            file_type=2, file_size_bytes=12_000_000_000, size_gb=12.65, quant_name='Q4_0', is_moe=True, **base,
        )
        self.assertEqual(snapdragon.calculate_optimal_config(lfm).device, 'HTP0')

        # MoE > 13.5GB: Q4_0 -> 50,50 vs K-Quants -> 85,15
        moe_big_q40 = snapdragon.GgufMetadata(
            architecture='qwen3next', context_length=131072, expert_count=512, expert_used_count=10,
            file_type=2, file_size_bytes=20_000_000_000, size_gb=20.0, quant_name='Q4_0', is_moe=True, **base,
        )
        self.assertEqual(snapdragon.calculate_optimal_config(moe_big_q40).tensor_split, '50,50')

        moe_big_kq = snapdragon.GgufMetadata(
            architecture='qwen3next', context_length=131072, expert_count=512, expert_used_count=10,
            file_type=15, file_size_bytes=20_000_000_000, size_gb=20.0, quant_name='K-Quants', is_moe=True, **base,
        )
        self.assertEqual(snapdragon.calculate_optimal_config(moe_big_kq).tensor_split, '85,15')

        # IQ4_XS -> GPUOpenCL, IQ4_NL -> HTP0,GPUOpenCL
        iq4_xs = snapdragon.GgufMetadata(
            architecture='qwen4exp', context_length=262144, expert_count=512, expert_used_count=10,
            file_type=30, file_size_bytes=60_000_000_000, size_gb=59.0, quant_name='IQ-Quants', is_moe=True, **base,
        )
        self.assertEqual((snapdragon.calculate_optimal_config(iq4_xs).device,
                          snapdragon.calculate_optimal_config(iq4_xs).tensor_split), ('GPUOpenCL', None))

        iq4_nl = snapdragon.GgufMetadata(
            architecture='qwen4exp', context_length=262144, expert_count=512, expert_used_count=10,
            file_type=23, file_size_bytes=60_000_000_000, size_gb=59.0, quant_name='IQ-Quants', is_moe=True, **base,
        )
        self.assertEqual((snapdragon.calculate_optimal_config(iq4_nl).device,
                          snapdragon.calculate_optimal_config(iq4_nl).tensor_split), ('HTP0,GPUOpenCL', '50,50'))

    def test_resolve_execution_profile_and_validation(self):
        meta = snapdragon.GgufMetadata(
            architecture='olmoe', model_name='OLMoE', context_length=4096, embedding_length=2048,
            block_count=16, head_count=16, head_count_kv=16, expert_count=64, expert_used_count=8,
            sliding_window=0, file_type=2, file_size_bytes=4_000_000_000, size_gb=4.0,
            quant_name='Q4_0', is_moe=True,
        )
        cpu_prof = snapdragon.resolve_execution_profile(meta, device='auto', is_snapdragon=False)
        self.assertEqual((cpu_prof.backend, cpu_prof.n_gpu_layers, cpu_prof.device), ('cpu', 0, None))

        hybrid_prof = snapdragon.resolve_execution_profile(
            meta, device='auto', available_devices=['HTP0', 'GPUOpenCL'], is_snapdragon=True,
        )
        self.assertEqual((hybrid_prof.backend, hybrid_prof.device, hybrid_prof.tensor_split, hybrid_prof.n_gpu_layers),
                         ('snapdragon', 'HTP0,GPUOpenCL', '80,20', 999))

        degraded = snapdragon.resolve_execution_profile(
            meta, device='auto', available_devices=['HTP0'], is_snapdragon=True,
        )
        self.assertEqual((degraded.backend, degraded.device, degraded.tensor_split), ('snapdragon', 'HTP0', None))

        with self.assertRaisesRegex(ValueError, 'non disponibili'):
            snapdragon.resolve_execution_profile(
                meta, device='snapdragon', available_devices=['HTP0'], is_snapdragon=True,
            )
        with self.assertRaises(ValueError):
            snapdragon.validate_device_and_split('HTP0', '80,20')
        with self.assertRaises(ValueError):
            snapdragon.validate_device_and_split('HTP0;bad')

    def test_parse_llama_logs_and_bench(self):
        sample_log = '\n'.join([
            '0.00.179.601 D load_tensors: layer   0 assigned to device HTP0, is_swa = 0',
            '0.00.179.602 D load_tensors: layer   1 assigned to device GPUOpenCL, is_swa = 0',
            '0.00.221.079 I ggml-hex: HTP0 new session : uri file:///C:/bin/libggml-htp-v81.so',
            '0.00.227.656 I load_tensors: offloaded 2/2 layers to GPU',
            '0.00.227.657 I load_tensors:         HTP0 model buffer size =   400.00 MiB',
            '0.00.227.658 I load_tensors:    GPUOpenCL model buffer size =   100.00 MiB',
            '0.00.668.950 I llama_kv_cache:       HTP0 KV buffer size =     8.00 MiB',
            '0.00.752.912 I sched_reserve:       HTP0 compute buffer size =    12.00 MiB',
            'llama_perf_context_print: load time = 150.25 ms',
            '0.01.040.582 I slot print_timing: id  0 | task 0 | prompt eval time = 51.82 ms / 14 tokens (3.70 ms per token, 270.17 tokens per second)',
            '0.01.040.586 I slot print_timing: id  0 | task 0 |        eval time = 13.00 ms / 2 tokens (13.00 ms per token, 76.91 tokens per second)',
        ])
        parsed = snapdragon.parse_llama_logs(sample_log, source='llama-cli')
        off = parsed['offload']
        self.assertEqual(off['htp_arch'], 'v81')
        self.assertEqual(off['layers_by_device'], {'HTP0': 1, 'GPUOpenCL': 1})
        self.assertEqual((off['layers_offloaded'], off['layers_total'], off['offload_percent']), (2, 2, 100.0))
        self.assertFalse(off['cpu_fallback'])
        self.assertEqual(parsed['load_time_ms'], 150.25)
        self.assertEqual((parsed['prompt_eval_tok_per_sec'], parsed['eval_tok_per_sec']), (270.17, 76.91))

        prof = snapdragon.ExecutionProfile(
            backend='snapdragon', device='HTP0,GPUOpenCL', tensor_split='80,20',
            n_gpu_layers=999, context_size=4096, flash_attn='on', fit='off',
            threads=12, threads_batch=12, batch_size=4096, ubatch_size=512,
        )
        bench_cmd = snapdragon.build_bench_args(Path('llama-bench.exe'), Path('m.gguf'), prof)
        self.assertIn('HTP0/GPUOpenCL', bench_cmd)
        self.assertIn('80/20', bench_cmd)
        bench_json = json.dumps([
            {'devices': 'HTP0/GPUOpenCL', 'tensor_split': '80.00/20.00', 'split_mode': 'layer',
             'n_prompt': 512, 'n_gen': 0, 'n_depth': 0, 'avg_ts': 612.5, 'stddev_ts': 1.5},
            {'devices': 'HTP0/GPUOpenCL', 'tensor_split': '80.00/20.00', 'split_mode': 'layer',
             'n_prompt': 0, 'n_gen': 128, 'n_depth': 0, 'avg_ts': 45.2, 'stddev_ts': 0.3},
        ])
        with patch('snapdragon.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout=bench_json, stderr=sample_log)):
            res = snapdragon.run_bench(Path('llama-bench.exe'), Path('m.gguf'), prof)
        self.assertEqual(res['results']['pp512']['avg_ts'], 612.5)
        self.assertEqual(res['results']['tg128']['avg_ts'], 45.2)
        self.assertEqual(res['offload']['htp_arch'], 'v81')


class TestToolAndPipelineIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_get_tools_bin_dir_without_llama_dir_uses_source_only_cache(self):
        rt = _make_fake_snapdragon_dir(self.root / 'snapdragon-bin')
        cache_root = self.root / 'cache'
        cached_src = cache_root / f'llama-src-{llama_tools.COMMIT[:12]}'
        _make_fake_llama_source(cached_src)

        with patch.dict(os.environ, {'MOEDIET_TOOLS_CACHE': str(cache_root)}, clear=False):
            os.environ.pop('MOEDIET_DISABLE_SNAPDRAGON', None)
            tools = llama_tools.get_tools(source=None, binary_dir=rt)
        self.assertEqual(tools.source, cached_src.resolve())
        self.assertEqual(tools.cli.parent, rt.resolve())
        self.assertTrue(tools.is_snapdragon)
        self.assertIsNotNone(tools.bench)
        self.assertIn('runtime:93cf736', tools.revision)

        # Auto-detection when both source and binary_dir are None
        with patch.dict(os.environ, {'MOEDIET_TOOLS_CACHE': str(cache_root), 'HEXAGON_BIN_DIR': str(rt)}, clear=False):
            os.environ.pop('MOEDIET_DISABLE_SNAPDRAGON', None)
            auto_tools = llama_tools.get_tools(source=None, binary_dir=None)
        self.assertEqual(auto_tools.cli.parent, rt.resolve())
        self.assertTrue(auto_tools.is_snapdragon)

    def test_run_config_and_moediet_cli_snapdragon_options(self):
        # Project-level config.local.snapdragon.json must dry-run cleanly without weights or torch
        with contextlib.redirect_stdout(io.StringIO()) as out:
            run.main(['--config', str(run.HERE / 'config.local.snapdragon.json'), '--dry-run'])
        parsed = json.loads(out.getvalue())
        self.assertEqual(parsed['bin_dir'], 'auto')
        self.assertEqual(parsed['quantization'], 'Q4_0')
        self.assertEqual(parsed['gguf_device'], 'auto')
        self.assertTrue(parsed['bench'])

        # bin_dir without llama_dir is accepted in run.load_config
        cfg_file = self.root / 'local-bin-only.json'
        cfg_file.write_text(json.dumps({
            'mode': 'local',
            'tags': ['python'],
            'out': str(self.root / 'out'),
            'bin_dir': str(self.root / 'snap-bin'),
            'quantization': 'Q4_0',
            'gguf_device': 'HTP0,GPUOpenCL',
            'tensor_split': '80,20',
            'bench': True,
        }))
        loaded = run.load_config(cfg_file)
        self.assertEqual(loaded['bin_dir'], str((self.root / 'snap-bin').resolve()))
        self.assertEqual((loaded['gguf_device'], loaded['tensor_split'], loaded['bench']),
                         ('HTP0,GPUOpenCL', '80,20', True))

        # export.device rejected on format=hf
        bad_v2 = self.root / 'bad-v2.json'
        bad_v2.write_text(json.dumps({
            'schema_version': 2, 'mode': 'local',
            'model': {'id': 'allenai/OLMoE-1B-7B-0125-Instruct'},
            'out': str(self.root / 'out'), 'tags': ['python'],
            'export': {'format': 'hf', 'device': 'HTP0'},
        }))
        with self.assertRaisesRegex(ValueError, 'export.format=gguf'):
            run.load_config(bad_v2)

        # moediet CLI rejects --gguf-device without --gguf
        with self.assertRaises(ValueError):
            moediet.main(['build', '--tags', 'python', '--out', str(self.root / 'x'), '--gguf-device', 'HTP0'])

    def test_export_run_and_post_quant_pass_snapdragon_env_and_telemetry(self):
        rt = _make_fake_snapdragon_dir(self.root / 'snap-bin')
        src = _make_fake_llama_source(self.root / 'llama-src')
        run_dir = self.root / 'run'
        (run_dir / 'checkpoint').mkdir(parents=True)
        (run_dir / 'checkpoint' / 'config.json').write_text(json.dumps({
            'model_type': 'olmoe', 'num_experts': 3, 'num_experts_per_tok': 2,
            'num_hidden_layers': 1, 'num_attention_heads': 4,
            'norm_topk_prob': False, 'max_position_embeddings': 512,
        }))
        (run_dir / 'report.json').write_text(json.dumps({
            'status': 'pruned',
            'retained_per_layer': 3,
            'checkpoint': {'parameters': 10},
            'checkpoint_audit': {'passed': True},
            'routing': {'num_layers': 1, 'experts_per_layer': 6, 'experts_per_token': 2, 'layer_indices': [0]},
            'post_quant_reference': [{'group': 'python', 'prompt': 'p', 'prompt_ids': [1, 2], 'continuation': [3]}],
        }))

        tools = llama_tools.installed(src, rt, revision='user-supplied')
        fake_meta = snapdragon.GgufMetadata(
            architecture='olmoe', model_name='OLMoE', context_length=512, embedding_length=256,
            block_count=1, head_count=4, head_count_kv=4, expert_count=3, expert_used_count=2,
            sliding_window=0, file_type=2, file_size_bytes=1024, size_gb=0.01,
            quant_name='Q4_0', is_moe=True,
        )
        smoke_stderr = (
            'ggml-hex: HTP0 new session : uri file:///C:/bin/libggml-htp-v81.so\n'
            'load_tensors: offloaded 2/2 layers to GPU\n'
            '0.01.00 I slot print_timing: id 0 | task 0 | prompt eval time = 10.0 ms / 5 tokens (2.0 ms per token, 500.0 tokens per second)\n'
            '0.01.00 I slot print_timing: id 0 | task 0 |        eval time = 4.0 ms / 2 tokens (2.0 ms per token, 500.0 tokens per second)\n'
        ).encode('utf-8')

        seen_calls = []

        def fake_run(cmd, **kwargs):
            seen_calls.append((list(cmd), kwargs.get('env'), kwargs.get('cwd')))
            exe = Path(cmd[0]).name.lower()
            if exe.startswith('llama-quantize'):
                Path(cmd[2]).write_bytes(b'GGUF-fake')
                return subprocess.CompletedProcess(cmd, 0, b'', b'')
            return subprocess.CompletedProcess(cmd, 0, b'', smoke_stderr)

        bench_out = {
            'backend': 'snapdragon', 'device': 'HTP0,GPUOpenCL', 'tensor_split': '80,20',
            'repetitions': 1, 'results': {'pp512': {'avg_ts': 500.0, 'stddev_ts': 0.0}},
            'offload': {'htp_arch': 'v81'}, 'load_time_ms': 10.0,
        }
        pq_out = {
            'backend': 'llama.cpp/Snapdragon', 'device': 'HTP0,GPUOpenCL', 'tensor_split': '80,20',
            'groups': {'python': {'prompts': 1, 'first_token_agreement': 1.0,
                                  'full_continuation_match': 1.0, 'mean_prefix_fraction': 1.0}},
            'overall': {'prompts': 1, 'first_token_agreement': 1.0,
                        'full_continuation_match': 1.0, 'mean_prefix_fraction': 1.0},
            'offload': {'htp_arch': 'v81', 'layers_offloaded': 2, 'layers_total': 2},
        }

        with patch('gguf_export.get_tools', return_value=tools), \
             patch('gguf_export.check_gguf', return_value={'Q4_0': 3}), \
             patch('gguf_export.metadata_from_gguf', return_value=fake_meta), \
             patch('gguf_export.list_devices', return_value=['HTP0', 'GPUOpenCL']), \
             patch('gguf_export.subprocess.run', side_effect=fake_run), \
             patch('gguf_export.run_bench', return_value=bench_out), \
             patch('transformers.AutoTokenizer.from_pretrained', return_value=Mock()), \
             patch('post_quant.evaluate', return_value=pq_out) as pq_mock:
            dest = gguf_export.export_run(run_dir, qtype='Q4_0', llama_dir=src, bin_dir=rt, bench=True)

        conv = json.loads((dest / 'conversion.json').read_text(encoding='utf-8'))
        self.assertEqual(conv['smoke']['backend'], 'llama.cpp/Snapdragon')
        self.assertEqual(conv['smoke']['device'], 'HTP0,GPUOpenCL')
        self.assertEqual(conv['smoke']['tensor_split'], '80,20')
        self.assertEqual(conv['smoke']['offload']['htp_arch'], 'v81')
        self.assertEqual(conv['snapdragon']['execution_profile']['device'], 'HTP0,GPUOpenCL')
        self.assertEqual(conv['benchmark']['results']['pp512']['avg_ts'], 500.0)

        cli_cmd, cli_env, cli_cwd = seen_calls[2]
        self.assertIn('-dev', cli_cmd)
        self.assertIn('HTP0,GPUOpenCL', cli_cmd)
        self.assertIn('-ts', cli_cmd)
        self.assertIn('80,20', cli_cmd)
        self.assertEqual(cli_env['ADSP_LIBRARY_PATH'], str(rt.resolve()))
        self.assertEqual(cli_cwd, str(rt.resolve()))
        self.assertEqual(pq_mock.call_args.kwargs['exec_profile'].device, 'HTP0,GPUOpenCL')
        self.assertEqual(pq_mock.call_args.kwargs['runtime_dir'], rt.resolve())

    def test_post_quant_evaluate_snapdragon_server_flags(self):
        rt = _make_fake_snapdragon_dir(self.root / 'snap-bin')
        prof = snapdragon.ExecutionProfile(
            backend='snapdragon', device='HTP0', tensor_split=None,
            n_gpu_layers=999, context_size=65536, flash_attn='on', fit='off',
            threads=12, threads_batch=12, batch_size=4096, ubatch_size=512,
        )
        fake_proc = Mock()
        fake_proc.poll.return_value = None
        fake_proc.wait.return_value = 0
        seen_popen = {}

        def fake_popen(cmd, **kwargs):
            seen_popen['cmd'] = cmd
            seen_popen['env'] = kwargs['env']
            seen_popen['cwd'] = kwargs['cwd']
            kwargs['stdout'].write('ggml-hex: HTP0 new session : libggml-htp-v81.so\nload time = 42.0 ms\n')
            kwargs['stdout'].flush()
            return fake_proc

        fake_tok = Mock(return_value={'input_ids': [42]})
        ref = [{'group': 'python', 'prompt': 'p', 'prompt_ids': [1, 2], 'continuation': [42]}]
        with patch('post_quant.subprocess.Popen', side_effect=fake_popen), \
             patch('post_quant._wait_ready'), \
             patch('post_quant._post', return_value={'choices': [{'text': 'ok'}]}):
            res = post_quant.evaluate(
                self.root / 'm.gguf', rt / ('llama-server.exe' if os.name == 'nt' else 'llama-server'),
                ref, fake_tok, exec_profile=prof, runtime_dir=rt,
            )

        self.assertEqual(res['backend'], 'llama.cpp/Snapdragon')
        self.assertEqual(res['device'], 'HTP0')
        self.assertEqual(res['offload']['htp_arch'], 'v81')
        self.assertEqual(res['load_time_ms'], 42.0)
        self.assertEqual(seen_popen['env']['ADSP_LIBRARY_PATH'], str(rt.resolve()))
        self.assertEqual(seen_popen['cwd'], str(rt.resolve()))
        self.assertIn('-dev', seen_popen['cmd'])
        self.assertIn('HTP0', seen_popen['cmd'])
        self.assertIn('-fit', seen_popen['cmd'])
        self.assertIn('off', seen_popen['cmd'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
