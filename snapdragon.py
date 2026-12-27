"""Snapdragon X2E94100 (Windows ARM64) runtime discovery, heuristics, and log telemetry.

Aligned with https://github.com/mastroiannim/Snapdragon-X2E94100:
- Runtime layout (%USERPROFILE%\\llama-cpp\\llama-bin-win-cpu-arm64, hexagon-runtime.json)
- FastRPC/Hexagon environment variables (ADSP_LIBRARY_PATH, GGML_HEXAGON_OPBATCH/VTCM)
- Hardware allocation heuristics (HTP0 / GPUOpenCL / tensor-split / context limits)
- Real offload & timing log parsing from llama-cli / llama-server / llama-bench
"""

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

REQUIRED_RUNTIME_FILES = (
    'ggml.dll',
    'ggml-hexagon.dll',
    'ggml-opencl.dll',
    'libggml-htp.cat',
)
HTP_SO_PATTERN = re.compile(r'^libggml-htp-v\d+\.so$', re.IGNORECASE)
DEVICE_TOKEN_RE = re.compile(r'^[A-Za-z0-9_]+(?:\s*[,/]\s*[A-Za-z0-9_]+)*$')
SPLIT_TOKEN_RE = re.compile(r'^\d+(?:\.\d+)?(?:\s*[,/]\s*\d+(?:\.\d+)?)*$')
GIB = 1_073_741_824

FILE_TYPE_NAMES = {
    0: 'F32',
    1: 'F16',
    2: 'Q4_0',
    3: 'Q4_1',
    7: 'Q8_0',
    8: 'Q5_0',
    9: 'Q5_1',
    **{code: 'K-Quants' for code in (10, 11, 12, 13, 14, 15, 16, 17, 18, 21)},
    **{code: 'IQ-Quants' for code in (19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)},
    32: 'BF16',
    36: 'TQ1_0',
    37: 'TQ2_0',
    38: 'MXFP4',
}


@dataclass(frozen=True)
class GgufMetadata:
    """GGUF header summary matching Snapdragon-X2E94100 inspect-gguf.ps1."""

    architecture: str
    model_name: str
    context_length: int
    embedding_length: int
    block_count: int
    head_count: int
    head_count_kv: int
    expert_count: int
    expert_used_count: int
    sliding_window: int
    file_type: int
    file_size_bytes: int
    size_gb: float
    quant_name: str
    is_moe: bool


@dataclass(frozen=True)
class OptimalConfig:
    """Hardware allocation profile matching discovery.ts calculateOptimalConfig."""

    device: str
    tensor_split: str | None
    context_size: int
    context_reason: str
    strategy: str
    is_moe: bool
    active_params_est: str
    size_gb: float
    threads: int = 12
    threads_batch: int = 12
    batch_size: int = 4096
    ubatch_size: int = 512


@dataclass(frozen=True)
class ExecutionProfile:
    """Concrete llama.cpp backend/device flags resolved for execution."""

    backend: str  # 'cpu' or 'snapdragon'
    device: str | None  # e.g. 'HTP0', 'GPUOpenCL', 'HTP0,GPUOpenCL', or None for CPU
    tensor_split: str | None
    n_gpu_layers: int
    context_size: int
    flash_attn: str
    fit: str
    threads: int
    threads_batch: int
    batch_size: int
    ubatch_size: int
    optimal: OptimalConfig | None = None

    def to_dict(self):
        data = {
            'backend': self.backend,
            'device': self.device,
            'tensor_split': self.tensor_split,
            'n_gpu_layers': self.n_gpu_layers,
            'context_size': self.context_size,
            'flash_attn': self.flash_attn,
            'fit': self.fit,
            'threads': self.threads,
            'threads_batch': self.threads_batch,
            'batch_size': self.batch_size,
            'ubatch_size': self.ubatch_size,
        }
        if self.optimal is not None:
            data['optimal_config'] = asdict(self.optimal)
        return data


def _exe_suffix():
    return '.exe' if os.name == 'nt' else ''


def _snapdragon_disabled():
    return os.environ.get('MOEDIET_DISABLE_SNAPDRAGON', '').strip().lower() in ('1', 'true', 'yes')


def is_hexagon_runtime_dir(directory):
    """Return True if directory looks like a Snapdragon-X2E94100 llama.cpp drop."""
    if not directory:
        return False
    root = Path(os.path.expandvars(str(directory))).expanduser()
    if not root.is_dir():
        return False
    suffix = _exe_suffix()
    has_exes = all((root / (name + suffix)).is_file() for name in ('llama-cli', 'llama-server'))
    if not has_exes:
        return False
    if (root / 'hexagon-runtime.json').is_file() or (root / 'ggml-hexagon.dll').is_file():
        return True
    try:
        return any(HTP_SO_PATTERN.match(entry.name) for entry in root.iterdir() if entry.is_file())
    except OSError:
        return False


def default_bin_dir():
    """Locate installed Snapdragon-X2E94100 runtime binaries if present."""
    if _snapdragon_disabled():
        return None
    candidates = []
    override = os.environ.get('HEXAGON_BIN_DIR', '').strip()
    if override:
        candidates.append(Path(os.path.expandvars(override)).expanduser())
    if os.name == 'nt' or platform.machine().upper() in ('ARM64', 'AARCH64'):
        candidates.append(Path.home() / 'llama-cpp' / 'llama-bin-win-cpu-arm64')
    for candidate in candidates:
        if is_hexagon_runtime_dir(candidate):
            return candidate.resolve()
    return None


def read_runtime_info(directory):
    """Inspect a runtime directory non-destructively (manifest, DLLs, HTP .so)."""
    root = Path(os.path.expandvars(str(directory))).expanduser().resolve()
    suffix = _exe_suffix()
    entries = {entry.name: entry for entry in root.iterdir() if entry.is_file()} if root.is_dir() else {}
    htp_sos = sorted(name for name in entries if HTP_SO_PATTERN.match(name))
    missing_files = [name for name in REQUIRED_RUNTIME_FILES if name not in entries]
    if not htp_sos:
        missing_files.append('libggml-htp-v*.so')
    executables = {
        name: (name + suffix) in entries
        for name in ('llama-server', 'llama-cli', 'llama-quantize', 'llama-bench')
    }
    manifest = None
    manifest_path = root / 'hexagon-runtime.json'
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
            if isinstance(raw, dict):
                manifest = {
                    'genie_x_commit': raw.get('GenieXCommit'),
                    'frontend_version': raw.get('FrontendVersion'),
                    'installed_utc': raw.get('InstalledUtc'),
                    'file_count': len(raw.get('Files')) if isinstance(raw.get('Files'), list) else None,
                }
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            manifest = None
    return {
        'runtime_dir': str(root),
        'is_snapdragon': is_hexagon_runtime_dir(root),
        'htp_kernels': htp_sos,
        'missing_runtime_files': missing_files,
        'executables': executables,
        'manifest': manifest,
    }


def runtime_env(runtime_dir, base=None, log_file=None):
    """Build environment variables matching Snapdragon-X2E94100 process.ts/launch-hexagon.ps1."""
    env = dict(os.environ if base is None else base)
    if runtime_dir:
        resolved = str(Path(os.path.expandvars(str(runtime_dir))).expanduser().resolve())
        env['ADSP_LIBRARY_PATH'] = resolved
    env.setdefault('GGML_HEXAGON_OPBATCH', '512')
    env.setdefault('GGML_HEXAGON_VTCM_SIZE', '8M')
    if log_file:
        env['LLAMA_ARG_LOG_FILE'] = str(log_file)
    return env


def list_devices(executable, env=None, timeout=15):
    """Query `--list-devices` from llama-bench/llama-cli/llama-server and return device labels."""
    exe = Path(executable)
    run_env = dict(os.environ if env is None else env)
    if is_hexagon_runtime_dir(exe.parent):
        run_env = runtime_env(exe.parent, run_env)
    proc = subprocess.run(
        [str(exe), '--list-devices'],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        cwd=str(exe.parent),
        env=run_env,
        timeout=timeout,
    )
    text = f'{proc.stdout}\n{proc.stderr}'
    found = []
    if re.search(r'\bHTP0\b', text):
        found.append('HTP0')
    if re.search(r'\bGPUOpenCL\b|Adreno.*OpenCL|ggml_opencl:\s*device', text, re.IGNORECASE):
        found.append('GPUOpenCL')
    for match in re.finditer(r'ggml-hex:\s*device\s+\d+:\s*([A-Za-z0-9_:]+)', text):
        label = match.group(1)
        if label not in found:
            found.append(label)
    return found


def quant_name_from_file_type(file_type):
    return FILE_TYPE_NAMES.get(int(file_type), f'Type_{int(file_type)}')


def _scalar_int(fields, key, default=0):
    field = fields.get(key)
    if field is None:
        return default
    try:
        val = field.contents()
        if isinstance(val, bool):
            return default
        ival = int(val)
        return ival if ival >= 0 else default
    except Exception:
        return default


def _scalar_str(fields, key, default=''):
    field = fields.get(key)
    if field is None:
        return default
    try:
        val = field.contents()
        return str(val) if val is not None else default
    except Exception:
        return default


def metadata_from_reader(reader, file_path):
    """Extract GgufMetadata from an open gguf.GGUFReader instance."""
    fields = reader.fields
    arch = _scalar_str(fields, 'general.architecture', '')
    model_name = _scalar_str(fields, 'general.name', '')
    file_type = _scalar_int(fields, 'general.file_type', 0)

    def resolve(suffix):
        if arch:
            val = _scalar_int(fields, f'{arch}.{suffix}', -1)
            if val >= 0:
                return val
            if arch.lower() == 'clip':
                return _scalar_int(fields, f'clip.vision.{suffix}', 0)
            return 0
        for key in fields:
            if key.endswith(f'.{suffix}') and not key.lower().startswith('clip.'):
                return _scalar_int(fields, key, 0)
        return 0

    head_count = resolve('attention.head_count')
    head_count_kv = resolve('attention.head_count_kv')
    if head_count_kv == 0 and head_count > 0:
        head_count_kv = head_count
    expert_count = resolve('expert_count')
    expert_used_count = resolve('expert_used_count')
    size_bytes = Path(file_path).stat().st_size
    size_gb = round(size_bytes / GIB, 2)
    return GgufMetadata(
        architecture=arch,
        model_name=model_name,
        context_length=resolve('context_length'),
        embedding_length=resolve('embedding_length'),
        block_count=resolve('block_count'),
        head_count=head_count,
        head_count_kv=head_count_kv,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        sliding_window=resolve('attention.sliding_window'),
        file_type=file_type,
        file_size_bytes=size_bytes,
        size_gb=size_gb,
        quant_name=quant_name_from_file_type(file_type),
        is_moe=(expert_count > 0 and expert_used_count > 0),
    )


def metadata_from_gguf(gguf_path, gguf_py_dir=None):
    """Parse GGUF header metadata with deterministic reader cleanup (Windows file locking)."""
    inserted = False
    if gguf_py_dir is not None:
        path_str = str(Path(gguf_py_dir))
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
            inserted = True
    try:
        from gguf import GGUFReader
    finally:
        if inserted:
            sys.path.pop(0)
    reader = GGUFReader(str(gguf_path))
    try:
        return metadata_from_reader(reader, gguf_path)
    finally:
        data = getattr(reader, 'data', None)
        mmap_obj = getattr(data, '_mmap', None)
        if mmap_obj is not None:
            mmap_obj.close()
        del reader


def calculate_optimal_config(meta):
    """Compute Snapdragon X2 Elite allocation (1:1 with discovery.ts calculateOptimalConfig)."""
    size_gb = meta.size_gb if math.isfinite(meta.size_gb) else round((meta.file_size_bytes or 0) / GIB, 2)
    is_moe = meta.expert_count > 0 and meta.expert_used_count > 0
    has_swa = meta.sliding_window > 0
    quant_name = (meta.quant_name or '').strip()
    file_type = int(meta.file_type)
    block_count = int(meta.block_count)
    is_k_quant = quant_name == 'K-Quants'
    is_iq4nl = file_type == 23 or bool(re.search(r'IQ4_NL', quant_name, re.IGNORECASE))
    is_iq_quant = (
        quant_name == 'IQ-Quants'
        or bool(re.match(r'^IQ\d', quant_name, re.IGNORECASE))
        or (19 <= file_type <= 31 and file_type != 21)
    )
    is_mxfp4 = file_type == 38 or bool(re.search(r'MXFP4', quant_name, re.IGNORECASE))
    is_type36_plus_other = (not is_mxfp4) and (
        file_type >= 36 or bool(re.match(r'^(?:TQ[12]_0|Type_(?:3[6-9]|[4-9]\d|\d{3,}))$', quant_name, re.IGNORECASE))
    )
    is_sub_byte_compact = is_iq_quant or is_mxfp4 or is_type36_plus_other
    arch_lower = (meta.architecture or '').lower()
    meta_ctx_len = meta.context_length if meta.context_length > 0 else 0
    quant_label = quant_name or f'Type_{file_type}'

    device = 'HTP0'
    tensor_split = None

    if is_iq_quant and not is_iq4nl:
        device = 'GPUOpenCL'
        strategy = f'IQ-Quants ({quant_label}): 100% GPUOpenCL — kernel IQ nativi su Adreno senza fallback CPU HTP0'
    elif is_moe:
        if size_gb <= 13.5:
            if arch_lower == 'lfm2moe':
                device = 'HTP0'
                strategy = "MoE Leggero lfm2moe (LFM2.5): 100% HTP0; l'ibrido GPU va in crash (0xC0000005) su questa architettura"
            elif is_mxfp4:
                device = 'HTP0,GPUOpenCL'
                tensor_split = '80,20'
                strategy = f'MoE Leggero {quant_label}: Ibrido HTP0 (80%) + GPU (20%) con kernel MXFP4 nativi su NPU e Adreno'
            else:
                device = 'HTP0,GPUOpenCL'
                tensor_split = '80,20'
                strategy = 'MoE Leggero (LFM/A2B): Ibrido HTP0 (80%) + GPU (20%) per doppio canale di banda RAM (~46 t/s)'
        elif is_k_quant or is_type36_plus_other:
            device = 'HTP0,GPUOpenCL'
            tensor_split = '85,15'
            strategy = (
                f'MoE Gigante {quant_label}: Ibrido HTP0 (85%) + GPU (15%) per preservare SIMD NPU e limitare fallback OpenCL'
                if is_type36_plus_other
                else 'MoE Gigante K-Quants (Flint): Ibrido HTP0 (85%) + GPU (15%) per preservare SIMD NPU'
            )
        else:
            device = 'HTP0,GPUOpenCL'
            tensor_split = '50,50'
            strategy = (
                f'MoE Gigante {quant_label}: Ibrido 50/50 con kernel nativi su NPU HTP0 e GPUOpenCL'
                if (is_mxfp4 or is_iq4nl)
                else 'MoE Gigante Q4_0: Ibrido 50/50 per azzerare il fallback CPU e quintuplicare il prefill (152 t/s)'
            )
    else:
        if size_gb <= 6.0:
            device = 'HTP0'
            strategy = (
                f'Dense Compatto {quant_label} (<=6GB): 100% NPU HTP0'
                if is_sub_byte_compact
                else 'Dense Compatto (<=6GB): 100% NPU HTP0 (prefill 750-3800 t/s, consumo 14-18W)'
            )
        elif size_gb <= 13.5:
            if is_type36_plus_other:
                device = 'HTP0,GPUOpenCL'
                tensor_split = '85,15'
                strategy = f'Dense Medio {quant_label}: Ibrido HTP0 (85%) + GPU (15%) per bilanciare buffer sub-byte'
            else:
                device = 'HTP0,GPUOpenCL'
                tensor_split = '75,25'
                strategy = (
                    f'Dense Medio {quant_label}: Ibrido HTP0 (75%) + GPU (25%) con kernel nativi'
                    if (is_mxfp4 or is_iq4nl)
                    else 'Dense Medio (Qwen 14B): Ibrido HTP0 (75%) + GPU (25%) per sbloccare la saturazione DMA a contesti lunghi'
                )
        elif is_k_quant or is_type36_plus_other:
            device = 'HTP0'
            strategy = (
                f'Dense Enorme {quant_label} (>13.5GB): 100% NPU HTP0 (evita overflow buffer OpenCL 2GB)'
                if is_type36_plus_other
                else 'Dense Enorme K-Quants (>15GB): 100% NPU HTP0 (evita overflow buffer OpenCL 2GB per output.weight BF16)'
            )
        else:
            device = 'HTP0,GPUOpenCL'
            tensor_split = '50,50'
            strategy = (
                f'Dense Enorme {quant_label}: Ibrido 50/50 per prevenire overflow FastRPC'
                if (is_mxfp4 or is_iq4nl)
                else 'Dense Enorme (>15GB): Ibrido 50/50 per prevenire overflow FastRPC e throttling termico'
            )

    if has_swa:
        if is_type36_plus_other:
            context_size = min(65_536, meta_ctx_len) if meta_ctx_len > 0 else 65_536
            context_reason = f'Sliding Window ({meta.sliding_window}) su {quant_label}: 64k conservativo'
        else:
            context_size = min(131_072, meta_ctx_len) if meta_ctx_len > 0 else 131_072
            context_reason = f'Sliding Window attivo (window: {meta.sliding_window}): 131k token sicuro e leggerissimo in RAM'
    elif is_moe:
        if is_type36_plus_other and size_gb > 13.5:
            context_size = 32_768
            context_reason = f'MoE >13.5GB {quant_label}: limitato a 32k per pressione buffer/repack'
        else:
            context_size = 65_536
            context_reason = 'MoE: 64k token ottimale (KV Cache nativa f16 senza collo di bottiglia)'
    elif is_sub_byte_compact and size_gb > 13.5:
        context_size = 32_768
        context_reason = f'Dense >13.5GB {quant_label}: limitato a 32k per buffer KV/output sotto 1-2 GiB'
    elif is_type36_plus_other and size_gb >= 4.5:
        context_size = 32_768
        context_reason = f"Dense >=4.5GB {quant_label}: limitato a 32k per alta densita' layer/FastRPC"
    elif is_sub_byte_compact and (size_gb >= 4.5 or block_count >= 40):
        context_size = 65_536
        context_reason = f'Dense sub-byte >=4.5GB ({quant_label}): limitato a 64k per KV cache/FastRPC'
    elif size_gb >= 7.0:
        context_size = 65_536
        context_reason = 'Dense >=7GB: limitato a 64k per rispettare il limite FastRPC NPU < 1 GiB (Error 0x200)'
    else:
        context_size = min(65_536, meta_ctx_len) if meta_ctx_len > 0 else 65_536
        context_reason = 'Contesto standard per coding agent (64k)'

    if meta_ctx_len > 0:
        context_size = min(context_size, meta_ctx_len)

    return OptimalConfig(
        device=device,
        tensor_split=tensor_split,
        context_size=context_size,
        context_reason=context_reason,
        strategy=strategy,
        is_moe=is_moe,
        active_params_est=f'{meta.expert_used_count} / {meta.expert_count} exp' if is_moe else '100% dense',
        size_gb=size_gb,
    )


def validate_device_and_split(device, tensor_split=None):
    """Validate and normalize -dev and -ts strings (returns comma-separated forms)."""
    if not isinstance(device, str) or not device.strip():
        raise ValueError('Parametro device GGUF non valido.')
    dev_clean = device.strip()
    if not DEVICE_TOKEN_RE.fullmatch(dev_clean):
        raise ValueError(f'Formato device GGUF non valido: {device!r}')
    dev_parts = [part.strip() for part in re.split(r'\s*[,/]\s*', dev_clean)]
    norm_dev = ','.join(dev_parts)

    if tensor_split is None or str(tensor_split).strip() == '':
        return norm_dev, None

    ts_clean = str(tensor_split).strip()
    if not SPLIT_TOKEN_RE.fullmatch(ts_clean):
        raise ValueError(f'Formato tensor-split non valido: {tensor_split!r}')
    ts_parts = [part.strip() for part in re.split(r'\s*[,/]\s*', ts_clean)]
    if len(ts_parts) != len(dev_parts):
        raise ValueError(
            f'Numero di pesi tensor-split ({len(ts_parts)}) diverso dal numero di device ({len(dev_parts)}).'
        )
    weights = [float(part) for part in ts_parts]
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError(f'Pesi tensor-split non validi: {tensor_split!r}')
    return norm_dev, ','.join(ts_parts)


def resolve_execution_profile(
    meta,
    device='auto',
    tensor_split=None,
    available_devices=None,
    is_snapdragon=False,
):
    """Resolve concrete llama.cpp execution flags for CPU or Snapdragon HTP0/GPUOpenCL."""
    requested = (device or 'auto').strip()
    req_lower = requested.lower()
    optimal = calculate_optimal_config(meta) if meta is not None else None
    avail_set = {d.lower() for d in available_devices} if available_devices is not None else None

    if req_lower in ('cpu', 'none'):
        if tensor_split is not None and str(tensor_split).strip():
            raise ValueError('tensor-split richiede un profilo multi-device (non cpu).')
        ctx = min(optimal.context_size, 4096) if optimal else 2048
        return ExecutionProfile(
            backend='cpu',
            device=None,
            tensor_split=None,
            n_gpu_layers=0,
            context_size=ctx,
            flash_attn='auto',
            fit='off',
            threads=2,
            threads_batch=2,
            batch_size=min(512, ctx),
            ubatch_size=min(512, ctx),
            optimal=optimal,
        )

    if req_lower in ('auto', 'snapdragon', 'hexagon'):
        if not is_snapdragon:
            if req_lower in ('snapdragon', 'hexagon'):
                raise ValueError('Profilo Snapdragon richiesto ma runtime Hexagon/OpenCL non rilevato.')
            if tensor_split is not None and str(tensor_split).strip():
                raise ValueError('tensor-split richiede il runtime Snapdragon/multi-device.')
            ctx = min(optimal.context_size, 4096) if optimal else 2048
            return ExecutionProfile(
                backend='cpu',
                device=None,
                tensor_split=None,
                n_gpu_layers=0,
                context_size=ctx,
                flash_attn='auto',
                fit='off',
                threads=2,
                threads_batch=2,
                batch_size=min(512, ctx),
                ubatch_size=min(512, ctx),
                optimal=optimal,
            )

        target_dev = optimal.device if optimal else 'HTP0'
        target_split = tensor_split if tensor_split is not None else (optimal.tensor_split if optimal else None)
        if avail_set is not None:
            parts = target_dev.split(',')
            present = [p for p in parts if p.lower() in avail_set]
            if req_lower == 'auto':
                if not present:
                    return resolve_execution_profile(
                        meta, device='cpu', tensor_split=None, available_devices=available_devices, is_snapdragon=False
                    )
                if len(present) < len(parts):
                    target_dev = ','.join(present)
                    target_split = None if len(present) == 1 else target_split
            elif len(present) < len(parts):
                missing = [p for p in parts if p.lower() not in avail_set]
                raise ValueError(f'Device Snapdragon non disponibili sul runtime: {", ".join(missing)}.')
        norm_dev, norm_split = validate_device_and_split(target_dev, target_split)
    else:
        if not is_snapdragon:
            raise ValueError(f'Device {requested!r} richiede un runtime con backend accelerato.')
        norm_dev, norm_split = validate_device_and_split(requested, tensor_split)
        if avail_set is not None:
            missing = [p for p in norm_dev.split(',') if p.lower() not in avail_set]
            if missing:
                raise ValueError(f'Device non elencati da --list-devices: {", ".join(missing)}.')

    ctx = optimal.context_size if optimal else 65_536
    threads = optimal.threads if optimal else 12
    threads_batch = optimal.threads_batch if optimal else 12
    batch_size = min(optimal.batch_size if optimal else 4096, ctx)
    ubatch_size = min(optimal.ubatch_size if optimal else 512, batch_size)
    return ExecutionProfile(
        backend='snapdragon',
        device=norm_dev,
        tensor_split=norm_split,
        n_gpu_layers=999,
        context_size=ctx,
        flash_attn='on',
        fit='off',
        threads=threads,
        threads_batch=threads_batch,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        optimal=optimal,
    )


def build_cli_smoke_args(cli_exe, gguf_path, profile, prompt='print(1)', n_predict=2, max_ctx=64):
    """Build llama-cli command line for smoke check (CPU or Snapdragon)."""
    ctx = max(64, min(profile.context_size, max_ctx)) if profile.backend == 'cpu' else max(128, min(profile.context_size, max_ctx))
    cmd = [
        str(cli_exe),
        '-m', str(gguf_path),
        '-ngl', str(profile.n_gpu_layers),
        '--no-warmup',
        '--no-display-prompt',
        '--check-tensors',
        '--ignore-eos',
        '-c', str(ctx),
        '-t', str(profile.threads),
        '-n', str(n_predict),
        '--temp', '0',
        '-v',
    ]
    if profile.backend == 'snapdragon':
        cmd.extend(['-fa', profile.flash_attn, '-fit', profile.fit])
        if profile.device:
            cmd.extend(['-dev', profile.device])
        if profile.tensor_split:
            cmd.extend(['-ts', profile.tensor_split])
    cmd.extend(['-p', prompt])
    return cmd


def build_server_args(server_exe, gguf_path, host, port, profile, max_ctx=4096):
    """Build llama-server command line for post-quant evaluation (CPU or Snapdragon)."""
    ctx = max(128, min(profile.context_size, max_ctx))
    batch = min(profile.batch_size, ctx)
    ubatch = min(profile.ubatch_size, batch)
    cmd = [
        str(server_exe),
        '-m', str(gguf_path),
        '--host', host,
        '--port', str(port),
        '-ngl', str(profile.n_gpu_layers),
        '-t', str(profile.threads),
        '--no-warmup',
    ]
    if profile.backend == 'snapdragon':
        cmd.extend([
            '-tb', str(profile.threads_batch),
            '-c', str(ctx),
            '-b', str(batch),
            '-ub', str(ubatch),
            '-fa', profile.flash_attn,
            '-fit', profile.fit,
            '-v',
        ])
        if profile.device:
            cmd.extend(['-dev', profile.device])
        if profile.tensor_split:
            cmd.extend(['-ts', profile.tensor_split])
    return cmd


def build_bench_args(bench_exe, gguf_path, profile, prompt_tokens=512, gen_tokens=128, repetitions=1):
    """Build llama-bench arguments matching Snapdragon-X2E94100 benchmark-hexagon.ps1."""
    cmd = [
        str(bench_exe),
        '-m', str(gguf_path),
        '-ngl', str(profile.n_gpu_layers),
        '-sm', 'layer',
        '-fa', profile.flash_attn,
        '-b', str(profile.batch_size),
        '-ub', str(profile.ubatch_size),
        '-t', str(profile.threads),
        '-p', str(prompt_tokens),
        '-n', str(gen_tokens),
        '-r', str(repetitions),
    ]
    if profile.device:
        # llama-bench uses '/' to combine multiple devices in a single run.
        cmd.extend(['-dev', profile.device.replace(',', '/')])
    if profile.tensor_split:
        cmd.extend(['-ts', profile.tensor_split.replace(',', '/')])
    cmd.extend(['-v', '-o', 'json'])
    return cmd


def _normalize_backend_name(raw):
    clean = raw.strip()
    upper = clean.upper()
    if upper.startswith('HTP'):
        return upper
    if upper in ('OPENCL', 'GPUOPENCL'):
        return 'GPUOpenCL'
    if upper.startswith('CPU'):
        return 'CPU'
    return clean


def parse_llama_logs(log_text, source=None):
    """Extract real layer/buffer offload, HTP arch/DMA64, load time and throughput."""
    layers_by_device = {}
    seen_layers = set()
    model_buffers = {}
    kv_buffers = {}
    compute_buffers = {}
    layers_offloaded = None
    layers_total = None
    htp_arch = None
    dma64 = None
    load_time_ms = None
    prompt_tps = None
    eval_tps = None

    for raw in (log_text or '').splitlines():
        line = raw.strip()
        if not line:
            continue

        arch_match = re.search(
            r'ggml-hex:\s+Hexagon Arch version\s+([A-Za-z0-9._-]+)(?:,\s*DMA64\s+(enabled|disabled))?',
            line, re.IGNORECASE,
        )
        if arch_match:
            htp_arch = arch_match.group(1)
            if arch_match.group(2):
                dma64 = arch_match.group(2).lower() == 'enabled'
            continue

        backend_match = re.search(
            r'Hexagon backend.*?arch=([A-Za-z0-9._-]+)(?:.*?dma64=([01]))?',
            line, re.IGNORECASE,
        )
        if backend_match:
            htp_arch = backend_match.group(1)
            if backend_match.group(2) is not None:
                dma64 = backend_match.group(2) == '1'
            continue

        uri_match = re.search(r'libggml-htp-(v\d+)\.so', line, re.IGNORECASE)
        if uri_match and not htp_arch:
            htp_arch = uri_match.group(1).lower()

        layer_match = re.search(r'load_tensors:\s+layer\s+(\d+)\s+assigned to device\s+([^,\s]+)', line, re.IGNORECASE)
        if layer_match:
            idx = int(layer_match.group(1))
            if idx not in seen_layers:
                seen_layers.add(idx)
                dev = _normalize_backend_name(layer_match.group(2))
                layers_by_device[dev] = layers_by_device.get(dev, 0) + 1
            continue

        offloaded_match = re.search(r'load_tensors:\s+offloaded\s+(\d+)/(\d+)\s+layers', line, re.IGNORECASE)
        if offloaded_match:
            layers_offloaded = int(offloaded_match.group(1))
            layers_total = int(offloaded_match.group(2))
            continue

        model_buf = re.search(
            r'load_tensors:\s+([A-Za-z0-9_-]+)\s+model buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB',
            line, re.IGNORECASE,
        )
        if model_buf:
            dev = _normalize_backend_name(model_buf.group(1))
            model_buffers[dev] = round(model_buffers.get(dev, 0.0) + float(model_buf.group(2)), 2)
            continue

        kv_buf = re.search(
            r'llama_kv_cache:\s+([A-Za-z0-9_-]+)\s+KV buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB',
            line, re.IGNORECASE,
        )
        if kv_buf:
            dev = _normalize_backend_name(kv_buf.group(1))
            val = round(float(kv_buf.group(2)), 2)
            if dev not in kv_buffers or val > kv_buffers[dev]:
                kv_buffers[dev] = val
            continue

        comp_buf = re.search(
            r'sched_reserve:\s+([A-Za-z0-9_-]+)\s+compute buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB',
            line, re.IGNORECASE,
        )
        if comp_buf:
            dev = _normalize_backend_name(comp_buf.group(1))
            val = round(float(comp_buf.group(2)), 2)
            if dev not in compute_buffers or val > compute_buffers[dev]:
                compute_buffers[dev] = val
            continue

        load_match = re.search(r'load time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms', line, re.IGNORECASE)
        if load_match:
            load_time_ms = round(float(load_match.group(1)), 2)
            continue

        pp_match = re.search(
            r'prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*tokens\s*\([^,]+,\s*([0-9]+(?:\.[0-9]+)?)\s*tokens per second\)',
            line, re.IGNORECASE,
        )
        if pp_match:
            prompt_tps = round(float(pp_match.group(1)), 2)
            continue

        tg_match = re.search(
            r'(?:^|\s)eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*(?:runs|tokens)\s*\([^,]+,\s*([0-9]+(?:\.[0-9]+)?)\s*tokens per second\)',
            line, re.IGNORECASE,
        )
        if tg_match:
            eval_tps = round(float(tg_match.group(1)), 2)
            continue

        cli_tps = re.search(r'Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s', line)
        if cli_tps:
            prompt_tps = prompt_tps or round(float(cli_tps.group(1)), 2)
            eval_tps = eval_tps or round(float(cli_tps.group(2)), 2)

    assigned_total = sum(layers_by_device.values())
    assigned_cpu = layers_by_device.get('CPU', 0)
    if layers_total is None and assigned_total > 0:
        layers_total = assigned_total
    if layers_offloaded is None and assigned_total > 0:
        layers_offloaded = assigned_total - assigned_cpu

    offload_percent = (
        round((layers_offloaded * 100.0) / layers_total, 2)
        if layers_offloaded is not None and layers_total
        else None
    )
    total_model_mib = sum(model_buffers.values())
    cpu_model_mib = model_buffers.get('CPU', 0.0)
    accel_model_mib = max(0.0, total_model_mib - cpu_model_mib)
    accelerator_percent = round((accel_model_mib * 100.0) / total_model_mib, 1) if total_model_mib > 0 else None

    cpu_fallback = (
        assigned_cpu > 0
        or (layers_offloaded is not None and layers_total is not None and layers_total > 0 and layers_offloaded < layers_total)
        or (total_model_mib > 0 and cpu_model_mib > 0 and accel_model_mib == 0)
        or ('CPU' in compute_buffers and len(compute_buffers) == 1)
    )
    has_offload = bool(
        layers_by_device or model_buffers or kv_buffers or compute_buffers or layers_offloaded is not None or htp_arch
    )
    offload = None
    if has_offload:
        offload = {
            'layers_by_device': layers_by_device,
            'model_buffers_mib': model_buffers,
            'kv_buffers_mib': kv_buffers,
            'compute_buffers_mib': compute_buffers,
            'cpu_fallback': cpu_fallback,
        }
        if layers_offloaded is not None:
            offload['layers_offloaded'] = layers_offloaded
        if layers_total is not None:
            offload['layers_total'] = layers_total
        if offload_percent is not None:
            offload['offload_percent'] = offload_percent
        if accelerator_percent is not None:
            offload['accelerator_percent'] = accelerator_percent
        if htp_arch:
            offload['htp_arch'] = htp_arch
        if dma64 is not None:
            offload['dma64'] = dma64
        if source:
            offload['source'] = source

    return {
        'offload': offload,
        'load_time_ms': load_time_ms,
        'prompt_eval_tok_per_sec': prompt_tps,
        'eval_tok_per_sec': eval_tps,
    }


def _validate_bench_rows(stdout_text, profile, prompt_tokens, gen_tokens):
    rows = json.loads(stdout_text)
    if not isinstance(rows, list) or not rows:
        raise ValueError('Output JSON llama-bench vuoto o non valido.')
    expected_dev = profile.device.replace(',', '/') if profile.device else 'none'
    expected_split = [float(x) for x in profile.tensor_split.split(',')] if profile.tensor_split else None
    parsed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Riga JSON llama-bench non valida.')
        for field in ('devices', 'split_mode', 'n_prompt', 'n_gen', 'n_depth', 'avg_ts', 'stddev_ts'):
            if field not in row or row[field] is None:
                raise ValueError(f'Campo JSON llama-bench mancante: {field}')
        if row['devices'] != expected_dev:
            raise ValueError(f"Device llama-bench '{row['devices']}' diverso da '{expected_dev}'.")
        if row['split_mode'] != 'layer' or row['n_depth'] != 0:
            raise ValueError('split_mode o depth llama-bench inattesi.')
        if expected_split is not None:
            actual_split = [float(x) for x in str(row.get('tensor_split', '')).split('/') if x]
            if len(actual_split) != len(expected_split) or any(
                abs(a - b) > 1e-4 for a, b in zip(actual_split, expected_split)
            ):
                raise ValueError('Pesi tensor-split llama-bench diversi dal profilo richiesto.')
        avg_ts = float(row['avg_ts'])
        stddev_ts = float(row['stddev_ts'])
        if not math.isfinite(avg_ts) or avg_ts <= 0 or not math.isfinite(stddev_ts) or stddev_ts < 0:
            raise ValueError('Metriche throughput llama-bench non valide.')
        if row['n_prompt'] == prompt_tokens and row['n_gen'] == 0:
            parsed[f'pp{prompt_tokens}'] = {'avg_ts': round(avg_ts, 2), 'stddev_ts': round(stddev_ts, 2)}
        elif row['n_prompt'] == 0 and row['n_gen'] == gen_tokens:
            parsed[f'tg{gen_tokens}'] = {'avg_ts': round(avg_ts, 2), 'stddev_ts': round(stddev_ts, 2)}
        else:
            raise ValueError('Dimensioni prova llama-bench inattese.')
    return parsed


def run_bench(bench_exe, gguf_path, profile, env=None, prompt_tokens=512, gen_tokens=128, repetitions=1):
    """Run llama-bench for pp and tg, returning validated tok/s and offload telemetry."""
    exe = Path(bench_exe)
    run_env = runtime_env(exe.parent, env) if is_hexagon_runtime_dir(exe.parent) else dict(os.environ if env is None else env)
    cmd = build_bench_args(exe, gguf_path, profile, prompt_tokens=prompt_tokens, gen_tokens=gen_tokens, repetitions=repetitions)
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        cwd=str(exe.parent),
        env=run_env,
        timeout=1800,
    )
    if proc.returncode:
        raise ValueError(f'llama-bench fallito (exit {proc.returncode}):\n{(proc.stderr or proc.stdout)[-2000:]}')
    metrics = _validate_bench_rows(proc.stdout, profile, prompt_tokens, gen_tokens)
    telemetry = parse_llama_logs(proc.stderr, source=exe.name)
    return {
        'backend': profile.backend,
        'device': profile.device or 'CPU',
        'tensor_split': profile.tensor_split,
        'repetitions': repetitions,
        'results': metrics,
        'offload': telemetry['offload'],
        'load_time_ms': telemetry['load_time_ms'],
    }
