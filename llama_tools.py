"""Pinned llama.cpp tools for GGUF conversion and validation, with Snapdragon-X2E94100 support."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

from snapdragon import default_bin_dir, is_hexagon_runtime_dir, read_runtime_info

COMMIT = 'd81aef19941e145d04f88fb180ea89a67d052ab5'  # llama.cpp b11185 (Qwen3-Next converter support)
ARCHIVE_SHA256 = '837bc921584df017fc512f45980a52692d6fa56f0541d0e5ee898148cb4dd076'
TARGETS = ('llama-quantize', 'llama-cli', 'llama-server')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 << 20):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Tools:
    source: Path
    quantize: Path
    cli: Path
    server: Path
    revision: str
    bench: Path | None = None
    is_snapdragon: bool = False
    runtime_info: dict | None = None


def _tools_cache_root():
    tools_cache = os.environ.get('MOEDIET_TOOLS_CACHE')
    if tools_cache:
        root = Path(os.path.expandvars(str(tools_cache))).expanduser().resolve()
    else:
        root = (Path.home() / '.cache' / 'moediet').resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_binary_dir(source, binary_dir=None):
    suffix = '.exe' if os.name == 'nt' else ''
    if binary_dir is not None:
        dirs = [Path(os.path.expandvars(str(binary_dir))).expanduser().resolve()]
    else:
        dirs = [source / 'build/bin/Release', source / 'build/bin', source / 'bin']
    for directory in dirs:
        bins = [directory / (name + suffix) for name in TARGETS]
        if all(file.is_file() for file in bins):
            bench = directory / ('llama-bench' + suffix)
            return directory, bins, (bench if bench.is_file() else None)
    raise ValueError('Servono llama-quantize, llama-cli e llama-server della stessa build. Verificare bin_dir.')


def installed(source, binary_dir=None, revision='user-supplied'):
    source = Path(os.path.expandvars(str(source))).expanduser().resolve()
    if not (source / 'convert_hf_to_gguf.py').is_file() or not (source / 'gguf-py' / 'gguf').is_dir():
        raise ValueError(f'Checkout llama.cpp incompleto: {source}')
    directory, bins, bench = _resolve_binary_dir(source, binary_dir)
    snapdragon_dir = is_hexagon_runtime_dir(directory)
    info = read_runtime_info(directory) if snapdragon_dir else None
    effective_rev = revision
    if info and info.get('manifest') and info['manifest'].get('genie_x_commit'):
        effective_rev = f"{revision} (runtime:{info['manifest']['genie_x_commit']})"
    return Tools(
        source,
        *bins,
        effective_rev,
        bench=bench,
        is_snapdragon=snapdragon_dir,
        runtime_info=info,
    )


def _download_verified_source(target):
    print(f'Preparazione una tantum sorgenti llama.cpp ({COMMIT[:12]})...', flush=True)
    with tempfile.TemporaryDirectory(prefix='.tools-', dir=target.parent) as tmp:
        work = Path(tmp)
        archive = work / 'llama.tar.gz'
        url = f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{COMMIT}'
        with urllib.request.urlopen(url, timeout=120) as response, archive.open('wb') as output:
            shutil.copyfileobj(response, output)
        if sha256(archive) != ARCHIVE_SHA256:
            raise ValueError('SHA-256 inatteso per i sorgenti llama.cpp.')
        with tarfile.open(archive) as tar:
            tar.extractall(work, filter='data')
        src = work / ('llama.cpp-' + COMMIT)
        if not (src / 'convert_hf_to_gguf.py').is_file() or not (src / 'gguf-py' / 'gguf').is_dir():
            raise ValueError('Archivio sorgenti llama.cpp incompleto.')
        try:
            src.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return target


def ensure_source(source=None):
    """Return a verified llama.cpp source checkout containing convert_hf_to_gguf.py and gguf-py."""
    if source is not None:
        resolved = Path(os.path.expandvars(str(source))).expanduser().resolve()
        if not (resolved / 'convert_hf_to_gguf.py').is_file() or not (resolved / 'gguf-py' / 'gguf').is_dir():
            raise ValueError(f'Checkout llama.cpp incompleto: {resolved}')
        return resolved, 'user-supplied'
    root = _tools_cache_root()
    full_target = root / f'llama-{COMMIT[:12]}-{platform.system()}-{platform.machine()}'
    if (full_target / 'convert_hf_to_gguf.py').is_file() and (full_target / 'gguf-py' / 'gguf').is_dir():
        return full_target, COMMIT
    src_target = root / f'llama-src-{COMMIT[:12]}'
    if not (src_target / 'convert_hf_to_gguf.py').is_file() or not (src_target / 'gguf-py' / 'gguf').is_dir():
        _download_verified_source(src_target)
    return src_target, COMMIT


def get_tools(source=None, binary_dir=None, snapdragon='auto'):
    resolved_bin = binary_dir
    if isinstance(resolved_bin, (str, Path)) and str(resolved_bin).strip().lower() == 'auto':
        resolved_bin = default_bin_dir()
        if resolved_bin is None:
            raise ValueError('bin_dir="auto" richiesto ma runtime Snapdragon non trovato.')
    elif resolved_bin is None and source is None and snapdragon in ('auto', 'prefer', True):
        resolved_bin = default_bin_dir()

    if resolved_bin is not None:
        # Validate prebuilt binaries before downloading converter sources.
        bin_path = Path(os.path.expandvars(str(resolved_bin))).expanduser().resolve()
        suffix = '.exe' if os.name == 'nt' else ''
        if not all((bin_path / (name + suffix)).is_file() for name in TARGETS):
            raise ValueError('Servono llama-quantize, llama-cli e llama-server della stessa build. Verificare bin_dir.')
        src_path, revision = ensure_source(source)
        return installed(src_path, bin_path, revision=revision)

    if source:
        return installed(source, None)

    root = _tools_cache_root()
    target = root / f'llama-{COMMIT[:12]}-{platform.system()}-{platform.machine()}'
    if target.exists():
        return installed(target, revision=COMMIT)
    if not shutil.which('cmake'):
        raise ValueError('Installare CMake e un compilatore C++, oppure configurare llama_dir e bin_dir.')
    print(f'Preparazione una tantum degli strumenti llama.cpp ({COMMIT[:12]})...', flush=True)
    with tempfile.TemporaryDirectory(prefix='.tools-', dir=root) as tmp:
        work = Path(tmp)
        src = _download_verified_source(work / 'src')
        build = work / 'build'
        flags = ['-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=OFF', '-DGGML_CUDA=OFF', '-DLLAMA_CURL=OFF',
                 '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=ON',
                 '-DBUILD_SHARED_LIBS=OFF']
        if os.name == 'nt' and platform.machine().upper() in ('ARM64', 'AARCH64'):
            flags += ['-G', 'Visual Studio 17 2022', '-A', 'ARM64']
        subprocess.run(['cmake', '-S', str(src), '-B', str(build), *flags], check=True)
        subprocess.run(['cmake', '--build', str(build), '--config', 'Release', '--parallel', '4',
                        '--target', *TARGETS], check=True)
        compiled = build / 'bin'
        if (compiled / 'Release').is_dir():
            compiled = compiled / 'Release'
        shutil.copytree(compiled, src / 'bin', dirs_exist_ok=True)
        installed(src)
        try:
            src.rename(target)
        except OSError:
            if not target.is_dir():  # Two first runs may finish installing simultaneously.
                raise
    return installed(target, revision=COMMIT)
