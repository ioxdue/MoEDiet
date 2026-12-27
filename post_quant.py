"""Post-quantization task-quality gate: greedy continuation match via llama-server.

The reference continuations are produced by the original (unquantized) model during
build and stored in report.json ('post_quant_reference'). This module starts a local
llama-server on the exported GGUF (CPU or Snapdragon HTP0/GPUOpenCL) and replays the
same prompts with greedy decoding, comparing generated token ids against the reference.
"""

import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from snapdragon import build_server_args, is_hexagon_runtime_dir, parse_llama_logs, runtime_env


@dataclass(frozen=True)
class Thresholds:
    first_token_agreement: float = 0.95
    full_continuation_match: float = 0.40


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _post(port, payload, timeout=300):
    # OpenAI-compatible completions: accepts prompt as a list of token ids.
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _read_log_tail(log_path, limit=2000):
    if log_path is None:
        return ""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        return text[-limit:]
    except OSError:
        return ""


def _wait_ready(port, proc, deadline=180, log_path=None):
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = _read_log_tail(log_path)
            detail = f"\n{tail}" if tail else ""
            raise ValueError(f'llama-server terminato prematuramente (codice {proc.returncode}).{detail}')
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if getattr(response, "status", 200) == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(1.0)
    tail = _read_log_tail(log_path)
    detail = f"\n{tail}" if tail else ""
    raise ValueError(f'llama-server non pronto entro il limite di tempo.{detail}')


def evaluate(gguf, server, reference, tokenizer, threads=None, env=None, exec_profile=None, runtime_dir=None):
    """Replay reference prompts on the GGUF via llama-server; compare token ids.

    `reference`: list of {'group', 'prompt', 'continuation': [token ids]}.
    `tokenizer`: transformers tokenizer for the checkpoint (retokenizes server output).
    Returns per-group and overall metrics (plus Snapdragon offload telemetry if used).
    """
    port = _free_port()
    server_path = Path(server)
    effective_runtime = Path(runtime_dir) if runtime_dir else server_path.parent
    use_hexagon = is_hexagon_runtime_dir(effective_runtime)
    run_env = runtime_env(effective_runtime, env) if use_hexagon else (dict(env) if env is not None else os.environ.copy())

    if exec_profile is not None:
        cmd = build_server_args(server_path, gguf, "127.0.0.1", port, exec_profile)
        if threads is not None and "-t" in cmd:
            cmd[cmd.index("-t") + 1] = str(threads)
        backend_label = "llama.cpp/Snapdragon" if exec_profile.backend == "snapdragon" else "llama.cpp/CPU"
        device_label = exec_profile.device or "CPU"
        tensor_split = exec_profile.tensor_split
    else:
        n_threads = 2 if threads is None else threads
        cmd = [str(server_path), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port),
               "-ngl", "0", "-t", str(n_threads), "--no-warmup"]
        backend_label = "llama.cpp/CPU"
        device_label = "CPU"
        tensor_split = None

    cwd = str(effective_runtime) if effective_runtime.is_dir() else None

    with tempfile.TemporaryDirectory(prefix=".pq-logs-") as log_dir:
        log_path = Path(log_dir) / "llama-server.log"
        log_fp = log_path.open("w+", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log_fp,
                                stderr=subprocess.STDOUT, cwd=cwd, env=run_env)
        try:
            _wait_ready(port, proc, deadline=time.time() + 180, log_path=log_path)
            rows = {}
            for item in reference:
                cont = list(item["continuation"])
                row = rows.setdefault(item["group"], {"prompts": 0, "first": 0, "full": 0, "prefix_sum": 0.0})
                if not cont:
                    continue  # Reference model stopped immediately; nothing comparable.
                result = _post(port, {"prompt": item["prompt_ids"], "add_special_tokens": False,
                                      "n_predict": len(cont),
                                      "temperature": 0.0, "top_k": 1, "ignore_eos": True,
                                      "cache_prompt": True})
                text = result["choices"][0]["text"]
                out_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                row["prompts"] += 1
                row["first"] += int(bool(out_ids) and out_ids[0] == cont[0])
                row["full"] += int(out_ids[:len(cont)] == cont)
                common = 0
                for x, y in zip(out_ids, cont):
                    if x != y:
                        break
                    common += 1
                row["prefix_sum"] += common / len(cont)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_fp.close()
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""

    telemetry = parse_llama_logs(log_text, source="llama-server")
    metrics = {name: {"prompts": r["prompts"],
                      "first_token_agreement": r["first"] / r["prompts"],
                      "full_continuation_match": r["full"] / r["prompts"],
                      "mean_prefix_fraction": r["prefix_sum"] / r["prompts"]}
               for name, r in rows.items() if r["prompts"]}
    if not metrics:
        raise ValueError("Nessun riferimento post-quantizzazione valutabile.")
    overall = {"prompts": sum(m["prompts"] for m in metrics.values())}
    for key in ("first_token_agreement", "full_continuation_match", "mean_prefix_fraction"):
        overall[key] = sum(m[key] * m["prompts"] for m in metrics.values()) / overall["prompts"]
    out = {
        "backend": backend_label,
        "device": device_label,
        "groups": metrics,
        "overall": overall,
    }
    if tensor_split:
        out["tensor_split"] = tensor_split
    if telemetry.get("offload"):
        out["offload"] = telemetry["offload"]
    if telemetry.get("load_time_ms") is not None:
        out["load_time_ms"] = telemetry["load_time_ms"]
    return out


def passes(metrics, thresholds):
    o = metrics["overall"]
    return (o["first_token_agreement"] >= thresholds.first_token_agreement
            and o["full_continuation_match"] >= thresholds.full_continuation_match)


def thresholds_from_report(report):
    raw = report.get("post_quant_thresholds") or {}
    return Thresholds(first_token_agreement=raw.get("first_token_agreement", Thresholds.first_token_agreement),
                      full_continuation_match=raw.get("full_continuation_match", Thresholds.full_continuation_match))
