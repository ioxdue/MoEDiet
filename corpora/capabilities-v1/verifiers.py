"""Verificatori automatici per il corpus capabilities-v1.

Ogni problema dichiara `verifier` e `verifier_payload`. Il verificatore
restituisce {"passed": bool, "detail": ...}. Nessuna valutazione lessicale
o per eloquenza: si valuta la risposta estratta in un formato stretto.

Formato di risposta richiesto al modello:
  ultima riga non vuota che inizia con "ANSWER:" seguita dal valore.
  Per mappe/insiemi il valore e JSON (json.loads dopo il prefisso).

Esecuzione di codice: il codice dei problemi e prodotto dal generatore
(fidato). La risposta del modello (non fidata) e interpretata SOLO via
ast.literal_eval / json.loads e passata al checker come dato JSON su
stdin; il checker gira in un sottoprocesso con timeout. Il codice del
modello non viene mai eseguito.
"""

import ast
import json
import re
import subprocess
import sys


ANSWER_RE = re.compile(r"^\s*ANSWER\s*:\s*(.*)$")


def parse_answer(text):
    """Ultima riga ANSWER: del testo. None se assente (format failure)."""
    found = None
    for line in text.splitlines():
        m = ANSWER_RE.match(line)
        if m:
            found = m.group(1).strip()
    return found


def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip()).lower()


def _as_json(value):
    try:
        return json.loads(value)
    except Exception:
        try:
            return ast.literal_eval(value)
        except Exception:
            return None


def _run_checker(checker_code, proposed, timeout=10):
    """Esegue il checker (fidato, del generatore) con `proposed` come dato JSON."""
    proc = subprocess.run(
        [sys.executable, "-c", checker_code],
        input=json.dumps(proposed), capture_output=True, text=True, timeout=timeout,
    )
    out = proc.stdout.strip().splitlines()
    return bool(out and out[-1] == "PASS"), proc.stdout.strip()[-400:], proc.stderr.strip()[-400:]


def verify(problem, completion_text):
    """Applica il verificatore dichiarato dal problema alla continuazione."""
    kind = problem["verifier"]
    payload = problem["verifier_payload"]
    raw = parse_answer(completion_text)
    if raw is None:
        return {"passed": False, "detail": "format_failure: nessuna riga ANSWER:"}

    if kind == "exact":
        ok = _norm(raw) == _norm(payload["value"])
        return {"passed": ok, "detail": {"expected": payload["value"], "got": raw}}

    if kind == "numeric":
        got = _as_json(raw)
        try:
            got = float(got if got is not None else raw)
        except Exception:
            return {"passed": False, "detail": {"expected": payload["value"], "got": raw,
                                                "error": "non numerico"}}
        ok = abs(got - float(payload["value"])) <= float(payload.get("tol", 1e-9))
        return {"passed": ok, "detail": {"expected": payload["value"], "got": got}}

    if kind == "set_exact":
        got = _as_json(raw)
        if not isinstance(got, (list, tuple, set)):
            return {"passed": False, "detail": {"expected": payload["values"], "got": raw,
                                                "error": "non una lista JSON"}}
        ok = set(map(str, got)) == set(map(str, payload["values"]))
        return {"passed": ok, "detail": {"expected": payload["values"], "got": got}}

    if kind == "json_map":
        got = _as_json(raw)
        ok = got == payload["mapping"]
        return {"passed": ok, "detail": {"expected": payload["mapping"], "got": got}}

    if kind == "code_check":
        got = _as_json(raw)
        if got is None:
            return {"passed": False, "detail": {"error": "risposta non interpretabile come dato",
                                                "got": raw}}
        ok, out, err = _run_checker(payload["checker"], got)
        return {"passed": ok, "detail": {"checker_stdout": out, "checker_stderr": err}}

    raise ValueError(f"verifier sconosciuto: {kind}")
