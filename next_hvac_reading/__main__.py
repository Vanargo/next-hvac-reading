"""PowerShell entry point for each stage of the workflow."""

import argparse
import csv
import ctypes
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from zipfile import BadZipFile

from . import PROTOCOL_VERSION, __version__
from .data import ARCHIVE_SHA256, read_archive
from .io import InputError, save_json, staging, write_json
from .model import diagnose_file, recommend_file
from .verify import verify_run

DEPENDENCIES = ("scikit-learn", "numpy", "scipy", "joblib", "narwhals", "threadpoolctl")


def parser():
    main = argparse.ArgumentParser(description="Recommend one additional HVAC measurement from laboratory data.")
    main.add_argument("--version", action="version", version=__version__)
    commands = main.add_subparsers(dest="command", required=True)
    for name in ("audit", "evaluate", "fit"):
        command = commands.add_parser(name)
        command.add_argument("--archive", required=True, type=Path)
        command.add_argument("--output-dir" if name == "evaluate" else "--output", required=True, type=Path)
    for name in ("recommend", "diagnose"):
        command = commands.add_parser(name)
        command.add_argument("--model", required=True, type=Path)
        command.add_argument("--base", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name == "diagnose":
            command.add_argument("--request", required=True, type=Path)
            command.add_argument("--extra", required=True, type=Path)
    commands.add_parser("verify").add_argument("--run-dir", required=True, type=Path)
    return main


def peak_working_set():
    if sys.platform != "win32":
        return None

    class ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32), ("page_fault_count", ctypes.c_uint32),
            *[(name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )],
        ]

    current_process = ctypes.windll.kernel32.GetCurrentProcess
    current_process.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemory), ctypes.c_uint32]
    get_memory.restype = ctypes.c_int
    memory = ProcessMemory()
    memory.size = ctypes.sizeof(memory)
    return memory.peak_working_set if get_memory(current_process(), ctypes.byref(memory), memory.size) else None


def source_hashes():
    package = Path(__file__).parent
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(package.glob("*.py"))}


def run_evaluation(dataset, destination, started):
    from threadpoolctl import threadpool_info
    from .learn import evaluate
    from .report import markdown, summarize

    with staging(destination, directory=True) as result:
        summaries, predictions, folds = {}, {}, {}
        for name, intervals in (("primary", dataset.primary), ("sensitivity", dataset.sensitivity)):
            predictions[name], folds[name] = evaluate(intervals)
            summaries[name] = summarize(predictions[name], folds[name])

        pools = [{key: value for key, value in entry.items() if key != "filepath"} for entry in threadpool_info()]
        if any(entry["num_threads"] != 1 for entry in pools):
            raise InputError("Numerical libraries did not stay within the one-thread limit")
        settings = {
            "program_version": __version__, "protocol_version": PROTOCOL_VERSION,
            "platform": platform.platform(), "python": platform.python_version(),
            "dependencies": {name: importlib.metadata.version(name) for name in DEPENDENCIES},
            "archive_sha256": ARCHIVE_SHA256, "source_sha256": source_hashes(),
            "thread_limit": 1, "threadpools": pools,
            "folds": folds, "elapsed_seconds": time.perf_counter() - started,
            "peak_working_set_bytes": peak_working_set(),
        }
        for name, payload in (
            ("audit", dataset.audit), ("settings", settings), ("predictions", predictions), ("summary", summaries)
        ):
            write_json(result / f"{name}.json", payload)
        verification = verify_run(result)
        write_json(result / "verification.json", verification)
        (result / "report.md").write_text(markdown(summaries, settings), encoding="utf-8", newline="\n")
    return verification


def dispatch(args):
    started = time.perf_counter()
    if args.command == "verify":
        return verify_run(args.run_dir)
    if args.command == "recommend":
        payload = recommend_file(args.model, args.base)
    elif args.command == "diagnose":
        payload = diagnose_file(args.model, args.base, args.request, args.extra)
    else:
        dataset = read_archive(args.archive)
        if args.command == "audit":
            payload = dataset.audit
        else:
            from threadpoolctl import threadpool_limits
            from .learn import fit_model

            with threadpool_limits(limits=1):
                if args.command == "evaluate":
                    return run_evaluation(dataset, args.output_dir, started)
                model, _, _ = fit_model(dataset.primary)
            payload = model.json()

    save_json(args.output, payload)
    return {"output": str(args.output), "command": args.command}


def main():
    args = parser().parse_args()
    try:
        result = dispatch(args)
    except (OSError, ValueError, BadZipFile, csv.Error, KeyError, TypeError, ArithmeticError, ImportError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
