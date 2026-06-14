from __future__ import annotations

import argparse
from pathlib import Path

from .data import prepare_data
from .metrics import score_run
from .openrouter import run_benchmark
from .report import generate_report
from .tasks import make_tasks
from .ui import start_ui
from .utils import now_run_id, parse_bool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yt-thumbnail-ctr-bench")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--min-impressions", type=int, default=0)

    p = sub.add_parser("make-tasks")
    p.add_argument("--benchmark-csv", default="data/processed/benchmark.csv")
    p.add_argument("--out", default="data/tasks/tasks_seed42_k6_n50.jsonl")
    p.add_argument("--set-size", type=int, default=6)
    p.add_argument("--num-tasks", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-impressions", type=int, default=1000)
    p.add_argument("--strategy", default="stratified")
    p.add_argument("--include-title", default="false")
    p.add_argument("--contact-sheets-dir", default="data/contact_sheets")

    p = sub.add_parser("run")
    p.add_argument("--tasks", default="data/tasks/tasks_seed42_k6_n50.jsonl")
    p.add_argument("--models-file", default="models.txt")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--image-mode", choices=["base64", "url"], default="base64")
    p.add_argument("--resume", action="store_true")

    p = sub.add_parser("score")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--tie-epsilon", type=float, default=0.10)

    p = sub.add_parser("report")
    p.add_argument("--run-dir", required=True)

    p = sub.add_parser("all")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--benchmark-csv", default="data/processed/benchmark.csv")
    p.add_argument("--tasks-out", default="data/tasks/tasks_seed42_k6_n50.jsonl")
    p.add_argument("--set-size", type=int, default=6)
    p.add_argument("--num-tasks", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-impressions", type=int, default=1000)
    p.add_argument("--strategy", default="stratified")
    p.add_argument("--include-title", default="false")
    p.add_argument("--contact-sheets-dir", default="data/contact_sheets")
    p.add_argument("--models-file", default="models.txt")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--image-mode", choices=["base64", "url"], default="base64")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tie-epsilon", type=float, default=0.10)

    p = sub.add_parser("ui")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        prepare_data(args.data_dir, args.force_download, args.min_impressions)
    elif args.command == "make-tasks":
        make_tasks(
            args.benchmark_csv,
            args.out,
            args.set_size,
            args.num_tasks,
            args.seed,
            args.min_impressions,
            args.strategy,
            parse_bool(args.include_title),
            args.contact_sheets_dir,
        )
    elif args.command == "run":
        out_dir = args.out_dir or str(Path("runs") / now_run_id())
        run_benchmark(args.tasks, args.models_file, out_dir, args.temperature, args.max_tokens, args.concurrency, args.retries, args.image_mode, args.resume)
    elif args.command == "score":
        score_run(args.run_dir, args.tie_epsilon)
    elif args.command == "report":
        generate_report(args.run_dir)
    elif args.command == "all":
        prepare_data(args.data_dir, args.force_download, 0)
        make_tasks(
            args.benchmark_csv,
            args.tasks_out,
            args.set_size,
            args.num_tasks,
            args.seed,
            args.min_impressions,
            args.strategy,
            parse_bool(args.include_title),
            args.contact_sheets_dir,
        )
        out_dir = args.out_dir or str(Path("runs") / now_run_id())
        run_benchmark(args.tasks_out, args.models_file, out_dir, args.temperature, args.max_tokens, args.concurrency, args.retries, args.image_mode, args.resume)
        score_run(out_dir, args.tie_epsilon)
        generate_report(out_dir)
    elif args.command == "ui":
        start_ui(host=args.host, port=args.port, open_browser=args.open)


if __name__ == "__main__":
    main()
