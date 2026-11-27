from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _add_root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Project root (default: current directory).",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qmaudit",
        description="Auditable alignment, coherent repair, and QRU experiment workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    release = subparsers.add_parser("release", help="Rebuild the audit, tables and figures.")
    _add_root_argument(release)

    dashboard = subparsers.add_parser(
        "dashboard", help="Regenerate the offline alignment explorer."
    )
    _add_root_argument(dashboard)
    dashboard.add_argument(
        "--serve", action="store_true", help="Serve the generated dashboard locally."
    )
    dashboard.add_argument("--port", type=int, default=8000)

    validate = subparsers.add_parser(
        "validate", help="Run the complete deterministic validation suite."
    )
    _add_root_argument(validate)

    qru = subparsers.add_parser("qru", help="Run QRU numerical or diagnostic workflows.")
    _add_root_argument(qru)
    qru.add_argument(
        "workflow",
        nargs="?",
        choices=("all", "geometry", "resources", "register", "ablation", "figures"),
        default="all",
    )
    qru.add_argument("--recompute", action="store_true")
    qru.add_argument("--workers", type=int, default=1)
    return parser


def _run_qru(args: argparse.Namespace) -> Path:
    os.environ["QRU_REPO_ROOT"] = str(args.root.resolve())
    from qru_registerization.experiments.workflows import run_workflow

    run_workflow(args.workflow, recompute=args.recompute, workers=args.workers)
    return args.root.resolve() / "outputs" / "qru_experiments"


def _serve_dashboard(path: Path, port: int) -> None:
    handler = partial(SimpleHTTPRequestHandler, directory=str(path))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Dashboard available at http://127.0.0.1:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            from .validation_runner import validate_project

            validate_project(args.root)
            target = args.root.resolve()
        elif args.command == "qru":
            target = _run_qru(args)
        elif args.command == "dashboard":
            from .pipeline import build_project

            project = build_project(args.root)
            target = project.dashboard / "index.html"
            if args.serve:
                _serve_dashboard(project.dashboard, args.port)
        else:
            from .pipeline import release_project

            project = release_project(args.root)
            target = project.outputs
    except (RuntimeError, ValueError) as exc:
        print(f"{args.command.capitalize()} failed: {exc}", file=sys.stderr)
        return 1
    print(f"{args.command.capitalize()} complete: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
