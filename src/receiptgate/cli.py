"""Command-line interface: ``receiptgate <command>``.

Examples::

    receiptgate --store ./store register churn v1 model.pkl \
        --metric accuracy=0.91 --metric latency_ms=120 --meta owner=team-a
    receiptgate --store ./store evaluate churn v1 \
        --gate accuracy>=0.90 --gate latency_ms<=200
    receiptgate --store ./store promote churn v1 \
        --approver alice --reason "gates pass, reviewed eval report"
    receiptgate --store ./store drift churn v1 \
        --reference reference.json --current current.json
    receiptgate --store ./store rollback churn \
        --approver alice --reason "drift alarm on income feature"
    receiptgate --store ./store verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .gates import Gate
from .registry import Registry, RegistryError


def _parse_kv(pairs: list[str] | None, numeric: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise RegistryError(f"expected key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = float(value) if numeric else value
    return out


def _emit(data: Any, as_json: bool) -> None:
    if as_json or not isinstance(data, str):
        print(json.dumps(data, indent=2, sort_keys=True, default=str))
    else:
        print(data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="receiptgate",
        description="Versioned model registry with evaluation gates, "
        "human promotion, drift checks, rollback, and audit receipts.",
    )
    parser.add_argument(
        "--store", default=".receiptgate",
        help="registry store directory (default: .receiptgate)",
    )
    parser.add_argument("--json", action="store_true", help="JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("register", help="register an immutable model version")
    p.add_argument("name"); p.add_argument("version"); p.add_argument("artifact")
    p.add_argument("--metric", action="append", help="key=value, repeatable")
    p.add_argument("--meta", action="append", help="key=value, repeatable")

    p = sub.add_parser("list", help="list models, or versions of one model")
    p.add_argument("name", nargs="?")

    p = sub.add_parser("show", help="show one model version record")
    p.add_argument("name"); p.add_argument("version")

    p = sub.add_parser("evaluate", help="run evaluation gates on a version")
    p.add_argument("name"); p.add_argument("version")
    p.add_argument("--gate", action="append", required=True,
                   help="e.g. accuracy>=0.90 (repeatable)")
    p.add_argument("--metric", action="append",
                   help="override metrics key=value (repeatable)")
    p.add_argument("--evaluator", default="ci")

    for cmd, helptext in (
        ("promote", "promote a gate-passing version to production"),
        ("reject", "reject a candidate version"),
    ):
        p = sub.add_parser(cmd, help=helptext)
        p.add_argument("name"); p.add_argument("version")
        p.add_argument("--approver", required=True)
        p.add_argument("--reason", required=True)

    p = sub.add_parser("rollback", help="restore the prior promoted version")
    p.add_argument("name")
    p.add_argument("--approver", required=True)
    p.add_argument("--reason", required=True)

    p = sub.add_parser("drift", help="PSI/KS drift check from JSON samples")
    p.add_argument("name"); p.add_argument("version")
    p.add_argument("--reference", required=True,
                   help='JSON file: {"feature": [values...]}')
    p.add_argument("--current", required=True,
                   help='JSON file: {"feature": [values...]}')
    p.add_argument("--psi-threshold", type=float, default=0.20)
    p.add_argument("--ks-threshold", type=float, default=0.20)

    sub.add_parser("verify", help="verify the hash-chained audit log")
    sub.add_parser("history", help="print audit receipts")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    registry = Registry(args.store)
    try:
        if args.command == "register":
            record = registry.register(
                args.name, args.version,
                artifact_path=args.artifact,
                metadata=_parse_kv(args.meta, numeric=False),
                metrics=_parse_kv(args.metric, numeric=True),
            )
            _emit(record, args.json)
        elif args.command == "list":
            if args.name is None:
                _emit({"models": registry.list_models()}, args.json)
            else:
                rows = [
                    {
                        "version": r["version"],
                        "status": r["status"],
                        "artifact_sha256": r["artifact_sha256"],
                        "metrics": r["metrics"],
                    }
                    for r in registry.list_versions(args.name)
                ]
                _emit(
                    {"model": args.name,
                     "production": registry.production_version(args.name),
                     "versions": rows},
                    args.json,
                )
        elif args.command == "show":
            _emit(registry.get(args.name, args.version), args.json)
        elif args.command == "evaluate":
            gates = [Gate.parse(g) for g in args.gate]
            metrics = _parse_kv(args.metric, numeric=True) or None
            result = registry.evaluate(
                args.name, args.version, gates,
                metrics=metrics, evaluator=args.evaluator,
            )
            _emit(result, args.json)
            return 0 if result["passed"] else 2
        elif args.command == "promote":
            _emit(registry.promote(args.name, args.version,
                                   args.approver, args.reason), args.json)
        elif args.command == "reject":
            _emit(registry.reject(args.name, args.version,
                                  args.approver, args.reason), args.json)
        elif args.command == "rollback":
            _emit(registry.rollback(args.name, args.approver, args.reason),
                  args.json)
        elif args.command == "drift":
            reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
            current = json.loads(Path(args.current).read_text(encoding="utf-8"))
            report = registry.check_drift(
                args.name, args.version, reference, current,
                psi_threshold=args.psi_threshold,
                ks_threshold=args.ks_threshold,
            )
            _emit(report, args.json)
            return 3 if report["drifted"] else 0
        elif args.command == "verify":
            result = registry.verify_receipts()
            _emit(
                {"ok": result.ok, "entries": result.entries,
                 "head_hash": result.head_hash, "error": result.error},
                args.json,
            )
            return 0 if result.ok else 1
        elif args.command == "history":
            _emit(registry.history(), args.json)
    except (RegistryError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
