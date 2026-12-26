"""CLI entrypoint for ``python -m splat_studio.globe_export``."""

from __future__ import annotations

import argparse
from pathlib import Path

from splat_studio.globe_export.config import load_places_config
from splat_studio.globe_export.demo import generate_demo_bundle
from splat_studio.globe_export.packer import PackOptions, pack_places


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the globe export CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m splat_studio.globe_export",
        description="Pack places.yaml or generate synthetic globe demo data.",
    )
    parser.add_argument(
        "places_yaml",
        nargs="?",
        type=Path,
        help="Path to places.yaml (omit when passing --demo).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic multi-region demo bundle on CPU.",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        required=True,
        help="Output static data directory (e.g., globe/public/data).",
    )
    parser.add_argument(
        "--mgp1-cache-dir",
        type=Path,
        default=None,
        help="Optional override for the MGP1 point-cloud cache directory.",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=1024,
        help="Maximum image long edge passed to MoGe-3 (default: 1024).",
    )
    parser.add_argument(
        "--mini-points",
        type=int,
        default=None,
        help="Mini LOD point count (default: 8000 real, 2000 --demo).",
    )
    parser.add_argument(
        "--full-points",
        type=int,
        default=None,
        help="Full LOD point count (default: 250000 real, 12000 --demo).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild GLP1 files even when existing outputs are up to date.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the globe export CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo and args.places_yaml is not None:
        parser.error("Pass either places.yaml or --demo, not both.")
    if not args.demo and args.places_yaml is None:
        parser.error("Pass either places.yaml or --demo.")

    if args.demo:
        mini = 2000 if args.mini_points is None else int(args.mini_points)
        full = 12000 if args.full_points is None else int(args.full_points)
        manifest_path = generate_demo_bundle(args.out_dir, mini, full)
        print(f"Generated demo globe bundle: {manifest_path}")
        return 0

    config = load_places_config(args.places_yaml)
    options = PackOptions(
        out_dir=args.out_dir,
        mgp1_cache_dir=args.mgp1_cache_dir,
        max_edge=int(args.max_edge),
        mini_points=8000 if args.mini_points is None else int(args.mini_points),
        full_points=(
            250000 if args.full_points is None else int(args.full_points)
        ),
        force=bool(args.force),
    )
    manifest_path = pack_places(config, options)
    print(f"Packed globe bundle: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
