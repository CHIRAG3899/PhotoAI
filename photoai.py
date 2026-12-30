#!/usr/bin/env python3
"""PhotoAI CLI: Adaptive RAW & astrophotography pipeline (RT 5.13 + Adobe DCP + StarNet2 + Ollama)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photoai.astro_engine import stack_nightscape_burst  # noqa: E402
from photoai.config import check_environment, load_config  # noqa: E402
from photoai.llm_client import apply_provider_overrides, resolve_provider  # noqa: E402
from photoai.ollama_agent import run_ollama_batch, run_ollama_edit, run_ollama_looks, run_selftest  # noqa: E402
from photoai.picker import serve_picker, write_picker  # noqa: E402
from photoai.pipeline import reexport_from_recipe, run_pipeline  # noqa: E402

_KNOWN_SUBCMDS = {"run", "reexport", "picker", "stack", "edit", "looks", "batch", "selftest", "doctor", "-h", "--help"}


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=["ollama", "openai", "anthropic"], default=None, help="Model wire protocol (default: config.json / PHOTOAI_PROVIDER / ollama)")
    parser.add_argument("--base-url", default=None, help="Provider endpoint URL (e.g. http://127.0.0.1:1234/v1, https://openrouter.ai/api/v1)")
    parser.add_argument("--api-key-env", default=None, help="Env var holding the API key (default: OPENAI_API_KEY / ANTHROPIC_API_KEY)")


def main() -> int:
    # Default to `run` when invoked as: `python photoai.py <file_or_dir> [flags]`
    argv = sys.argv[1:]
    if argv and argv[0] not in _KNOWN_SUBCMDS:
        argv = ["run", *argv]

    ap = argparse.ArgumentParser(description="PhotoAI: Adaptive RAW studio (RT 5.13 + Adobe DCP + StarNet2 + local/cloud vision models)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="DEFAULT: Vision-guided conditional pipeline (unique normal styles or 1 best astro JPG)")
    pr.add_argument("input", help="Input photo file OR folder of photos")
    pr.add_argument("--out-dir", default="out/ollama", help="Flat output folder (default: out/ollama)")
    pr.add_argument("--mode", choices=["auto", "normal", "nightscape", "deep_sky"], default="auto")
    pr.add_argument("--model", default=None, help="Vision model name/tag (defaults to config.json default_model / PHOTOAI_MODEL)")
    _add_llm_args(pr)
    pr.add_argument("--styles", type=int, default=5, help="Unique styles per normal photo (default: 5)")
    pr.add_argument("--limit", type=int, default=None, help="Max files when input is a folder")
    pr.add_argument("--stack", action="store_true", help="Mark astro input(s) as stacked integrations (default: single frame)")
    pr.add_argument("--with-masters", action="store_true", help="Also export 16-bit uncompressed TIFF and 1:1 crop sheets")
    pr.add_argument("--save-recipes", action="store_true", help="Save replayable *_recipe.json sidecars (tweak & reexport offline)")
    pr.add_argument("--recipe-dir", default=None, help="Optional separate folder for *_recipe.json sidecars")
    pr.add_argument("--best-of", type=int, default=None, help="Best-of-N proxy candidates scored by deterministic evals + blind verifier (default: 3 astro, 1 normal)")
    pr.add_argument("--prompt", default="", help="Optional editing intent passed verbatim to diagnosis, style planning, and verifier")
    pr.add_argument("--no-resume", action="store_true", help="Re-process files even if outputs already exist")

    pre = sub.add_parser("reexport", help="Re-render full-res JPG(s) from a saved *_recipe.json without calling Ollama")
    pre.add_argument("recipe", help="Path to *_recipe.json sidecar")
    pre.add_argument("--out-dir", default=None, help="Output folder (default: recipe folder)")
    pre.add_argument("--style", default=None, help="Optional substring filter to re-render only one normal style")
    pre.add_argument("--ev", type=float, default=None, help="Optional relative EV delta override (e.g. -0.25 or +0.20)")
    pre.add_argument("--temp", type=float, default=None, help="Optional relative temperature delta override (-0.30..+0.30)")
    pre.add_argument("--contrast", type=float, default=None, help="Optional relative S-curve contrast delta override")

    pp = sub.add_parser("picker", help="Generate standalone picker.html and serve safe 127.0.0.1 Keeper Picker UI")
    pp.add_argument("out_dir", help="Folder containing PhotoAI output JPGs")
    pp.add_argument("--port", type=int, default=8765, help="Loopback port (default: 8765)")
    pp.add_argument("--write-only", action="store_true", help="Only write picker.html without starting local HTTP server")
    pp.add_argument("--no-open", action="store_true", help="Do not open browser automatically")

    pst = sub.add_parser("stack", help="Register and sigma-clip stack a nightscape/astro burst via Siril 1.4.6")
    pst.add_argument("input_dir", help="Folder containing >=2 aligned/shifted RAW, TIFF, or FITS burst frames")
    pst.add_argument("--out", required=True, help="Output linear stacked master (.fits or .tif)")
    pst.add_argument("--limit", type=int, default=None, help="Optional max frame count")
    pst.add_argument("--sigma-low", type=float, default=3.0)
    pst.add_argument("--sigma-high", type=float, default=3.0)
    pst.add_argument("--shift-only", action="store_true", help="Use translation-only star registration")

    pe = sub.add_parser("edit", help="Legacy tool-loop single photo edit via local/cloud model")
    pe.add_argument("input")
    pe.add_argument("--prompt", default="")
    pe.add_argument("--mode", choices=["auto", "normal", "nightscape", "deep_sky"], default="auto")
    pe.add_argument("--model", default=None)
    _add_llm_args(pe)
    pe.add_argument("--max-steps", type=int, default=None)
    pe.add_argument("--out-dir", default="")
    pe.add_argument("--ref", default="")
    pe.add_argument("--looks", type=int, default=0)
    pe.add_argument("--stack", action="store_true")

    pl = sub.add_parser("looks", help="Legacy randomized look deck via local/cloud model")
    pl.add_argument("input")
    pl.add_argument("--count", type=int, default=4)
    pl.add_argument("--prompt", default="")
    pl.add_argument("--mode", choices=["auto", "normal", "nightscape", "deep_sky"], default="auto")
    pl.add_argument("--model", default=None)
    _add_llm_args(pl)
    pl.add_argument("--out-dir", default="")
    pl.add_argument("--ref", default="")
    pl.add_argument("--stack", action="store_true")

    pb = sub.add_parser("batch", help="Legacy batch edit a folder (resume-safe)")
    pb.add_argument("input_dir")
    pb.add_argument("--out-dir", required=True)
    pb.add_argument("--prompt", default="")
    pb.add_argument("--mode", choices=["auto", "normal", "nightscape", "deep_sky"], default="auto")
    pb.add_argument("--model", default=None)
    _add_llm_args(pb)
    pb.add_argument("--max-steps", type=int, default=None)
    pb.add_argument("--limit", type=int, default=None)
    pb.add_argument("--ref", default="")
    pb.add_argument("--looks", type=int, default=0)
    pb.add_argument("--stack", action="store_true")
    pb.add_argument("--no-resume", action="store_true")

    ps_test = sub.add_parser("selftest", help="Verify RawTherapee, ColorLab/.cube LUTs, Siril, and configured vision model")
    ps_test.add_argument("--model", default=None)
    _add_llm_args(ps_test)

    pd = sub.add_parser("doctor", help="Check installed CLI tools, Adobe DCP profiles, optional ONNX model, and provider readiness")
    pd.add_argument("--model", default=None)
    _add_llm_args(pd)

    args = ap.parse_args(argv)
    if args.cmd == "run":
        eff_cfg = apply_provider_overrides(load_config(), provider=args.provider, base_url=args.base_url, model=args.model, api_key_env=args.api_key_env)
        eff_model = resolve_provider(eff_cfg)["model"]
        print(json.dumps(run_pipeline(
            args.input, args.out_dir, mode=args.mode, model=eff_model,
            n_styles=args.styles, is_stack=args.stack,
            final_only=not args.with_masters, save_recipes=args.save_recipes,
            recipe_dir=args.recipe_dir, best_of=args.best_of,
            user_prompt=args.prompt, limit=args.limit, resume=not args.no_resume,
            provider=args.provider, base_url=args.base_url, api_key_env=args.api_key_env,
        ), indent=2))
        return 0
    if args.cmd == "reexport":
        print(json.dumps(reexport_from_recipe(
            args.recipe, args.out_dir, style_filter=args.style,
            ev_override=args.ev, temp_override=args.temp, contrast_override=args.contrast,
        ), indent=2))
        return 0
    if args.cmd == "picker":
        if args.write_only:
            print(json.dumps(write_picker(args.out_dir, serve_mode=False), indent=2))
            return 0
        serve_picker(args.out_dir, port=args.port, open_browser=not args.no_open)
        return 0
    if args.cmd == "stack":
        print(json.dumps(stack_nightscape_burst(
            load_config(), args.input_dir, args.out,
            sigma_low=args.sigma_low, sigma_high=args.sigma_high,
            limit=args.limit, shift_only=args.shift_only,
        ), indent=2))
        return 0
    if args.cmd == "edit":
        print(json.dumps(run_ollama_edit(
            args.input, args.prompt, args.mode, args.model, args.max_steps, args.out_dir,
            ref_path=args.ref, looks_count=args.looks, is_stack=args.stack,
            provider=args.provider, base_url=args.base_url, api_key_env=args.api_key_env,
        ), indent=2))
        return 0
    if args.cmd == "looks":
        print(json.dumps(run_ollama_looks(
            args.input, count=args.count, prompt=args.prompt, mode=args.mode, model=args.model,
            output_dir=args.out_dir, ref_path=args.ref, is_stack=args.stack,
            provider=args.provider, base_url=args.base_url, api_key_env=args.api_key_env,
        ), indent=2))
        return 0
    if args.cmd == "batch":
        print(json.dumps(run_ollama_batch(
            args.input_dir, args.out_dir, args.prompt, args.mode, args.model,
            args.max_steps, args.limit, not args.no_resume, ref_path=args.ref, looks_count=args.looks,
            is_stack=args.stack,
            provider=args.provider, base_url=args.base_url, api_key_env=args.api_key_env,
        ), indent=2))
        return 0
    if args.cmd == "selftest":
        return run_selftest(provider=args.provider, base_url=args.base_url, model=args.model, api_key_env=args.api_key_env)
    if args.cmd == "doctor":
        eff_cfg = apply_provider_overrides(load_config(), provider=args.provider, base_url=args.base_url, model=args.model, api_key_env=args.api_key_env)
        rep = check_environment(eff_cfg)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ready_core"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
