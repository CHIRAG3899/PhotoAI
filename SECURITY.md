# Security Policy

## Local-first execution model

PhotoAI runs locally against user-provided image paths and local RAW/astro CLI binaries (invoked with list `argv`, never `shell=True`). By default it connects only to a local Ollama endpoint (`http://127.0.0.1:11434`). Cloud/remote model calls happen **only** when you explicitly configure `--provider openai|anthropic` and a remote `--base-url` / API key environment variable.

## Hardening practices

- API keys are read strictly from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or custom `api_key_env`), never stored in `config.json` or logs, redacted from error strings, and blocked over unencrypted `http://` to non-loopback hosts by default.

- Source RAW/image files are read-only; DNG 1.6 camera-WB patching operates strictly on disposable temporary copies.
- Output JPEGs are written atomically (`.tmp` then `os.replace`).
- Model JSON outputs (`diagnose_image`, `review_pass`, `plan_unique_styles`, `layers`) and external `.cube` LUT files (`LUT_3D_SIZE` `2..65`, finite-only) are treated as untrusted input and validated/clamped before use.
- Local Keeper Picker (`photoai/picker.py`) binds strictly to `127.0.0.1` with `Host`/`Origin`/`X-PhotoAI-Picker` checks, strict CSP, allowlisted filenames (no deletes or traversal), and DOM `textContent` rendering; `write_looks_gallery()` avoids inline `onclick` JS interpolation.
- Structured telemetry (`.photoai_runs.jsonl`) records only filenames, timings, pass/layer names, and QA verdicts, with no secrets or image payloads.

## Reporting a vulnerability

If you find a security issue (for example path traversal, command injection, or unsafe deserialization), please report it privately via a GitHub Security Advisory before opening a public issue.
