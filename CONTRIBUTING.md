# Contributing to PhotoAI

Thanks for helping improve PhotoAI. Keep changes small, focused, and verifiable without requiring personal photos or local GPU hardware.

## Local setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Before opening a pull request

1. Run syntax compilation and the offline test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m compileall -q photoai.py photoai tests
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
2. Do not commit personal photos, RAW files, `.cube` LUTs, rendered outputs, `config.json`, model binaries, or machine-specific paths (`C:\Users\<name>\...`). Use `photoai.config.default_tool_paths()` or environment variables instead.
3. Keep functions pure inside `layers.py` and validate untrusted model JSON outputs at module boundaries (`pipeline.py`, `layers.py`).
4. When changing image-processing math, verify on real images (or synthetic test patches) and include before/after metrics in the pull request description.
