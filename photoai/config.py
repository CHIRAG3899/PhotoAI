"""Configuration loading, binary discovery, and Ollama VRAM management."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"
EXAMPLE_CONFIG_PATH = ROOT_DIR / "config.example.json"
OUT_DIR = ROOT_DIR / "out"

_LOCAL_APP = Path(os.environ.get("LOCALAPPDATA", "")) if os.environ.get("LOCALAPPDATA") else None
_PROG_FILES = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
_PROG_DATA = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))


def default_tool_paths(name: str) -> list[str]:
    """Return portable OS/repo-relative fallback locations for an external CLI tool."""
    cands: list[str] = []
    if name == "rawtherapee_cli":
        cands += [str(_PROG_FILES / "RawTherapee" / "5.13" / "rawtherapee-cli.exe")]
    elif name == "siril_cli":
        cands += [
            str(_PROG_FILES / "Siril" / "bin" / "siril-cli.exe"),
            str(ROOT_DIR / "tools" / "Siril" / "bin" / "siril-cli.exe"),
        ]
    elif name == "starnet":
        cands += [
            str(ROOT_DIR / "tools" / "StarNet2" / "starnet2_win_2.6.2-0242_ORT_x64_cli" / "starnet2.exe"),
            str(_PROG_FILES / "StarNet2" / "starnet2.exe"),
        ]
    return cands


def adobe_dcp_dir() -> Path:
    """Return the local Adobe Camera Raw Standard profile directory (may not exist)."""
    return _PROG_DATA / "Adobe" / "CameraRaw" / "CameraProfiles" / "Adobe Standard"


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load PhotoAI configuration JSON (falling back to config.example.json on fresh clones)."""
    if path is not None:
        cfg_path = Path(path)
    elif DEFAULT_CONFIG_PATH.exists():
        cfg_path = DEFAULT_CONFIG_PATH
    elif EXAMPLE_CONFIG_PATH.exists():
        cfg_path = EXAMPLE_CONFIG_PATH
    else:
        return {"ollama_url": "http://127.0.0.1:11434", "default_model": "gemma4:e4b", "tools": {}}
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid config JSON in {cfg_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Config JSON in {cfg_path} must be an object, got {type(data).__name__}.")
    return data


def check_environment(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Inspect external tools, optional models, Adobe DCP profiles, and configured LLM provider."""
    from .llm_client import check_provider_health

    cfg = cfg or load_config()
    tools_spec = [
        ("rawtherapee_cli", "RAWTHERAPEE_CLI", True),
        ("starnet", "STARNET_EXE", False),
        ("siril_cli", "SIRIL_CLI", False),
    ]
    tools: Dict[str, Any] = {}
    for key, env_key, required in tools_spec:
        exe = find_exe(cfg, key, env_key, default_tool_paths(key))
        tools[key] = {"found": bool(exe), "required": required, "path": exe or ""}

    u2netp = ROOT_DIR / "tools" / "models" / "u2netp.onnx"
    dcp_dir = adobe_dcp_dir()
    dcp_count = len(list(dcp_dir.glob("*.dcp"))) if dcp_dir.is_dir() else 0

    provider_info = check_provider_health(cfg)
    ollama_url = str(cfg.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
    default_model = str(provider_info.get("default_model") or cfg.get("default_model", "gemma4:e4b"))
    if provider_info["provider"] == "ollama":
        ollama: Dict[str, Any] = {
            "url": provider_info["base_url"],
            "reachable": provider_info["reachable"],
            "default_model": default_model,
            "model_installed": provider_info["model_installed"],
        }
    else:
        ollama = {"url": ollama_url, "reachable": False, "default_model": default_model, "model_installed": False}

    return {
        "config_source": str(DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.exists() else EXAMPLE_CONFIG_PATH),
        "tools": tools,
        "adobe_dcp_dir": {"path": str(dcp_dir), "dcp_count": dcp_count},
        "u2netp_onnx": {"path": str(u2netp), "found": u2netp.exists()},
        "provider": provider_info,
        "ollama": ollama,
        "ready_core": bool(tools["rawtherapee_cli"]["found"] and provider_info["ready"]),
    }


def find_exe(cfg: Dict[str, Any], cfg_key: str, env_key: str, fallbacks: Iterable[str]) -> Optional[str]:
    """Resolve an external CLI executable from env, config.json, known paths, or PATH."""
    env_val = os.environ.get(env_key)
    if env_val and Path(env_val).exists():
        return env_val
    cfg_val = (cfg.get("tools") or {}).get(cfg_key)
    if cfg_val and Path(cfg_val).exists():
        return str(cfg_val)
    for cand in fallbacks:
        if Path(cand).exists():
            return str(cand)
    return shutil.which(cfg_key)


def unload_ollama(ollama_url: str, model: Optional[str] = None) -> None:
    """Unload one or all active Ollama models from VRAM (keep_alive=0)."""
    base = ollama_url.rstrip("/")
    try:
        if model:
            requests.post(f"{base}/api/chat", json={"model": model, "messages": [], "keep_alive": 0}, timeout=15)
            return
        ps = requests.get(f"{base}/api/ps", timeout=5).json()
        for entry in ps.get("models", []) or []:
            name = entry.get("name") or entry.get("model")
            if name:
                requests.post(f"{base}/api/chat", json={"model": name, "messages": [], "keep_alive": 0}, timeout=15)
    except Exception:
        pass

