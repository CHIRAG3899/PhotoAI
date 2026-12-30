"""Lightweight local Keeper Picker UI for reviewing PhotoAI outputs without deleting originals.

Generates a standalone `<out_dir>/picker.html` (grouping 5 styles per normal photo and `_BEST.jpg`
astro renders) and optionally serves a loopback-only (`127.0.0.1`) HTTP API that safely copies
selected favorites into `<out_dir>/keepers/`.
"""

from __future__ import annotations

import datetime
import html
import http.server
import json
import os
import re
import shutil
import threading
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Tuple

_IMG_EXTS = {".jpg", ".jpeg"}
_NORM_RE = re.compile(r"^(.+)_([1-9])_([A-Za-z0-9_-]+)$")
_KEEP_HEADER = "X-PhotoAI-Picker"
_SAFE_NAME_RE = re.compile(r"^[^/\\\x00]+$")


def _classify_filename(fname: str) -> Tuple[str, str, str, int]:
    """Return (group_key, kind['normal'|'astro'], label, sort_order) for a PhotoAI output filename."""
    stem = Path(fname).stem
    if stem.endswith("_BEST"):
        return stem[:-5], "astro", "Best Astro", 0
    m = _NORM_RE.match(stem)
    if m:
        base, idx_s, slug = m.group(1), m.group(2), m.group(3)
        return base, "normal", slug.replace("_", " ").strip().title(), int(idx_s)
    return stem, "other", stem, 0


def scan_outputs(out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Path], set[str]]:
    """Scan `<out_dir>` (non-recursive, excluding `keepers/`) and return grouped entries + allowlist."""
    root = out_dir.resolve()
    keepers_dir = root / "keepers"
    existing_keepers = {
        p.name for p in keepers_dir.iterdir()
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in _IMG_EXTS
    } if keepers_dir.is_dir() else set()

    groups_map: Dict[str, Dict[str, Any]] = {}
    allowlist: Dict[str, Path] = {}
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.is_symlink() or p.suffix.lower() not in _IMG_EXTS:
            continue
        if p.parent.resolve() != root or not _SAFE_NAME_RE.match(p.name):
            continue
        gkey, kind, label, order = _classify_filename(p.name)
        allowlist[p.name] = p.resolve()
        grp = groups_map.setdefault(gkey, {"id": gkey, "kind": kind, "items": []})
        grp["items"].append({
            "file": p.name,
            "label": label,
            "order": order,
            "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 2),
            "kept": p.name in existing_keepers,
        })

    groups = []
    for grp in groups_map.values():
        grp["items"].sort(key=lambda x: (x["order"], x["file"]))
        groups.append(grp)
    groups.sort(key=lambda g: (0 if g["kind"] == "normal" else 1, g["id"]))
    return groups, allowlist, existing_keepers


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside a `<script type="application/json">` tag."""
    return json.dumps(obj).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def build_picker_html(groups: List[Dict[str, Any]], title: str = "PhotoAI Keeper Picker", serve_mode: bool = False) -> str:
    """Build a self-contained HTML gallery using DOM textContent (no innerHTML with filenames)."""
    payload = _safe_json_for_script({"groups": groups, "serve_mode": serve_mode})
    safe_title = html.escape(title)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title>
<style>
  :root {{ --bg:#0d1015; --card:#161b24; --line:#283142; --fg:#e8edf5; --muted:#95a1b5; --ok:#22c55e; --bad:#ef4444; --acc:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Segoe UI,system-ui,sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ position:sticky; top:0; z-index:20; background:#0d1015ee; backdrop-filter:blur(8px); border-bottom:1px solid var(--line); padding:12px 18px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }}
  header h1 {{ margin:0; font-size:17px; font-weight:600; margin-right:auto; }}
  .pill {{ border:1px solid var(--line); background:var(--card); color:var(--fg); padding:6px 11px; border-radius:6px; cursor:pointer; font-size:13px; }}
  .pill.active {{ border-color:var(--acc); color:var(--acc); }}
  .btn-save {{ background:var(--ok); color:#052e16; border:none; font-weight:600; padding:7px 14px; border-radius:6px; cursor:pointer; font-size:13px; }}
  .status {{ font-size:13px; color:var(--muted); }}
  main {{ max-width:1680px; margin:0 auto; padding:16px; display:flex; flex-direction:column; gap:18px; }}
  .group {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px; }}
  .ghead {{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom:10px; gap:8px; }}
  .ghead h2 {{ margin:0; font-size:14px; font-weight:600; word-break:break-all; }}
  .badge {{ font-size:11px; padding:2px 7px; border-radius:999px; background:#1e293b; color:var(--muted); text-transform:uppercase; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:10px; }}
  .card {{ border:2px solid var(--line); border-radius:8px; overflow:hidden; background:#0b0e13; display:flex; flex-direction:column; }}
  .card.kept {{ border-color:var(--ok); box-shadow:0 0 0 1px #22c55e55; }}
  .card.rejected {{ opacity:0.35; border-color:var(--bad); }}
  .card img {{ width:100%; aspect-ratio:4/3; object-fit:cover; display:block; cursor:zoom-in; background:#090b10; }}
  .meta {{ padding:8px; display:flex; justify-content:space-between; align-items:center; gap:6px; }}
  .lbl {{ font-size:12px; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .sub {{ font-size:11px; color:var(--muted); }}
  .acts {{ display:flex; gap:4px; flex-shrink:0; }}
  .acts button {{ border:1px solid var(--line); background:#18202c; color:var(--fg); border-radius:5px; padding:4px 8px; font-size:12px; cursor:pointer; }}
  .acts button.k.on {{ background:var(--ok); color:#052e16; border-color:var(--ok); font-weight:700; }}
  .acts button.r.on {{ background:var(--bad); color:#fff; border-color:var(--bad); font-weight:700; }}
  #modal {{ position:fixed; inset:0; background:#000000e6; display:none; align-items:center; justify-content:center; z-index:50; padding:18px; }}
  #modal.open {{ display:flex; }}
  #modal img {{ max-width:96vw; max-height:92vh; object-fit:contain; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <button class="pill active" data-filter="all">All</button>
  <button class="pill" data-filter="normal">Normal</button>
  <button class="pill" data-filter="astro">Astro</button>
  <button class="pill" data-filter="kept">Kept</button>
  <span class="status" id="stats"></span>
  <button class="btn-save" id="saveBtn">Copy Keepers</button>
</header>
<main id="app"></main>
<div id="modal"><img id="modalImg" alt="Preview"></div>
<script id="pickerData" type="application/json">{payload}</script>
<script>
(() => {{
  const data = JSON.parse(document.getElementById('pickerData').textContent);
  const state = new Map();
  let filter = 'all';
  for (const g of data.groups) {{
    for (const it of g.items) {{
      state.set(it.file, it.kept ? 'keep' : 'none');
    }}
  }}
  const app = document.getElementById('app');
  const stats = document.getElementById('stats');
  const modal = document.getElementById('modal');
  const modalImg = document.getElementById('modalImg');
  modal.addEventListener('click', () => modal.classList.remove('open'));
  document.addEventListener('keydown', (e) => {{ if (e.key === 'Escape') modal.classList.remove('open'); }});

  function imgSrc(file) {{
    return data.serve_mode ? '/img/' + encodeURIComponent(file) : encodeURIComponent(file);
  }}

  function keptList() {{
    const out = [];
    for (const [f, s] of state.entries()) if (s === 'keep') out.push(f);
    return out;
  }}

  function render() {{
    app.textContent = '';
    let shown = 0;
    for (const g of data.groups) {{
      if (filter === 'normal' && g.kind !== 'normal') continue;
      if (filter === 'astro' && g.kind !== 'astro') continue;
      const items = g.items.filter(it => filter !== 'kept' || state.get(it.file) === 'keep');
      if (!items.length) continue;
      shown += items.length;
      const sec = document.createElement('section');
      sec.className = 'group';
      const head = document.createElement('div');
      head.className = 'ghead';
      const h2 = document.createElement('h2');
      h2.textContent = g.id;
      const badge = document.createElement('span');
      badge.className = 'badge';
      badge.textContent = g.kind + ' (' + items.length + ')';
      head.append(h2, badge);
      const grid = document.createElement('div');
      grid.className = 'grid';
      for (const it of items) {{
        const st = state.get(it.file);
        const card = document.createElement('div');
        card.className = 'card' + (st === 'keep' ? ' kept' : st === 'reject' ? ' rejected' : '');
        const img = document.createElement('img');
        img.loading = 'lazy';
        img.src = imgSrc(it.file);
        img.alt = it.label;
        img.addEventListener('click', () => {{
          modalImg.src = imgSrc(it.file);
          modal.classList.add('open');
        }});
        const meta = document.createElement('div');
        meta.className = 'meta';
        const info = document.createElement('div');
        info.style.minWidth = '0';
        const lbl = document.createElement('div');
        lbl.className = 'lbl';
        lbl.textContent = it.label;
        const sub = document.createElement('div');
        sub.className = 'sub';
        sub.textContent = it.size_mb + ' MB';
        info.append(lbl, sub);
        const acts = document.createElement('div');
        acts.className = 'acts';
        const bk = document.createElement('button');
        bk.className = 'k' + (st === 'keep' ? ' on' : '');
        bk.textContent = 'Keep';
        bk.addEventListener('click', () => {{
          state.set(it.file, state.get(it.file) === 'keep' ? 'none' : 'keep');
          render();
        }});
        const br = document.createElement('button');
        br.className = 'r' + (st === 'reject' ? ' on' : '');
        br.textContent = 'Skip';
        br.addEventListener('click', () => {{
          state.set(it.file, state.get(it.file) === 'reject' ? 'none' : 'reject');
          render();
        }});
        acts.append(bk, br);
        meta.append(info, acts);
        card.append(img, meta);
        grid.append(card);
      }}
      sec.append(head, grid);
      app.append(sec);
    }}
    stats.textContent = keptList().length + ' kept / ' + shown + ' shown';
  }}

  document.querySelectorAll('.pill').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('.pill').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      filter = btn.dataset.filter;
      render();
    }});
  }});

  document.getElementById('saveBtn').addEventListener('click', async () => {{
    const keep = keptList();
    if (!data.serve_mode) {{
      const blob = new Blob([JSON.stringify({{keep}}, null, 2)], {{type:'application/json'}});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'keepers_list.json';
      a.click();
      return;
    }}
    try {{
      const r = await fetch('/api/keep', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json', '{_KEEP_HEADER}': '1'}},
        body: JSON.stringify({{keep}}),
      }});
      const res = await r.json();
      stats.textContent = r.ok ? ('Copied ' + res.copied + ' keeper(s) to keepers/') : ('Error: ' + (res.error || r.status));
    }} catch (err) {{
      stats.textContent = 'Save error: ' + err;
    }}
  }});

  render();
}})();
</script>
</body>
</html>
"""


def copy_keepers(out_dir: Path, keep_names: List[str], allowlist: Dict[str, Path]) -> Dict[str, Any]:
    """Safely copy allowlisted keeper JPEGs into `<out_dir>/keepers/` (zero deletes, atomic replace)."""
    root = out_dir.resolve()
    keepers_dir = (root / "keepers").resolve()
    if keepers_dir.parent != root:
        raise ValueError("Invalid keepers destination.")
    keepers_dir.mkdir(parents=True, exist_ok=True)

    copied, skipped, rejected = 0, 0, []
    valid_list: List[str] = []
    for raw in keep_names:
        if not isinstance(raw, str) or not _SAFE_NAME_RE.match(raw) or ".." in raw:
            rejected.append(str(raw)[:64])
            continue
        src = allowlist.get(raw)
        if src is None or not src.is_file() or src.is_symlink() or src.resolve().parent != root:
            rejected.append(raw)
            continue
        dst = (keepers_dir / raw).resolve()
        if dst.parent != keepers_dir or dst.is_symlink():
            rejected.append(raw)
            continue
        valid_list.append(raw)
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            skipped += 1
            continue
        tmp = dst.with_name(f".{dst.name}.tmp")
        try:
            shutil.copy2(str(src), str(tmp))
            os.replace(str(tmp), str(dst))
            copied += 1
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    manifest = {
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(root),
        "keepers": sorted(set(valid_list)),
    }
    m_path = keepers_dir / "manifest.json"
    m_tmp = m_path.with_name(".manifest.json.tmp")
    m_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(str(m_tmp), str(m_path))
    return {"copied": copied, "already_kept": skipped, "rejected": rejected, "keepers_dir": str(keepers_dir)}


def write_picker(out_dir: str | Path, serve_mode: bool = False) -> Dict[str, Any]:
    """Generate standalone `<out_dir>/picker.html` and return summary counts."""
    root = Path(out_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Output directory not found: {root}")
    groups, allowlist, existing = scan_outputs(root)
    html_text = build_picker_html(groups, title=f"PhotoAI Picker — {root.name}", serve_mode=serve_mode)
    out_html = root / "picker.html"
    tmp = out_html.with_name(".picker.html.tmp")
    tmp.write_text(html_text, encoding="utf-8")
    os.replace(str(tmp), str(out_html))
    return {
        "picker_html": str(out_html),
        "groups": len(groups),
        "images": len(allowlist),
        "already_kept": len(existing),
    }


def _make_handler(out_dir: Path, port: int, allowlist: Dict[str, Path]):
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    # Swap reference atomically so concurrent /img/ threads never observe an empty cleared dict.
    state: Dict[str, Dict[str, Path]] = {"allowlist": dict(allowlist)}

    class PickerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _valid_host(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            return (not host) or (host in allowed_hosts)

        def _sec_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'",
            )

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._sec_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if not self._valid_host():
                self._send_json(403, {"error": "disallowed host"})
                return
            path = urllib.parse.urlsplit(self.path).path
            if path in {"/", "/picker.html"}:
                fresh_groups, fresh_allow, _ = scan_outputs(out_dir)
                state["allowlist"] = fresh_allow
                page_bytes = build_picker_html(fresh_groups, title=f"PhotoAI Picker — {out_dir.name}", serve_mode=True).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(page_bytes)))
                self._sec_headers()
                self.end_headers()
                self.wfile.write(page_bytes)
                return
            if path.startswith("/img/"):
                fname = urllib.parse.unquote(path[5:])
                src = state["allowlist"].get(fname)
                if src is None or not _SAFE_NAME_RE.match(fname) or ".." in fname or not src.is_file() or src.is_symlink():
                    self._send_json(404, {"error": "not found"})
                    return
                if src.resolve().parent != out_dir.resolve():
                    self._send_json(403, {"error": "forbidden"})
                    return
                try:
                    file_size = src.stat().st_size
                    fh = src.open("rb")
                except OSError:
                    self._send_json(404, {"error": "not found"})
                    return
                with fh:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "private, max-age=3600")
                    self.send_header("Content-Length", str(file_size))
                    self._sec_headers()
                    self.end_headers()
                    shutil.copyfileobj(fh, self.wfile, length=65536)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._valid_host():
                self._send_json(403, {"error": "disallowed host"})
                return
            if urllib.parse.urlsplit(self.path).path != "/api/keep":
                self._send_json(404, {"error": "not found"})
                return
            if self.headers.get(_KEEP_HEADER) != "1":
                self._send_json(403, {"error": "missing picker header"})
                return
            origin = self.headers.get("Origin")
            if origin and origin not in allowed_origins:
                self._send_json(403, {"error": "disallowed origin"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "bad content-length"})
                return
            if length < 0 or length > 262144:
                self._send_json(413, {"error": "payload too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                keep = body.get("keep") if isinstance(body, dict) else None
                if not isinstance(keep, list) or len(keep) > 5000:
                    self._send_json(422, {"error": "expected keep list"})
                    return
                res = copy_keepers(out_dir, keep, state["allowlist"])
                self._send_json(200, res)
            except Exception:
                self._send_json(400, {"error": "invalid request"})

    return PickerHandler


def serve_picker(out_dir: str | Path, port: int = 8765, open_browser: bool = True) -> None:
    """Write standalone `picker.html` and serve loopback-only `127.0.0.1` picker API until Ctrl+C."""
    root = Path(out_dir).resolve()
    write_picker(root, serve_mode=False)
    _, allowlist, _ = scan_outputs(root)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", int(port)), _make_handler(root, int(port), allowlist))
    bound_port = int(server.server_address[1])
    if int(port) == 0:
        server.RequestHandlerClass = _make_handler(root, bound_port, allowlist)
    url = f"http://127.0.0.1:{bound_port}/"
    print(f"PhotoAI Picker running at {url} (Ctrl+C to stop; copies keepers to {root / 'keepers'})", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
