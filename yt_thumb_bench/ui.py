from __future__ import annotations

import csv
import html
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from dotenv import load_dotenv

from .utils import now_run_id, read_jsonl

ROOT = Path.cwd()
JOBS: dict[str, dict] = {}
VIDEO_CSV_URL = "https://raw.githubusercontent.com/PlayingNumbers/YT_Dashboard_st/main/Aggregated_Metrics_By_Video.csv"
THUMB_CSV_URL = "https://raw.githubusercontent.com/PlayingNumbers/YT_Dashboard_st/main/Aggregated_Metrics_By_Country_And_Subscriber_Status.csv"

CSS = """
:root{--bg:#f5f5f1;--surface:#fff;--ink:#171713;--muted:#68685f;--line:#d9d9d1;--accent:#17624f;--soft:#eef5f1;--warn:#9b3d17}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:14px}
a{color:var(--accent);text-decoration-thickness:1px;text-underline-offset:2px}header{padding:22px 28px;background:var(--surface);border-bottom:1px solid var(--line)}
main{max-width:1100px;margin:0 auto;padding:22px 24px 48px;display:grid;gap:16px}h1{margin:0 0 4px;font-size:22px;letter-spacing:0}h2{margin:0 0 10px;font-size:16px}p{margin:0;color:var(--muted);line-height:1.5;max-width:78ch}
.topline{color:var(--muted)}.layout{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(280px,.8fr);gap:16px;align-items:start}.section{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:16px}
.dataset{display:grid;gap:12px}.sources{display:grid;gap:8px;margin:0;padding:0;list-style:none}.sources li{border-top:1px solid var(--line);padding:10px 0}.sources code{display:block;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.next{background:var(--soft);border-color:#c8ded5}.button-row{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}button,.button{border:0;border-radius:6px;min-height:36px;padding:9px 12px;background:var(--accent);color:#fff;font:inherit;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;justify-content:center}
.secondary{background:#ededE7;color:var(--ink);border:1px solid var(--line)}.status-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.status{border-top:1px solid var(--line);padding:10px 0 4px}.status b{display:block;font-size:18px}.status span,.muted{color:var(--muted)}
.list{display:grid;gap:8px}.item{display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-top:1px solid var(--line)}.item:first-child{border-top:0;padding-top:0}.item small{display:block;color:var(--muted);margin-top:2px}
.pill{color:var(--accent);background:var(--soft);border:1px solid #c8ded5;border-radius:999px;padding:3px 8px;white-space:nowrap}.pill.warn{color:var(--warn);background:#fff4ed;border-color:#edd3c3}
details{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px 14px}summary{cursor:pointer;font-weight:650}.advanced{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:14px}
form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;align-items:end;border-top:1px solid var(--line);padding-top:12px}label{display:grid;gap:5px;color:var(--muted);font-size:12px}input,select{width:100%;border:1px solid var(--line);border-radius:6px;padding:8px 9px;font:inherit;background:#fff;color:var(--ink);min-width:0}.full{grid-column:1/-1}
pre{margin:12px 0 0;min-height:160px;max-height:320px;overflow:auto;white-space:pre-wrap;word-break:break-word;background:#1c1c19;color:#f4f4ee;border-radius:8px;padding:12px;font-size:12px}
@media(max-width:860px){header{padding:18px}main{padding:16px}.layout,.advanced,form,.status-grid{grid-template-columns:1fr}}
"""


def _csv_rows(path: Path) -> str:
    if not path.exists():
        return "0"
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            return str(max(0, sum(1 for _ in csv.reader(f)) - 1))
    except Exception:
        return "error"


def _task_files() -> list[Path]:
    return sorted((ROOT / "data/tasks").glob("*.jsonl"))


def _run_dirs() -> list[Path]:
    runs = ROOT / "runs"
    return sorted([p for p in runs.iterdir() if p.is_dir()], reverse=True) if runs.exists() else []


def _task_count(path: Path) -> str:
    try:
        return str(len(read_jsonl(path)))
    except Exception:
        return "error"


def _openrouter_status() -> str:
    load_dotenv(ROOT / ".env")
    return "configured" if os.getenv("OPENROUTER_API_KEY") else "missing"


def _recommended_action() -> dict[str, str]:
    if not (ROOT / "data/processed/benchmark.csv").exists():
        return {"label": "Prepare public dataset", "action": "prepare", "body": "Download the public CSVs, join thumbnail links, download thumbnails, and write the processed benchmark CSV."}
    if not _task_files():
        return {"label": "Make image tasks", "action": "make-tasks", "body": "Create deterministic contact sheets and JSONL tasks from the processed dataset."}
    if not _run_dirs():
        return {"label": "Run benchmark", "action": "run", "body": "Call the models listed in models.txt through OpenRouter. This is the first cost-incurring step."}
    latest = _run_dirs()[0]
    if not (latest / "model_scores.csv").exists() or not (latest / "report.html").exists():
        return {"label": "Score latest run", "action": "score-report", "body": f"Score and report the latest run: {latest.name}."}
    return {"label": "Open latest report", "action": "open-report", "body": f"The latest run has a report: {latest.name}."}


def _task_options() -> str:
    files = _task_files()
    if not files:
        return '<option value="data/tasks/tasks_seed42_k6_n50.jsonl">data/tasks/tasks_seed42_k6_n50.jsonl</option>'
    return "\n".join(f'<option value="{html.escape(str(p))}">{html.escape(str(p.relative_to(ROOT)))}</option>' for p in files)


def _run_options() -> str:
    return "\n".join(f'<option value="{html.escape(str(p))}">{html.escape(p.name)}</option>' for p in _run_dirs())


def _action_button(action: dict[str, str]) -> str:
    if action["action"] == "open-report":
        report = _run_dirs()[0] / "report.html"
        return f'<a class="button" href="/file/{html.escape(str(report.relative_to(ROOT)))}">Open latest report</a>'
    return f'<form method="post" action="/action/{action["action"]}" style="display:block;border:0;padding:0"><button type="submit">{html.escape(action["label"])}</button></form>'


def _html_page(selected_job: str | None = None) -> bytes:
    selected_job = selected_job or (next(reversed(JOBS), "") if JOBS else "")
    selected = JOBS.get(selected_job)
    tasks = _task_files()
    runs = _run_dirs()
    action = _recommended_action()
    task_items = "".join(
        f'<div class="item"><div><b>{html.escape(p.name)}</b><small>{html.escape(str(p.relative_to(ROOT)))}</small></div><span class="pill">{_task_count(p)} tasks</span></div>'
        for p in tasks[:6]
    ) or "<p>No task files yet.</p>"
    run_items = "".join(
        f'<div class="item"><div><b>{html.escape(p.name)}</b><small>{"report ready" if (p / "report.html").exists() else "not scored yet"}</small></div>'
        + (f'<a class="button secondary" href="/file/{html.escape(str((p / "report.html").relative_to(ROOT)))}">Open</a>' if (p / "report.html").exists() else '<span class="pill warn">pending</span>')
        + "</div>"
        for p in runs[:6]
    ) or "<p>No runs yet.</p>"
    job_rows = "".join(
        f'<div class="item"><div><b>{html.escape(job["label"])}</b><small>{html.escape(job_id)}</small></div><a class="button secondary" href="/?job={html.escape(job_id)}">Log</a></div>'
        for job_id, job in reversed(JOBS.items())
    )
    output = selected["output"] if selected else "No commands launched from this UI yet."
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="5"><title>yt-thumbnail-ctr-bench</title><style>{CSS}</style></head>
<body>
<header><h1>yt-thumbnail-ctr-bench</h1><div class="topline">Public YouTube Studio CTR benchmark for thumbnail-ranking vision models.</div></header>
<main>
  <section class="layout">
    <div class="section dataset">
      <h2>Dataset</h2>
      <p>This benchmark uses the public PlayingNumbers / Ken Jee YouTube analytics export. The video metrics CSV provides impressions and actual YouTube Studio impressions CTR. The thumbnail CSV provides thumbnail URLs joined by video ID.</p>
      <ul class="sources">
        <li><a href="{VIDEO_CSV_URL}">Video-level analytics CSV</a><code>Aggregated_Metrics_By_Video.csv</code></li>
        <li><a href="{THUMB_CSV_URL}">Thumbnail-link CSV</a><code>Aggregated_Metrics_By_Country_And_Subscriber_Status.csv</code></li>
      </ul>
      <p>This is not same-video A/B test data. Titles, topics, publish timing, and audience all influence CTR, so the image-only benchmark measures predictive ranking against real CTR rather than causal thumbnail lift.</p>
    </div>
    <div class="section next">
      <h2>Next step</h2>
      <p>{html.escape(action["body"])}</p>
      <div class="button-row">{_action_button(action)}</div>
    </div>
  </section>
  <section class="section">
    <h2>Current status</h2>
    <div class="status-grid">
      <div class="status"><b>{html.escape(_csv_rows(ROOT / "data/processed/benchmark.csv"))}</b><span>processed rows</span></div>
      <div class="status"><b>{len(tasks)}</b><span>task files</span></div>
      <div class="status"><b>{len(runs)}</b><span>run directories</span></div>
      <div class="status"><b>{html.escape(_openrouter_status())}</b><span>OpenRouter key</span></div>
    </div>
  </section>
  <section class="layout">
    <div class="section"><h2>Tasks</h2><div class="list">{task_items}</div></div>
    <div class="section"><h2>Runs</h2><div class="list">{run_items}</div></div>
  </section>
  <details>
    <summary>Advanced command controls</summary>
    <div class="advanced">
      <form method="post" action="/action/prepare"><label>Minimum impressions <input name="min_impressions" value="0"></label><label>Force download <select name="force_download"><option value="">no</option><option value="1">yes</option></select></label><button class="full" type="submit">Prepare Data</button></form>
      <form method="post" action="/action/make-tasks"><label>Set size <input name="set_size" value="6"></label><label>Number of tasks <input name="num_tasks" value="50"></label><label>Seed <input name="seed" value="42"></label><label>Min impressions <input name="min_impressions" value="1000"></label><button class="full" type="submit">Make Tasks</button></form>
      <form method="post" action="/action/run"><label>Tasks <select name="tasks">{_task_options()}</select></label><label>Models file <input name="models_file" value="models.txt"></label><label>Out dir <input name="out_dir" placeholder="runs/{now_run_id()}"></label><label>Max tokens <input name="max_tokens" value="1500"></label><button class="full" type="submit">Run Benchmark</button></form>
      <form method="post" action="/action/score-report"><label>Run <select name="run_dir">{_run_options()}</select></label><label>Tie epsilon <input name="tie_epsilon" value="0.10"></label><button class="full" type="submit">Score + Report</button></form>
    </div>
  </details>
  <details><summary>Command log</summary><div class="list" style="margin:12px 0">{job_rows}</div><pre>{html.escape(output)}</pre></details>
</main>
</body></html>""".encode("utf-8")


def _launch_job(label: str, cmd: list[str]) -> str:
    job_id = f"job-{int(time.time())}-{len(JOBS) + 1}"
    JOBS[job_id] = {"label": label, "cmd": cmd, "output": "$ " + " ".join(cmd) + "\n", "running": True, "exit_code": None}

    def run() -> None:
        try:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert process.stdout is not None
            for line in process.stdout:
                JOBS[job_id]["output"] += line
            JOBS[job_id]["exit_code"] = process.wait()
            JOBS[job_id]["output"] += f"\n[exit {JOBS[job_id]['exit_code']}]\n"
        except Exception as exc:
            JOBS[job_id]["output"] += f"\n[ui error] {exc}\n"
            JOBS[job_id]["exit_code"] = -1
        finally:
            JOBS[job_id]["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return job_id


def _post_fields(handler: BaseHTTPRequestHandler) -> dict[str, str]:
    length = int(handler.headers.get("Content-Length", "0"))
    parsed = parse_qs(handler.rfile.read(length).decode("utf-8"))
    return {k: v[0] for k, v in parsed.items() if v}


class UIHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/file/"):
            rel = unquote(parsed.path.removeprefix("/file/"))
            path = (ROOT / rel).resolve()
            if not str(path).startswith(str(ROOT.resolve())) or not path.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8" if path.suffix == ".html" else "application/octet-stream")
            self.end_headers()
            self.wfile.write(path.read_bytes())
            return
        selected = parse_qs(parsed.query).get("job", [None])[0]
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(_html_page(selected))

    def do_POST(self) -> None:
        fields = _post_fields(self)
        action = urlparse(self.path).path.removeprefix("/action/")
        py = sys.executable
        if action == "prepare":
            cmd = [py, "-m", "yt_thumb_bench.cli", "prepare", "--min-impressions", fields.get("min_impressions", "0")]
            if fields.get("force_download"):
                cmd.append("--force-download")
            job_id = _launch_job("Prepare public dataset", cmd)
        elif action == "make-tasks":
            cmd = [py, "-m", "yt_thumb_bench.cli", "make-tasks", "--set-size", fields.get("set_size", "6"), "--num-tasks", fields.get("num_tasks", "50"), "--seed", fields.get("seed", "42"), "--min-impressions", fields.get("min_impressions", "1000")]
            job_id = _launch_job("Make image tasks", cmd)
        elif action == "run":
            cmd = [py, "-m", "yt_thumb_bench.cli", "run", "--tasks", fields.get("tasks", "data/tasks/tasks_seed42_k6_n50.jsonl"), "--models-file", fields.get("models_file", "models.txt"), "--max-tokens", fields.get("max_tokens", "1500"), "--resume"]
            if fields.get("out_dir", "").strip():
                cmd.extend(["--out-dir", fields["out_dir"].strip()])
            job_id = _launch_job("Run benchmark", cmd)
        elif action == "score-report":
            run_dir = fields.get("run_dir") or (str(_run_dirs()[0]) if _run_dirs() else "")
            if not run_dir:
                self.send_error(HTTPStatus.BAD_REQUEST, "No run selected")
                return
            job_id = _launch_job("Score run", [py, "-m", "yt_thumb_bench.cli", "score", "--run-dir", run_dir, "--tie-epsilon", fields.get("tie_epsilon", "0.10")])
            _launch_job("Generate report", [py, "-m", "yt_thumb_bench.cli", "report", "--run-dir", run_dir])
        else:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", f"/?job={job_id}")
        self.end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        print(fmt % args)


def start_ui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    server = ThreadingHTTPServer((host, port), UIHandler)
    url = f"http://{host}:{port}"
    print(f"Serving yt-thumbnail-ctr-bench UI at {url}")
    if open_browser:
        webbrowser.open(url)
    server.serve_forever()
