import threading
import urllib.request
from http.server import ThreadingHTTPServer

from yt_thumb_bench.ui import UIHandler, _html_page, _task_count


def test_task_count_reads_jsonl(tmp_path):
    jsonl = tmp_path / "test.jsonl"
    jsonl.write_text('{"a": 1}\n{"b": 2}\n', encoding="utf-8")
    assert _task_count(jsonl) == "2"


def test_html_page_contains_dataset_and_next_step():
    html = _html_page().decode("utf-8")
    assert "Dataset" in html
    assert "PlayingNumbers" in html
    assert "Next step" in html
    assert "Advanced command controls" in html


def test_ui_root_serves_html():
    server = ThreadingHTTPServer(("127.0.0.1", 0), UIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        response = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5)
        body = response.read().decode("utf-8")
        assert response.status == 200
        assert "yt-thumbnail-ctr-bench" in body
    finally:
        server.shutdown()
        server.server_close()
