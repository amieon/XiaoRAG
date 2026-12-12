"""本地只读查看服务：只用标准库 http.server，无第三方依赖。

安全边界：客户端只能传“文档序号 + page_id”，不接受任何文件路径；
页图路径完全由产物里的 image_ref 推导，因此不存在路径穿越面。
"""
from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .loader import Discovery, build_view, list_documents, resolve_page_image

PAGE_HTML = Path(__file__).with_name("page.html")


class ViewerState:
    def __init__(self, discovery: Discovery) -> None:
        self.discovery = discovery
        self.documents = list_documents(discovery)
        self._views: dict[int, dict[str, Any]] = {}

    def view(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self.documents):
            raise KeyError("unknown_document_index")
        if index not in self._views:
            self._views[index] = build_view(self.discovery, self.documents[index]["path"])
        return self._views[index]

    def page_image(self, index: int, page_id: str) -> Path | None:
        view = self.view(index)
        document_path = Path(view["document_path"])
        for page in view["pages"]:
            if page.get("page_id") == page_id:
                return resolve_page_image(
                    document_path, page.get("image_ref"), [Path(view["parsed_root"])]
                )
        return None


def _handler(state: ViewerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "XiaoRAGInspection/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send(200, PAGE_HTML.read_bytes(), "text/html; charset=utf-8")
                    return
                if parsed.path == "/api/documents":
                    self._json(200, {"documents": state.documents})
                    return
                if parsed.path == "/api/document":
                    index = int(query.get("index", ["0"])[0])
                    self._json(200, state.view(index))
                    return
                if parsed.path == "/page":
                    index = int(query.get("index", ["0"])[0])
                    page_id = query.get("page", [""])[0]
                    path = state.page_image(index, page_id)
                    if path is None:
                        self._json(404, {"error": "page_image_not_found"})
                        return
                    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                    self._send(200, path.read_bytes(), content_type)
                    return
                self._json(404, {"error": "not_found"})
            except KeyError as error:
                self._json(404, {"error": str(error)})
            except (ValueError, OSError, json.JSONDecodeError) as error:
                self._json(400, {"error": type(error).__name__, "message": str(error)})

    return Handler


def serve(state: ViewerState, host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), _handler(state))
    print(f"查看器已启动： http://{host}:{port}/", flush=True)
    print("按 Ctrl+C 结束。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
