"""Run the On Record fact-checking desk on the loopback interface."""

import argparse
import json
import socket
import threading
import webbrowser
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import gemini
import react_agent
from archive import get_archive
from article_fetch import ArticleError
from checker import check_submission, semantic_available
from similarity import similarity_available


WEB = Path(__file__).resolve().parent / "web"
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "application/javascript")}


class LocalServer(ThreadingHTTPServer):
    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            # Windows SO_REUSEADDR allows another server to claim the same port.
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "OnRecord/1.4"

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def _send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code, data):
        self._send(code, "application/json", json.dumps(data).encode())

    def _local_host(self):
        port = self.server.server_port
        valid = {"127.0.0.1", "localhost", f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "").lower() not in valid:
            self._json(HTTPStatus.FORBIDDEN, {"error": "Open the app using its local address."})
            return False
        return True

    def do_GET(self):
        if not self._local_host():
            return
        if self.path == "/api/status":
            providers = react_agent.available_providers()
            self._json(HTTPStatus.OK, {"version": self.server_version, "gemini": providers["gemini"],
                                       "gemini_session_verified": gemini.session_verified(), "semantic": semantic_available(),
                                       "similarity": similarity_available(),
                                       "react": providers["groq"], "react_providers": providers,
                                       "replay_claim": react_agent.DEMO_CLAIM,
                                       "archive_count": len(get_archive().rows)})
            return
        asset = ASSETS.get(self.path)
        if asset:
            filename, content_type = asset
            self._send(HTTPStatus.OK, content_type, (WEB / filename).read_bytes())
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})

    def do_POST(self):
        if not self._local_host():
            return
        if self.path not in ("/api/check", "/api/gemini-key"):
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Send an application/json request."})
            return
        if self.path == "/api/gemini-key" and self.headers.get("Origin") != "http://" + self.headers["Host"]:
            self._json(HTTPStatus.FORBIDDEN, {"error": "Use the Gemini settings on the local app page."})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= (2048 if self.path == "/api/gemini-key" else 500_000):
                raise ValueError("Invalid request length.")
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError, RecursionError) as err:
                raise ValueError("The request must contain valid UTF-8 JSON.") from err
            if self.path == "/api/gemini-key":
                if not isinstance(payload, dict) or set(payload) != {"key"}:
                    raise ValueError("Enter a Gemini API key.")
                model = gemini.connect_session(payload["key"])
                result = {"configured": gemini.configured(), "verified": model is not None, "model": model}
            else:
                result = check_submission(payload)
        except ArticleError as err:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(err), "code": "article_fetch_failed"})
        except ValueError as err:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
        except gemini.ModelUnavailable as err:
            self._json(HTTPStatus.BAD_GATEWAY, {"error": str(err)})
        except TimeoutError:
            self._json(HTTPStatus.REQUEST_TIMEOUT, {"error": "Reading the request timed out."})
        else:
            self._json(HTTPStatus.OK, result)

    def log_message(self, *_):
        # Article URLs and submitted text are kept out of the server log.
        pass


def running_here(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        return (response.status == HTTPStatus.OK
                and response.getheader("Server", "").startswith(RequestHandler.server_version + " "))
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def open_browser(url):
    try:
        if webbrowser.open(url):
            return True
    except (OSError, webbrowser.Error):
        pass
    print(f"Open {url} in your browser.", flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the default browser")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Port must be between 0 and 65535.")
    # An older release can still occupy the default port. Reuse this release
    # on a nearby port before opening another session.
    ports = [args.port]
    if args.open and args.port:
        ports = [*range(args.port, min(args.port + 4, 65536)), 0]
        for port in ports[:-1]:
            if running_here(port):
                url = f"http://127.0.0.1:{port}"
                print(f"On Record is already running at {url}", flush=True)
                return 0 if open_browser(url) else 1
    for port in ports:
        try:
            server = LocalServer(("127.0.0.1", port), RequestHandler)
            break
        except OSError as err:
            if port == ports[-1]:
                parser.exit(1, f"Could not start the local server: {err}. Try --port 0.\n")
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"On Record is running at {url}", flush=True)
    if args.open:
        threading.Timer(.25, open_browser, args=(url,)).start()
    try:
        with server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
