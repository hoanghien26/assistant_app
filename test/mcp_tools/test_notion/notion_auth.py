# notion_oauth_local.py
import secrets
import hashlib
import base64
import threading
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, quote
import httpx
from dotenv import load_dotenv
import os

load_dotenv()

CLIENT_ID = os.getenv("NOTION_CLIENT_ID")
CLIENT_SECRET = os.getenv("NOTION_CLIENT_SECRET")
REDIRECT_URI = "http://localhost:8080/callback"
AUTH_URL = "https://api.notion.com/v1/oauth/authorize"
TOKEN_URL = "https://api.notion.com/v1/oauth/token"

_auth_code = None
_state_expected = None
_done = threading.Event()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global _auth_code
        parsed = urlparse(self.path)

        if parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if parsed.path != "/callback":
            self.send_response(404)
            self.end_headers()
            return

        qs = parse_qs(parsed.query)
        code = qs.get("code", [None])[0]
        state = qs.get("state", [None])[0]

        if code and state == _state_expected:
            _auth_code = code
            body = b"<h1>OK! Quay lai terminal.</h1>"
            self.send_response(200)
        else:
            body = b"<h1>Loi: state hoac code khong hop le.</h1>"
            self.send_response(400)

        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        _done.set()

    def log_message(self, *args):
        pass


def _generate_pkce():
    v = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()
    c = base64.urlsafe_b64encode(hashlib.sha256(v.encode()).digest()).rstrip(b"=").decode()
    return v, c


def run_oauth_flow() -> dict:
    global _state_expected
    verifier, challenge = _generate_pkce()
    _state_expected = secrets.token_urlsafe(16)

    # 1. START SERVER TRƯỚC
    server = HTTPServer(("127.0.0.1", 8080), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print("Đang lắng nghe tại http://localhost:8080/callback ...")

    # 2. RỒI mở browser
    auth_url = (
        f"{AUTH_URL}?client_id={CLIENT_ID}"
        f"&response_type=code&owner=user"
        f"&redirect_uri={quote(REDIRECT_URI, safe='')}"
        f"&code_challenge={challenge}&code_challenge_method=S256"
        f"&state={_state_expected}"
    )
    print(f"Mở browser: {auth_url}")
    webbrowser.open(auth_url)

    # 3. Chờ callback
    if not _done.wait(timeout=180):
        server.shutdown()
        raise TimeoutError("Hết thời gian chờ callback")

    server.shutdown()

    # 4. Đổi code lấy token (Notion yêu cầu HTTP Basic Auth và JSON body)
    resp = httpx.post(
        TOKEN_URL,
        auth=(CLIENT_ID, CLIENT_SECRET),
        json={
            "grant_type": "authorization_code",
            "code": _auth_code,
            "redirect_uri": REDIRECT_URI,
            "code_verifier": verifier,
        },
        headers={
            "Content-Type": "application/json",
            "Notion-Version": "2022-06-28",
        },
    )
    if resp.is_error:
        print("Lỗi từ Notion API:", resp.status_code, resp.text)
    resp.raise_for_status()
    return resp.json()

if __name__ == "__main__":
    token = run_oauth_flow()
    print("Access token:", token["access_token"][:30], "...")
    print("Refresh token:", token.get("refresh_token", "N/A")[:30], "...")
    with open("token.txt", "w") as f:
        f.write(token["access_token"])
        f.write("\n")
        f.write(token.get("refresh_token", "N/A"))