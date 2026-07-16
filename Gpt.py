#!/usr/bin/env python3
"""
NVIDIA Nemotron-3 Super 120B Chat Client
========================================
- Auto-captures nv-captcha-token via browser network interception
- Saves session to disk (~/.nemotron_session.json)
- Auto-refreshes token on 401/403
- Replicates exact request from captured traffic

Install deps:
    pip install requests playwright
    playwright install chromium

Usage:
    python nemotron_chat.py --auto          # First time: captures token automatically
    python nemotron_chat.py                 # Uses saved session
    python nemotron_chat.py --token <jwt>   # Manual mode
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, Optional

import requests

# -----------------------------------------------------------------------------
# Optional Playwright for auto-capture
# -----------------------------------------------------------------------------
try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:
    HAS_PLAYWRIGHT = False

SESSION_FILE = Path.home() / ".nemotron_session.json"


# =============================================================================
# 1. BROWSER TOKEN INTERCEPTOR
# =============================================================================
class TokenInterceptor:
    """
    Opens build.nvidia.com playground and intercepts the outgoing POST request
    to api.ngc.nvidia.com to steal the nv-captcha-token + cookies.
    """

    PLAYGROUND = "https://build.nvidia.com/nvidia/nemotron-3-super-120b-a12b/playground"
    TARGET_HOST = "api.ngc.nvidia.com"

    def __init__(self):
        self.token: Optional[str] = None
        self.cookies: Optional[str] = None

    def _make_route_handler(self, context):
        def handler(route, request):
            if self.TARGET_HOST in request.url and request.method == "POST":
                headers = request.headers
                if "nv-captcha-token" in headers:
                    self.token = headers["nv-captcha-token"]
                    # Capture all cookies from browser context
                    cookie_list = context.cookies()
                    self.cookies = "; ".join(
                        f"{c['name']}={c['value']}" for c in cookie_list
                    )
                    print(f"\n[+] Token captured: {len(self.token)} chars")
                    print(f"[+] Cookies captured: {len(self.cookies)} chars")
            route.continue_()
        return handler

    def capture(self, timeout: int = 180) -> Dict[str, str]:
        if not HAS_PLAYWRIGHT:
            print("\n[!] Playwright not installed. Run:")
            print("    pip install playwright")
            print("    playwright install chromium\n")
            sys.exit(1)

        print("[*] Launching Chromium...")
        print("[*] Go to the playground, solve the captcha if asked,")
        print("[*] and send any test message. Token will auto-capture.\n")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
            context = browser.new_context(
                viewport={"width": 1280, "height": 900},
                user_agent=(
                    "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/139.0.0.0 Mobile Safari/537.36"
                ),
            )
            page = context.new_page()
            page.route("**/*", self._make_route_handler(context))
            page.goto(self.PLAYGROUND)

            deadline = time.time() + timeout
            try:
                while time.time() < deadline:
                    if self.token:
                        break
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
            finally:
                browser.close()

        if not self.token:
            raise RuntimeError(
                "Token capture failed. Did you send a message in the browser?"
            )

        return {"token": self.token, "cookies": self.cookies}


# =============================================================================
# 2. CHAT CLIENT
# =============================================================================
class NemotronClient:
    ENDPOINT = (
        "https://api.ngc.nvidia.com/v2/predict/models/"
        "qc69jvmznzxy/nemotron-3-super-120b-a12b"
    )
    FUNCTION_ID = "ac74040f-9fc9-4c5e-ac74-279ba5161d69"

    def __init__(
        self,
        token: Optional[str] = None,
        cookies: Optional[str] = None,
        auto: bool = False,
    ):
        self.auto = auto
        self.session = requests.Session()

        # Load saved session
        saved = self._load_session()

        # Priority: explicit args > saved session
        self.token = token or saved.get("token")
        self.cookies = cookies or saved.get("cookies")

        # Auto-capture if nothing available
        if auto and not self.token:
            self._refresh_via_browser()

        if not self.token:
            print("\n[!] No nv-captcha-token available.")
            print("    Use --auto  OR  --token <jwt>")
            sys.exit(1)

        self._apply_headers()

    # -------------------------------------------------------------------------
    def _apply_headers(self):
        h = {
            "Host": "api.ngc.nvidia.com",
            "sec-ch-ua": '"Chromium";v="139", "Not;A=Brand";v="99"',
            "nv-function-id": self.FUNCTION_ID,
            "nv-captcha-token": self.token,
            "sec-ch-ua-mobile": "?1",
            "user-agent": (
                "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/139.0.0.0 Mobile Safari/537.36"
            ),
            "content-type": "application/json",
            "accept": "text/event-stream",
            "sec-ch-ua-platform": '"Android"',
            "origin": "https://build.nvidia.com",
            "sec-fetch-site": "same-site",
            "sec-fetch-mode": "cors",
            "sec-fetch-dest": "empty",
            "referer": "https://build.nvidia.com/",
            "accept-encoding": "gzip, deflate, br",
            "accept-language": "en-US,en;q=0.9",
        }
        self.session.headers.update(h)
        if self.cookies:
            self.session.headers["Cookie"] = self.cookies

    # -------------------------------------------------------------------------
    def _load_session(self) -> Dict:
        if SESSION_FILE.exists():
            try:
                return json.loads(SESSION_FILE.read_text())
            except Exception:
                pass
        return {}

    def _save_session(self):
        SESSION_FILE.write_text(
            json.dumps({"token": self.token, "cookies": self.cookies}, indent=2)
        )

    # -------------------------------------------------------------------------
    def _refresh_via_browser(self):
        creds = TokenInterceptor().capture()
        self.token = creds["token"]
        self.cookies = creds["cookies"]
        self._apply_headers()
        self._save_session()
        print("[*] Session saved for future use.\n")

    # -------------------------------------------------------------------------
    def _post(self, payload: dict) -> requests.Response:
        """POST with auto-refresh on 401/403."""
        for attempt in range(2):
            r = self.session.post(self.ENDPOINT, json=payload, stream=True, timeout=120)

            if r.status_code in (401, 403):
                r.close()
                print(f"\n[!] HTTP {r.status_code} — Token expired or invalid.")
                if self.auto:
                    print("[*] Auto-refreshing token via browser...")
                    self._refresh_via_browser()
                    continue
                raise PermissionError("Token invalid. Run with --auto to refresh.")

            r.raise_for_status()
            return r

        raise RuntimeError("Failed after token refresh.")

    # -------------------------------------------------------------------------
    def chat(
        self,
        messages: list,
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_tokens: int = 16384,
        reasoning_budget: int = 16384,
        reasoning_effort: str = "high",
        seed: int = 42,
    ) -> Iterator[Dict]:
        payload = {
            "reasoning_effort": reasoning_effort,
            "stream": True,
            "model": "nvidia/nemotron-3-super-120b-a12b",
            "seed": seed,
            "reasoning_budget": reasoning_budget,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "temperature": temperature,
            "messages": messages,
            "stream_options": {
                "include_usage": True,
                "continuous_usage_stats": True,
            },
        }

        r = self._post(payload)

        buffer = ""
        for chunk in r.iter_content(chunk_size=2048, decode_unicode=True):
            buffer += chunk
            while "\n\n" in buffer:
                block, buffer = buffer.split("\n\n", 1)
                for line in block.split("\n"):
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            return
                        try:
                            yield json.loads(data)
                        except json.JSONDecodeError:
                            continue

    # -------------------------------------------------------------------------
    def print_stream(self, messages: list, **kwargs) -> str:
        """
        Streams response to stdout.
        Returns the full assistant content for chat history.
        """
        reasoning = ""
        content = ""
        usage = None

        for chunk in self.chat(messages, **kwargs):
            if not chunk.get("choices"):
                usage = chunk.get("usage")
                continue

            delta = chunk["choices"][0].get("delta", {})

            # Reasoning appears first (grey/dim)
            if "reasoning_content" in delta:
                text = delta["reasoning_content"]
                print(f"\033[90m{text}\033[0m", end="", flush=True)
                reasoning += text

            # Actual content appears after reasoning
            if "content" in delta:
                text = delta["content"]
                # Reset color before content
                print(f"\033[0m{text}", end="", flush=True)
                content += text

        print("\033[0m")  # reset colors

        if usage:
            pt = usage.get("prompt_tokens", "?")
            ct = usage.get("completion_tokens", "?")
            tt = usage.get("total_tokens", "?")
            print(f"\033[90m[Usage] prompt={pt}  completion={ct}  total={tt}\033[0m")

        return content


# =============================================================================
# 3. CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Nemotron-3 Chat Tool")
    parser.add_argument(
        "--auto", action="store_true",
        help="Auto-capture token from browser (first time / refresh)"
    )
    parser.add_argument("--token", type=str, help="Manual nv-captcha-token")
    parser.add_argument("--cookies", type=str, help="Manual Cookie header string")
    args = parser.parse_args()

    print("=" * 60)
    print(" NVIDIA Nemotron-3 Super 120B  |  Auto-Capture Mode")
    print("=" * 60)

    client = NemotronClient(token=args.token, cookies=args.cookies, auto=args.auto)

    print("\n[*] Token loaded. Start chatting! (type 'quit' to exit)\n")
    messages = []

    while True:
        try:
            user_input = input("\033[94mYou:\033[0m ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        print("\033[92mBot:\033[0m ", end="", flush=True)

        try:
            reply = client.print_stream(messages)
            if reply:
                messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            print(f"\n\033[91m[!] Error: {e}\033[0m")


if __name__ == "__main__":
    main()
