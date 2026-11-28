"""Minimal OpenAI-compatible chat client for local LLM servers (no SDK required).

Talks to /v1/chat/completions over HTTP; used by class_mapper.py for its expand/verify stages.
"""

import json
import re
import time

import requests


class LLMError(RuntimeError):
    """Raised when the server is unreachable or refuses to emit valid JSON."""


class LLMClient:
    """Tiny client for any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(self, base_url="http://localhost:1235", model=None,
                 timeout=900, temperature=0.2, top_p=0.9,
                 transient_retries=3, reasoning_effort=None, api_key=None):
        # timeout covers a slow thinking-model completion plus model-load latency.
        # reasoning_effort="none" disables thinking on Qwen3 models; None keeps the default.
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.transient_retries = transient_retries
        self.reasoning_effort = reasoning_effort
        # Optional bearer token for servers that require auth (e.g. oMLX).
        self.api_key = api_key
        self.model = model or self._discover_model()

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _discover_model(self):
        """If no model is given, use the first model the server reports."""
        try:
            r = requests.get(f"{self.base_url}/v1/models", timeout=10,
                             headers=self._headers())
            r.raise_for_status()
            models = [m["id"] for m in r.json().get("data", [])]
        except Exception as e:
            raise LLMError(
                f"Could not reach an OpenAI-compatible API at {self.base_url} ({e}). "
                "Start the local server first (e.g. `lms server start`), "
                "or pass --base-url / --model explicitly."
            ) from e
        if not models:
            raise LLMError(
                f"Server at {self.base_url} is reachable but reports no loaded models."
            )
        # Probe LLM-looking models first: embedding models in the list return empty chat content.
        llms = [m for m in models if "embed" not in m.lower() and "phonon" not in m.lower()]
        others = [m for m in models if m not in llms]
        for candidate in (llms + others):
            try:
                r = requests.post(
                    f"{self.base_url}/v1/chat/completions",
                    json={"model": candidate, "messages":
                          [{"role": "user", "content": "Reply with the single word: ok"}],
                          "max_tokens": 8},
                    headers=self._headers(),
                    # Generous: the first request may trigger a cold model load.
                    timeout=180,
                )
                r.raise_for_status()
                content = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if content:
                    return candidate
            except Exception:
                continue
        raise LLMError(
            f"Server at {self.base_url} lists {models} but none of them returned "
            "a non-empty chat completion. Pass --model explicitly."
        )

    def _complete(self, system, user, max_tokens, history=None):
        """Return (content, finish_reason, usage), retrying transient errors with backoff.
        Local servers reject saturated/reloading requests; auth errors are never retried.
        """
        messages = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        backoff = 2.0
        for attempt in range(self.transient_retries + 1):
            try:
                r = requests.post(f"{self.base_url}/v1/chat/completions",
                                  json=payload, timeout=self.timeout,
                                  headers=self._headers())
                r.raise_for_status()
                body = r.json()
            except requests.exceptions.HTTPError as e:
                code = e.response.status_code if e.response is not None else None
                detail = ""
                if e.response is not None and e.response.text:
                    detail = f" body={e.response.text[:200]!r}"
                err = LLMError(
                    f"Chat request to {self.base_url} failed: "
                    f"HTTP {code} {e}{detail}")
                # Auth errors will never clear; anything else might.
                if code in (401, 403) or attempt == self.transient_retries:
                    raise err from e
                time.sleep(backoff)
                backoff = min(backoff * 3, 30)
            except Exception as e:
                err = LLMError(f"Chat request to {self.base_url} failed: {e}")
                if attempt == self.transient_retries:
                    raise err from e
                time.sleep(backoff)
                backoff = min(backoff * 3, 30)
            else:
                choice = body["choices"][0]
                content = choice.get("message", {}).get("content") or ""
                return content, choice.get("finish_reason"), body.get("usage")
        raise LLMError(f"Chat request to {self.base_url} failed after retries")

    def chat(self, system, user, max_tokens=2048, history=None):
        """Single chat completion. Returns the raw content string."""
        content, _, _ = self._complete(system, user, max_tokens, history)
        return content

    def chat_json(self, system, user, max_tokens=2048, retries=3,
                  max_tokens_cap=16384):
        """Parse JSON from chat output, escalating the budget when a run is truncated.
        Fenced blocks and balanced {...}/[...] are accepted; prose replies are retried with
        a JSON-only instruction.
        """
        budget = max_tokens
        history = None
        last_raw, last_finish = "", None
        for _ in range(retries + 1):
            last_raw, last_finish, _ = self._complete(system, user, budget, history)
            parsed = self._parse_json(last_raw)
            if parsed is not None:
                return parsed
            if last_finish == "length" or not last_raw.strip():
                budget = min(budget * 2, max_tokens_cap)
                history = None
            else:
                history = [
                    {"role": "assistant", "content": last_raw},
                    {"role": "user",
                     "content": "That was not valid JSON. Respond again with ONLY "
                                "the JSON value, no prose, no markdown."},
                ]
        raise LLMError(
            f"Model did not return valid JSON after {retries + 1} attempts "
            f"(last finish_reason={last_finish!r}). Raw output: {str(last_raw)[:300]!r}"
        )

    @staticmethod
    def _parse_json(raw):
        """Best-effort JSON extraction from an LLM reply. None if it fails."""
        if not raw:
            return None
        raw = raw.strip()
        try:
            return json.loads(raw)
        except ValueError:
            pass
        fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
        if fenced:
            try:
                return json.loads(fenced.group(1).strip())
            except ValueError:
                pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start = raw.find(opener)
            if start == -1:
                continue
            depth, in_str, esc = 0, False, False
            for i in range(start, len(raw)):
                ch = raw[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == opener:
                        depth += 1
                    elif ch == closer:
                        depth -= 1
                        if depth == 0:
                            try:
                                return json.loads(raw[start:i + 1])
                            except ValueError:
                                break
        return None
