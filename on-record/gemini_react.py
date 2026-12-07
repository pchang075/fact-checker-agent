"""Google generateContent adapter for one claim's ReAct conversation.

API reference: https://ai.google.dev/api/generate-content
Signature handling: https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures
"""

import json
import os
import re
import time
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import gemini


class GeminiReActError(RuntimeError):
    """A displayable provider error without request bodies, keys or model internals."""


@dataclass
class _Turn:
    call_id: str
    name: str
    native_content: dict
    native_call: dict


class GeminiReAct:
    """One instance per claim; the shared orchestrator alone executes tools."""

    def __init__(self, tools):
        self._declarations = [
            {"name": f["name"], "description": f["description"], "parametersJsonSchema": f["parameters"]}
            for f in (tool["function"] for tool in tools)
        ]
        self._turns = []

    def _history(self, messages):
        if len(messages) != 2 + 2 * len(self._turns) or messages[0]["role"] != "system" or messages[1]["role"] != "user":
            raise GeminiReActError("The Gemini tool conversation is out of sequence.")
        contents = [{"role": "user", "parts": [{"text": messages[1]["content"]}]}]
        for n, turn in enumerate(self._turns):
            offset = 2 + 2 * n
            assistant, observation = messages[offset:offset + 2]
            calls = assistant.get("tool_calls", [])
            if (assistant.get("role") != "assistant" or len(calls) != 1 or
                    calls[0].get("id") != turn.call_id or calls[0]["function"].get("name") != turn.name or
                    json.loads(calls[0]["function"]["arguments"]) != turn.native_call["args"] or
                    observation.get("role") != "tool" or observation.get("tool_call_id") != turn.call_id or
                    observation.get("name") != turn.name):
                raise GeminiReActError("The Gemini observation does not match the requested tool.")
            result = json.loads(observation["content"])
            if not isinstance(result, dict):
                raise GeminiReActError("The Gemini tool observation must be a JSON object.")
            native_response = {"name": turn.name, "response": result}
            if "id" in turn.native_call:
                native_response["id"] = turn.native_call["id"]
            # Keep all model parts in their original order, with signatures intact.
            # Synthetic orchestrator IDs never modify signed model parts.
            contents.extend([turn.native_content, {"role": "user", "parts": [{"functionResponse": native_response}]}])
        return contents

    def __call__(self, messages, final_only, deadline):
        try:
            key = gemini.api_key()
            if not key:
                raise GeminiReActError("Set GEMINI_API_KEY or GOOGLE_API_KEY to use live Gemini.")
            model = os.getenv("GEMINI_REACT_MODEL", "").strip() or gemini.model_id()
            if not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", model):
                raise GeminiReActError("The Gemini ReAct model ID is invalid.")
            declarations = [d for d in self._declarations if not final_only or d["name"] == "finish"]
            allowed = [d["name"] for d in declarations]
            body = {
                "systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
                "contents": self._history(messages),
                "tools": [{"functionDeclarations": declarations}],
                "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": allowed}},
                "generationConfig": {"candidateCount": 1, "maxOutputTokens": 2048},
            }
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GeminiReActError("The Gemini claim reached its time limit.")
            request = Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
            )
            request.add_unredirected_header("x-goog-api-key", key)
            try:
                with urlopen(request, timeout=min(15, remaining)) as response:
                    raw = response.read(256_001)
            except HTTPError as temporary:
                if temporary.code != 503 or deadline - time.monotonic() < 3:
                    raise
                temporary.close()
                time.sleep(0.6)
                with urlopen(request, timeout=min(15, deadline - time.monotonic())) as response:
                    raw = response.read(256_001)
            if len(raw) > 256_000:
                raise GeminiReActError("Gemini returned an oversized tool response.")
            candidate = json.loads(raw)["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise GeminiReActError("Gemini did not return a complete tool decision.")
            content = candidate["content"]
            if content.get("role") != "model" or not isinstance(content.get("parts"), list):
                raise GeminiReActError("Gemini returned invalid model content.")
            calls = [p["functionCall"] for p in content["parts"] if "functionCall" in p]
            if len(calls) != 1:
                raise GeminiReActError("Gemini must choose a single action per turn.")
            call = calls[0]
            name, args = call["name"], call["args"]
            if name not in allowed or not isinstance(args, dict):
                raise GeminiReActError("Gemini returned an invalid tool or arguments.")
            call_id = call.get("id", f"local_gemini_{len(self._turns) + 1}")
            if not isinstance(call_id, str) or not call_id.strip() or any(t.call_id == call_id for t in self._turns):
                raise GeminiReActError("Gemini returned an invalid tool-call ID.")
            self._turns.append(_Turn(call_id, name, content, call))
            return [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        except HTTPError as err:
            if err.code == 503:
                raise GeminiReActError("Gemini is temporarily unavailable (HTTP 503). Try again shortly.") from None
            raise GeminiReActError(f"Gemini returned HTTP {err.code}. Check the API key, model and account limits.") from None
        except (OSError, HTTPException):
            raise GeminiReActError("The Gemini service could not be reached.") from None
        except gemini.ModelUnavailable:
            raise GeminiReActError("The configured Gemini model ID is invalid.") from None
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
            raise GeminiReActError("Gemini could not process the structured tool conversation.") from None
