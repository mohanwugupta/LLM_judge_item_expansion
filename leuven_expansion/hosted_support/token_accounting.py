"""Provider-count branch ported from Abstract Task Feature Space token accounting.

The byte bound is an offline planning bound, never an exact model token count.
Live requests use the provider count plus the frozen framing reserve.
"""

import hashlib
from .io import canonical


def count_payload(payload, settings):
    options = settings.get("token_counting", {})
    margin = options.get("framing_margin_tokens")
    if (
        options.get("method") != "provider_count_required_v1"
        or type(margin) is not int
        or margin < 128
    ):
        raise ValueError(
            "Configure provider counting and a conservative framing margin"
        )
    text = canonical(payload).encode()
    return dict(
        input_token_bound=len(text) + margin,
        payload_bytes=len(text),
        request_sha256=hashlib.sha256(text).hexdigest(),
        provider_count_required=True,
        exact_provider_count=False,
        planning_basis="UTF-8 payload bytes plus framing reserve",
    )


def provider_count_payload(payload, settings, transport):
    if settings.get("api_format") != "responses":
        raise ValueError("Provider counting requires the identical Responses payload")
    result = count_payload(payload, settings)
    counted = transport(
        {
            k: v
            for k, v in payload.items()
            if k
            in {
                "model",
                "input",
                "instructions",
                "text",
                "reasoning",
                "tools",
                "tool_choice",
                "parallel_tool_calls",
            }
        }
    )
    n = counted.get("input_tokens")
    if type(n) is not int or n < 0:
        raise ValueError("Invalid provider input-token count")
    result.update(
        input_token_bound=n + settings["token_counting"]["framing_margin_tokens"],
        provider_count_required=False,
        exact_provider_count=True,
        payload_tokens=n,
    )
    if result["input_token_bound"] > settings["max_input_tokens"]:
        raise ValueError("Provider input count exceeds the frozen ceiling")
    return result


def validate_payload(payload, settings):
    return count_payload(payload, settings)
