"""Redact secret environment values in log copies, never in API request payloads."""

import os
import re


def redact(value):
    secrets = [
        v
        for k, v in os.environ.items()
        if v
        and (len(v) >= 6 or k.upper().endswith(("_API_KEY", "_TOKEN")))
        and any(x in k.upper() for x in ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH"))
    ]

    def visit(v):
        if isinstance(v, dict):
            return {
                k: "[REDACTED]"
                if re.fullmatch(
                    r"(?i)(?:.*_)?(?:api_key|token|access_token|auth_token|password|authorization|secret)",
                    str(k),
                )
                else visit(x)
                for k, x in v.items()
            }
        if isinstance(v, list):
            return [visit(x) for x in v]
        if isinstance(v, str):
            for secret in secrets:
                v = v.replace(secret, "[REDACTED]")
            v = re.sub(r"(?i)([?&](?:key|token|api_key|access_token)=)[^&\s]+", r"\1[REDACTED]", v)
            v = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1[REDACTED]@", v)
            v = re.sub(
                r"(?i)(\b(?:api[_-]?key|token|password|secret)\s*[=:]\s*)[^\s,;\"']+",
                r"\1[REDACTED]",
                v,
            )
            v = re.sub(r"\bsk-[a-zA-Z0-9_-]{12,}", "[REDACTED]", v)
            return re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9_.+/=-]+", r"\1[REDACTED]", v)
        return v

    return visit(value)
