"""Remove credentials and private reasoning from exported event payloads."""

import os
import re

from .common import settings


class Sanitizer:
    def __init__(self):
        file_values = settings()
        self.secrets = tuple(
            {
                value
                for name in file_values
                if re.search(r"api.?key|token|password|secret", name, re.I)
                for value in (os.getenv(name), file_values.get(name))
                if value
            }
        )

    def text(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, "[REDACTED]")
        return value

    def clean(self, value):
        if isinstance(value, dict):
            return {
                str(key): "[REDACTED]"
                if re.search(
                    r"api.?key|authorization|password|secret|access.?token|reasoning|chain.of.thought",
                    str(key),
                    re.I,
                )
                else self.clean(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        if isinstance(value, str):
            return self.text(value)
        return value
