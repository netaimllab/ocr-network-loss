"""Protocol identities shared by generation, validation, and paper analysis."""

CURRENT_PROTOCOL_VERSION = "v2.3-2026-07-16"
LEGACY_PILOT_PROTOCOL_VERSION = "v2-2026-07-13"


def is_supported_protocol(version: str, purpose: str) -> bool:
    """Accept current runs and the archived pre-amendment pilot only as a pilot."""
    return (purpose in {"pilot", "confirmatory"} and version == CURRENT_PROTOCOL_VERSION) or (
        purpose == "pilot" and version == LEGACY_PILOT_PROTOCOL_VERSION
    )
