"""Minimal A2A client for calling a remote specialist (helpers from m6_src2 orchestrator)."""

from __future__ import annotations

import json
from typing import Any

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest


def to_plain(value: Any) -> Any:
    """Convert A2A SDK protobuf / pydantic responses to plain JSON-like values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    from google.protobuf.json_format import MessageToDict
    from google.protobuf.message import Message

    if isinstance(value, Message):
        return to_plain(MessageToDict(value, preserving_proto_field_name=True))
    if hasattr(value, "model_dump"):
        return to_plain(value.model_dump(mode="json", by_alias=True, exclude_none=True))
    return str(value)


def extract_json_artifact(response: Any) -> dict[str, Any]:
    data = to_plain(response)
    artifacts = data.get("artifacts") or (data.get("task") or {}).get("artifacts", [])
    for artifact in artifacts:
        for part in artifact.get("parts", []):
            for candidate in [part, *(v for v in part.values() if isinstance(v, dict))]:
                text = candidate.get("text")
                if isinstance(text, str):
                    try:
                        parsed = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        return parsed
    raise ValueError(f"No JSON artifact in A2A response: {data}")


async def call_specialist(base_url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        card = await A2ACardResolver(httpx_client=http_client, base_url=base_url).get_agent_card()
        client = await create_client(agent=card, client_config=ClientConfig(streaming=False))
        try:
            request = SendMessageRequest(message=new_text_message(json.dumps(payload), role=Role.ROLE_USER))
            response = None
            async for item in client.send_message(request):
                response = item
            if response is None:
                raise RuntimeError(f"{base_url} returned no A2A response")
            return extract_json_artifact(response)
        finally:
            await client.close()
