import json
from contextlib import asynccontextmanager
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from app.config import settings


class MekoClient:
    def __init__(self, mcp_url: str, api_key: str, datapack_id: str):
        self.mcp_url = mcp_url
        self.api_key = api_key
        self.datapack_id = datapack_id

    @asynccontextmanager
    async def _session(self):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(headers=headers, timeout=30.0) as http_client:
            async with streamable_http_client(self.mcp_url, http_client=http_client) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    yield session

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        clean_args = {k: v for k, v in arguments.items() if v is not None}
        async with self._session() as session:
            result = await session.call_tool(name, clean_args)

        # Parse first text content block as JSON when available
        if result.content:
            raw_text = getattr(result.content[0], "text", "")
            try:
                return json.loads(raw_text)
            except json.JSONDecodeError:
                return {"raw": raw_text}
        return {}

    async def context_search(
        self,
        query: str,
        agent_id: str,
        conversation_id: str | None = None,
        limit: int = 5,
        force_source: str | None = None,  # "memory" | "knowledge_base" | "conversation" | None (auto)
    ) -> dict[str, Any]:
        return await self.call_tool(
            "context_search",
            {
                "query": query,
                "datapack_id": self.datapack_id,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "limit": limit,
                "force_source": force_source,
            },
        )

    async def conversation_create(
        self,
        agent_id: str,
        session_id: str,
        title: str,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        resp = await self.call_tool(
            "conversation_create",
            {
                "agent_id": agent_id,
                "session_id": session_id,
                "datapack_id": self.datapack_id,
                "title": title,
                "metadata": metadata or {},
            },
        )
        return resp.get("conversation_id") or resp.get("id")

    async def conversation_add_message(
        self,
        conversation_id: str,
        agent_id: str,
        user_input: str,
        assistant_output: str,
        reasoning: str,
        plan: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "conversation_add_message",
            {
                "conversation_id": conversation_id,
                "datapack_id": self.datapack_id,
                "agent_id": agent_id,
                "input": user_input,
                "output": assistant_output,
                "reasoning": reasoning,
                "plan": plan,
                "metadata": metadata or {},
            },
        )

    async def memory_add(
        self,
        text: str,
        agent_id: str,
        conversation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "memory_add",
            {
                "text": text,
                "datapack_id": self.datapack_id,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "metadata": metadata or {},
            },
        )

    async def memory_promote(
        self,
        memory_ids: list[str],
        agent_id: str,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "memory_promote",
            {
                "memory_ids": memory_ids,
                "datapack_id": self.datapack_id,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
            },
        )

    async def track_token_usage(
        self,
        conversation_id: str,
        name: str,
        input_tokens: int,
        output_tokens: int,
        model: str,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "track_token_usage",
            {
                "conversation_id": conversation_id,
                "datapack_id": self.datapack_id,
                "name": name,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "model": model,
            },
        )


meko_client = MekoClient(
    mcp_url=settings.meko_mcp_url,
    api_key=settings.meko_api_key,
    datapack_id=settings.meko_datapack_id,
)