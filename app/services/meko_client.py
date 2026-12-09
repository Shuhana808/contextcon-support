"""Async Streamable HTTP MCP client for Meko Context Engine tools."""

import asyncio
import json
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import anyio
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

from app.config import settings


def _is_uuid(value: str | None) -> bool:
    """Return True if `value` parses as a valid UUID string."""
    if not value:
        return False
    try:
        uuid.UUID(value)
        return True
    except ValueError:
        return False


def _serialize_metadata(metadata: dict[str, Any] | None) -> str | None:
    """Serialize metadata dicts to JSON strings required by Meko MCP tools."""
    if not metadata:
        return None
    return json.dumps(metadata, ensure_ascii=False)


def _extract_result_payload(result: Any) -> Any:
    """Extract text or structured_content payload from an MCP CallToolResult."""
    if getattr(result, "content", None):
        for block in result.content:
            text = getattr(block, "text", None)
            if text is not None:
                return text
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
        return structured["result"]
    return structured


def _parse_tool_result(name: str, result: Any) -> dict[str, Any]:
    """Parse an MCP tool response and raise on tool or domain errors."""
    raw = _extract_result_payload(result)
    parsed: Any = raw

    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}

    if getattr(result, "is_error", False):
        detail = parsed if isinstance(parsed, str) else json.dumps(parsed, ensure_ascii=False)
        raise RuntimeError(f"Meko MCP tool '{name}' failed: {detail}")

    if isinstance(parsed, list):
        return {"results": parsed}

    if isinstance(parsed, dict):
        if "error" in parsed:
            raise RuntimeError(
                f"Meko MCP tool '{name}' returned error: {json.dumps(parsed, ensure_ascii=False)}"
            )
        return parsed

    return {} if parsed is None else {"result": parsed}


def _is_session_error(exc: BaseException) -> bool:
    """Return True if an exception indicates a dropped or expired MCP session."""
    if isinstance(exc, (anyio.ClosedResourceError, anyio.BrokenResourceError, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {404, 410}:
        return True
    if isinstance(exc, MCPError):
        msg = str(exc).lower()
        return "session" in msg or "closed" in msg or "not initialized" in msg
    return False


class MekoClient:
    """Async MCP client wrapping Meko search, memory, and trace tools."""

    def __init__(self, mcp_url: str, api_key: str, datapack_id: str):
        self.mcp_url = mcp_url
        self.api_key = api_key
        self.datapack_id = datapack_id
        self._resolved_datapack_id: str | None = datapack_id if _is_uuid(datapack_id) else None
        self._datapack_resolved: bool = _is_uuid(datapack_id)
        # Meko requires conversation_add_message to use the creating agent's ID.
        self._conversation_agents: dict[str, str] = {}
        self._conn_lock = asyncio.Lock()
        self._datapack_lock = asyncio.Lock()
        self._persistent_session: ClientSession | None = None
        self._stop_event: asyncio.Event | None = None
        self._owner_task: asyncio.Task[None] | None = None

    @asynccontextmanager
    async def _ephemeral_session(self):
        """Open and initialize a short-lived Streamable HTTP MCP session."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(headers=headers, timeout=30.0) as http_client:
            async with streamable_http_client(self.mcp_url, http_client=http_client) as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    yield session

    async def _run_persistent_session(
        self,
        ready: asyncio.Event,
        stop_event: asyncio.Event,
        ready_error: list[BaseException],
    ) -> None:
        """Own the persistent HTTP client and MCP ClientSession inside one task."""
        initialized = False
        try:
            async with AsyncExitStack() as stack:
                session = await stack.enter_async_context(self._ephemeral_session())
                self._persistent_session = session
                initialized = True
                ready.set()
                await stop_event.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if not initialized:
                ready_error.append(exc)
                ready.set()
        finally:
            self._persistent_session = None

    async def _close_locked(self) -> None:
        """Signal the persistent session owner task to exit and wait for cleanup."""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._owner_task
        self._owner_task = None
        self._stop_event = None
        self._persistent_session = None
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
            except BaseException:
                pass

    async def _connect_locked(self) -> ClientSession:
        """Start the persistent MCP session if not already active."""
        if (
            self._persistent_session is not None
            and self._owner_task is not None
            and not self._owner_task.done()
        ):
            return self._persistent_session
        await self._close_locked()
        ready = asyncio.Event()
        stop_event = asyncio.Event()
        ready_error: list[BaseException] = []
        self._stop_event = stop_event
        self._owner_task = asyncio.create_task(
            self._run_persistent_session(ready, stop_event, ready_error)
        )
        await ready.wait()
        if ready_error:
            await self._close_locked()
            raise ready_error[0]
        if self._persistent_session is None:
            await self._close_locked()
            raise RuntimeError("Meko persistent MCP session failed to initialize")
        return self._persistent_session

    async def connect(self) -> None:
        """Open and initialize the shared persistent MCP session."""
        async with self._conn_lock:
            await self._connect_locked()

    async def close(self) -> None:
        """Close the shared persistent MCP session if open."""
        async with self._conn_lock:
            await self._close_locked()

    async def _resolve_datapack_id(self, conversation_id: str) -> None:
        """Resolve a configured datapack name (e.g. meko_default_datapack) to its UUID."""
        if self._datapack_resolved:
            return
        async with self._datapack_lock:
            if self._datapack_resolved:
                return
            if not self.datapack_id or self.datapack_id == "your_datapack_id":
                self._datapack_resolved = True
                return

            parsed = await self.call_tool("datapack_list", {"conversation_id": conversation_id})
            for dp in parsed.get("results", []):
                if isinstance(dp, dict) and dp.get("datapack_name") == self.datapack_id:
                    self._resolved_datapack_id = dp.get("datapack_id")
                    self._datapack_resolved = True
                    return

            if self.datapack_id == "meko_default_datapack":
                self._datapack_resolved = True
                return

            raise RuntimeError(f"Meko datapack '{self.datapack_id}' not found on account")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a named Meko MCP tool via the persistent session (or ephemeral fallback)."""
        clean_args = {k: v for k, v in arguments.items() if v is not None}
        session = self._persistent_session
        if session is not None or self._owner_task is not None:
            if session is None:
                async with self._conn_lock:
                    session = await self._connect_locked()
            try:
                result = await session.call_tool(name, clean_args)
            except Exception as exc:
                if not _is_session_error(exc):
                    raise
                async with self._conn_lock:
                    if self._persistent_session is session:
                        await self._close_locked()
                    session = await self._connect_locked()
                result = await session.call_tool(name, clean_args)
            return _parse_tool_result(name, result)

        async with self._ephemeral_session() as ephemeral:
            result = await ephemeral.call_tool(name, clean_args)
        return _parse_tool_result(name, result)

    async def knowledgebase_search(
        self,
        query: str,
        agent_id: str | None = None,
        conversation_id: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Run hybrid search directly over the datapack's knowledge base."""
        if not self._datapack_resolved and conversation_id:
            await self._resolve_datapack_id(conversation_id)
        resp = await self.call_tool(
            "knowledgebase_search",
            {
                "query": query,
                "datapack_id": self._resolved_datapack_id,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "limit": limit,
            },
        )
        return resp.get("results") or []

    async def context_search(
        self,
        query: str,
        agent_id: str,
        conversation_id: str | None = None,
        limit: int = 5,
        force_source: str | None = None,  # "memory" | "knowledge_base" | "conversation" | None (auto)
    ) -> dict[str, Any]:
        """Search Meko across conversation, memory, and KB, backfilling KB hits when needed."""
        resp = await self.call_tool(
            "context_search",
            {
                "query": query,
                "datapack_id": self._resolved_datapack_id,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "limit": limit,
                "force_source": force_source,
            },
        )
        results = resp.get("results")
        kb_items: list[dict[str, Any]] = []
        if isinstance(results, dict):
            # Meko nests sources under "results"; expose top-level aliases for callers.
            resp.setdefault("memory", results.get("memory") or [])
            resp.setdefault("memories", results.get("memory") or [])
            kb_items = list(results.get("knowledge_base") or [])
            resp.setdefault("conversation", results.get("conversation"))
        else:
            raw_kb = resp.get("knowledge_base")
            if isinstance(raw_kb, dict):
                kb_items = list(raw_kb.get("results") or [])
            elif isinstance(raw_kb, list):
                kb_items = list(raw_kb)

        # Meko's context_search applies a strict KB distance cutoff that drops
        # promoted memories and paraphrased KB matches; backfill via knowledgebase_search.
        if force_source in (None, "auto", "knowledge_base") and len(kb_items) < limit:
            fallback_kb = await self.knowledgebase_search(
                query=query,
                agent_id=agent_id,
                conversation_id=conversation_id,
                limit=limit,
            )
            seen_ids = {item.get("id") for item in kb_items if isinstance(item, dict) and item.get("id")}
            for item in fallback_kb:
                if not isinstance(item, dict):
                    continue
                item_id = item.get("id")
                if item_id and item_id in seen_ids:
                    continue
                if item_id:
                    seen_ids.add(item_id)
                kb_items.append(item)
                if len(kb_items) >= limit:
                    break

        if force_source == "knowledge_base":
            # Keep Baseline strictly static-KB-only even if promoted memories exist.
            kb_items = [
                item
                for item in kb_items
                if not isinstance(item, dict)
                or (item.get("metadata_filters") or {}).get("source") != "memory"
            ]

        resp["knowledge_base"] = kb_items
        if isinstance(results, dict):
            results["knowledge_base"] = kb_items
        return resp

    async def conversation_create(
        self,
        agent_id: str,
        session_id: str,
        title: str,
        metadata: dict[str, Any] | None = None,
    ) -> str | None:
        """Create a Meko conversation container for ticket trace attribution."""
        resp = await self.call_tool(
            "conversation_create",
            {
                "agent_id": agent_id,
                "session_id": session_id,
                "datapack_id": self._resolved_datapack_id,
                "title": title,
                "metadata": _serialize_metadata(metadata),
            },
        )
        conv_id = resp.get("conversation_id") or resp.get("id")
        if conv_id:
            self._conversation_agents[conv_id] = agent_id
            if not self._datapack_resolved:
                await self._resolve_datapack_id(conv_id)
        return conv_id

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
        """Record a ticket turn with agent reasoning and plan in Meko."""
        owner_agent_id = self._conversation_agents.get(conversation_id, agent_id)
        msg_metadata = dict(metadata or {})
        if owner_agent_id != agent_id:
            msg_metadata.setdefault("responding_agent_id", agent_id)

        return await self.call_tool(
            "conversation_add_message",
            {
                "conversation_id": conversation_id,
                "datapack_id": self._resolved_datapack_id,
                "agent_id": owner_agent_id,
                "input": user_input,
                "output": assistant_output,
                "reasoning": reasoning,
                "plan": plan,
                "metadata": _serialize_metadata(msg_metadata),
            },
        )

    async def memory_add(
        self,
        text: str,
        agent_id: str,
        conversation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist an approved fix into Meko long-term memory."""
        return await self.call_tool(
            "memory_add",
            {
                "text": text,
                "datapack_id": self._resolved_datapack_id,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "metadata": _serialize_metadata(metadata),
            },
        )

    async def memory_promote(
        self,
        memory_ids: list[str],
        agent_id: str,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Promote approved memories into the datapack's shared knowledge base."""
        return await self.call_tool(
            "memory_promote",
            {
                "memory_ids": memory_ids,
                "datapack_id": self._resolved_datapack_id,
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
        """Log LLM token consumption for a turn under the Meko conversation trace."""
        return await self.call_tool(
            "track_token_usage",
            {
                "conversation_id": conversation_id,
                "datapack_id": self._resolved_datapack_id,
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