"""Benchmark runner comparing Baseline (static KB) vs. Meko Shared Memory across 36 tickets."""

import argparse
import asyncio
import csv
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import httpx

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass
class TicketRunRecord:
    """Per-ticket execution telemetry and routing outcome for a single benchmark pass."""

    mode: str
    ticket_id: str
    wave: str                     # "wave1" | "wave2" | "wave3" | "noise"
    cluster_id: str | None
    language: str
    expected_escalate: bool
    actual_escalate: bool
    handled_by: str
    match_quality: str | None
    reused_memory_count: int
    reused_memory_ids: list[str]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    llm_calls: int
    steps_count: int
    latency_ms: int
    hitl_action: str              # "approved" | "rejected" | "none"
    conversation_id: str | None
    status: str = "ok"            # "ok" | "error"
    error: str | None = None


def _parse_retry_after(resp: httpx.Response) -> float | None:
    """Parse a numeric Retry-After header value in seconds, if present."""
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        delay = float(raw.strip())
    except ValueError:
        return None
    return max(0.0, delay)


def _format_http_error(resp: httpx.Response) -> str:
    """Summarize an HTTP error response status and body detail for logs."""
    detail = ""
    try:
        body = resp.json()
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        else:
            detail = json.dumps(body, ensure_ascii=False)
    except ValueError:
        detail = resp.text.strip()
    if len(detail) > 200:
        detail = detail[:197] + "..."
    return f"HTTP {resp.status_code}: {detail}" if detail else f"HTTP {resp.status_code}"


async def post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    json_payload: dict[str, Any] | None = None,
    label: str,
    max_retries: int,
    retry_wait: float,
    retry_max_wait: float,
) -> httpx.Response:
    """POST to the support API with exponential backoff on transient 429/5xx/network errors."""
    total_attempts = max(1, max_retries + 1)
    for attempt in range(total_attempts):
        retry_after: float | None = None
        try:
            resp = await client.post(url, json=json_payload)
            if resp.status_code in RETRYABLE_STATUS_CODES:
                retry_after = _parse_retry_after(resp)
                raise httpx.HTTPStatusError(
                    _format_http_error(resp),
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in RETRYABLE_STATUS_CODES or attempt == total_attempts - 1:
                raise
            reason = str(exc)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt == total_attempts - 1:
                raise
            reason = f"{type(exc).__name__}: {exc}"

        base_delay = (
            retry_after
            if retry_after is not None
            else min(retry_max_wait, retry_wait * (2**attempt))
        )
        jitter = random.uniform(0.0, min(2.0, base_delay * 0.2)) if base_delay > 0 else 0.0
        delay = base_delay + jitter
        print(
            f"  [retry] {label} failed ({reason}), "
            f"retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})..."
        )
        await asyncio.sleep(delay)

    raise RuntimeError(f"Unreachable retry exit for {label}")


def pct_delta(baseline: float, meko: float) -> str:
    """Format the percentage change from `baseline` to `meko` as a signed string."""
    if baseline == 0:
        return "0.0%"
    change = ((meko - baseline) / baseline) * 100.0
    sign = "+" if change > 0 else ""
    return f"{sign}{change:.1f}%"


async def run_pass(
    client: httpx.AsyncClient,
    tickets: list[dict[str, Any]],
    mode: str,
    approve_waves: set[str],
    index_wait_sec: float,
    max_retries: int = 6,
    retry_wait: float = 10.0,
    retry_max_wait: float = 60.0,
    existing_records: dict[tuple[str, str], TicketRunRecord] | None = None,
    on_record: Callable[[TicketRunRecord], None] | None = None,
) -> list[TicketRunRecord]:
    """Execute one full benchmark pass (`baseline` or `meko`) against the support API."""
    use_shared_memory = mode == "meko"
    records: list[TicketRunRecord] = []
    pending_index_wait = False

    print(f"\n=== Starting pass: {mode.upper()} ({len(tickets)} tickets) ===")

    for idx, t in enumerate(tickets, start=1):
        wave = t["wave"]
        prior = (existing_records or {}).get((mode, t["ticket_id"]))
        if prior and prior.status == "ok":
            records.append(prior)
            if on_record:
                on_record(prior)
            if prior.hitl_action == "approved":
                pending_index_wait = True
            print(f"  [{idx:02d}/{len(tickets)}] {t['ticket_id']} ({wave:<5}) -> RESUMED (already completed)")
            continue

        # Wait briefly once when transitioning out of an approval wave so Meko finishes indexing
        if pending_index_wait and wave not in approve_waves:
            print(f"  [wait] Pausing {index_wait_sec:.1f}s for Meko shared memory indexing...")
            await asyncio.sleep(index_wait_sec)
            pending_index_wait = False

        payload = {
            "ticket_id": f"{mode}_{t['ticket_id']}",
            "customer_id": t.get("customer_id", f"cust_{idx:03d}"),
            "subject": t["subject"],
            "body": t["body"],
            "language": t.get("language", "en"),
            "use_shared_memory": use_shared_memory,
        }

        expected_escalate = (
            True if not use_shared_memory else wave in {"wave1", "noise"}
        )

        res: dict[str, Any] | None = None
        hitl_action = "none"
        try:
            resp = await post_with_retry(
                client,
                "/api/tickets/solve",
                json_payload=payload,
                label=f"{mode} {t['ticket_id']} POST /api/tickets/solve",
                max_retries=max_retries,
                retry_wait=retry_wait,
                retry_max_wait=retry_max_wait,
            )
            res = resp.json()

            candidate_id = res.get("candidate_learning_id")

            # Simulate the Human-in-the-Loop gate in Meko mode
            if use_shared_memory and candidate_id:
                if wave in approve_waves:
                    await post_with_retry(
                        client,
                        f"/api/hitl/{candidate_id}/approve",
                        json_payload={
                            "reviewer": "benchmark_support_lead",
                            "promote_to_shared": True,
                            "notes": f"Auto-approved {wave} fix for cluster {t.get('cluster_id')}",
                        },
                        label=f"{mode} {t['ticket_id']} POST /api/hitl/{candidate_id}/approve",
                        max_retries=max_retries,
                        retry_wait=retry_wait,
                        retry_max_wait=retry_max_wait,
                    )
                    hitl_action = "approved"
                    pending_index_wait = True
                else:
                    await post_with_retry(
                        client,
                        f"/api/hitl/{candidate_id}/reject",
                        label=f"{mode} {t['ticket_id']} POST /api/hitl/{candidate_id}/reject",
                        max_retries=max_retries,
                        retry_wait=retry_wait,
                        retry_max_wait=retry_max_wait,
                    )
                    hitl_action = "rejected"
        except (httpx.HTTPError, ValueError) as exc:
            metrics = (res or {}).get("metrics", {})
            trace = (res or {}).get("trace", {})
            err_record = TicketRunRecord(
                mode=mode,
                ticket_id=t["ticket_id"],
                wave=wave,
                cluster_id=t.get("cluster_id"),
                language=t.get("language", "en"),
                expected_escalate=expected_escalate,
                actual_escalate=bool((res or {}).get("escalated", False)),
                handled_by=trace.get("handled_by", "error"),
                match_quality=trace.get("match_quality"),
                reused_memory_count=len(trace.get("reused_memory_ids", [])),
                reused_memory_ids=trace.get("reused_memory_ids", []),
                input_tokens=metrics.get("input_tokens", 0),
                output_tokens=metrics.get("output_tokens", 0),
                total_tokens=metrics.get("total_tokens", 0),
                llm_calls=metrics.get("llm_calls", 0),
                steps_count=len(trace.get("plan", [])),
                latency_ms=metrics.get("latency_ms", 0),
                hitl_action=hitl_action,
                conversation_id=trace.get("conversation_id"),
                status="error",
                error=str(exc),
            )
            records.append(err_record)
            if on_record:
                on_record(err_record)
            print(
                f"  [{idx:02d}/{len(tickets)}] {t['ticket_id']} ({wave:<5}) -> "
                f"FAILED     | {exc}"
            )
            continue

        metrics = res["metrics"]
        trace = res["trace"]
        record = TicketRunRecord(
            mode=mode,
            ticket_id=t["ticket_id"],
            wave=wave,
            cluster_id=t.get("cluster_id"),
            language=t.get("language", "en"),
            expected_escalate=expected_escalate,
            actual_escalate=bool(res["escalated"]),
            handled_by=trace["handled_by"],
            match_quality=trace.get("match_quality"),
            reused_memory_count=len(trace.get("reused_memory_ids", [])),
            reused_memory_ids=trace.get("reused_memory_ids", []),
            input_tokens=metrics["input_tokens"],
            output_tokens=metrics["output_tokens"],
            total_tokens=metrics["total_tokens"],
            llm_calls=metrics["llm_calls"],
            steps_count=len(trace.get("plan", [])),
            latency_ms=metrics["latency_ms"],
            hitl_action=hitl_action,
            conversation_id=trace.get("conversation_id"),
        )
        records.append(record)
        if on_record:
            on_record(record)

        status_tag = "ESCALATED" if record.actual_escalate else "TIER-1 HIT"
        print(
            f"  [{idx:02d}/{len(tickets)}] {t['ticket_id']} ({wave:<5}) -> "
            f"{status_tag:<10} | {record.total_tokens:>5} tok | "
            f"{record.llm_calls} calls | {record.latency_ms:>5} ms | HITL: {hitl_action}"
        )

    return records


def summarize_group(rows: list[TicketRunRecord]) -> dict[str, Any]:
    """Compute aggregate token, latency, call-count, and deflection metrics for a ticket slice."""
    if not rows:
        return {}
    ok_rows = [r for r in rows if r.status == "ok"]
    failed = len(rows) - len(ok_rows)
    if not ok_rows:
        return {
            "count": len(rows),
            "succeeded": 0,
            "failed": failed,
            "total_tokens": 0,
            "avg_tokens": 0.0,
            "avg_latency_ms": 0.0,
            "avg_llm_calls": 0.0,
            "avg_steps": 0.0,
            "tier1_deflection_pct": 0.0,
            "routing_accuracy_pct": 0.0,
        }

    total_tokens = sum(r.total_tokens for r in ok_rows)
    deflected = sum(1 for r in ok_rows if not r.actual_escalate)
    correct_routing = sum(1 for r in ok_rows if r.actual_escalate == r.expected_escalate)

    return {
        "count": len(rows),
        "succeeded": len(ok_rows),
        "failed": failed,
        "total_tokens": total_tokens,
        "avg_tokens": round(mean(r.total_tokens for r in ok_rows), 1),
        "avg_latency_ms": round(mean(r.latency_ms for r in ok_rows), 1),
        "avg_llm_calls": round(mean(r.llm_calls for r in ok_rows), 2),
        "avg_steps": round(mean(r.steps_count for r in ok_rows), 2),
        "tier1_deflection_pct": round((deflected / len(ok_rows)) * 100.0, 1),
        "routing_accuracy_pct": round((correct_routing / len(ok_rows)) * 100.0, 1),
    }


def build_summary(records: list[TicketRunRecord]) -> dict[str, Any]:
    """Group benchmark records by mode and wave into a structured summary dictionary."""
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "modes": {},
    }

    for mode in ("baseline", "meko"):
        mode_rows = [r for r in records if r.mode == mode]
        if not mode_rows:
            continue

        by_wave = {}
        for wave in ("wave1", "wave2", "wave3", "noise"):
            wave_rows = [r for r in mode_rows if r.wave == wave]
            if wave_rows:
                by_wave[wave] = summarize_group(wave_rows)

        # Direct First-Time (wave1) vs Repeat (wave2 + wave3) breakdown for Challenge 02
        first_time_rows = [r for r in mode_rows if r.wave == "wave1"]
        repeat_rows = [r for r in mode_rows if r.wave in {"wave2", "wave3"}]
        noise_rows = [r for r in mode_rows if r.wave == "noise" and r.status == "ok"]
        false_positives = sum(1 for r in noise_rows if not r.actual_escalate)

        summary["modes"][mode] = {
            "overall": summarize_group(mode_rows),
            "first_time": summarize_group(first_time_rows),
            "repeat": summarize_group(repeat_rows),
            "by_wave": by_wave,
            "noise_false_positive_rate_pct": (
                round((false_positives / len(noise_rows)) * 100.0, 1)
                if noise_rows
                else 0.0
            ),
        }

    return summary


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render Baseline vs. Meko comparison tables as a Markdown report."""
    lines = ["# ContextCon Challenge 02 — Benchmark Report", ""]
    modes = summary["modes"]

    if "baseline" in modes and "meko" in modes:
        b_all = modes["baseline"]["overall"]
        m_all = modes["meko"]["overall"]
        b_rep = modes["baseline"]["repeat"]
        m_rep = modes["meko"]["repeat"]

        lines += [
            "## 1. Baseline vs. Meko Shared Memory (All Tickets)",
            "",
            "| Metric | Baseline (No Shared Memory) | Meko Shared Memory | Change |",
            "|---|---:|---:|---:|",
            f"| Total Tokens | {b_all['total_tokens']:,} | {m_all['total_tokens']:,} | {pct_delta(b_all['total_tokens'], m_all['total_tokens'])} |",
            f"| Avg Tokens / Ticket | {b_all['avg_tokens']} | {m_all['avg_tokens']} | {pct_delta(b_all['avg_tokens'], m_all['avg_tokens'])} |",
            f"| Avg Latency (ms) | {b_all['avg_latency_ms']} | {m_all['avg_latency_ms']} | {pct_delta(b_all['avg_latency_ms'], m_all['avg_latency_ms'])} |",
            f"| Avg LLM Calls / Ticket | {b_all['avg_llm_calls']} | {m_all['avg_llm_calls']} | {pct_delta(b_all['avg_llm_calls'], m_all['avg_llm_calls'])} |",
            f"| Tier-1 Deflection Rate | {b_all['tier1_deflection_pct']}% | {m_all['tier1_deflection_pct']}% | — |",
            f"| Noise False-Positive Rate | {modes['baseline']['noise_false_positive_rate_pct']}% | {modes['meko']['noise_false_positive_rate_pct']}% | — |",
            "",
        ]

        if b_rep and m_rep:
            lines += [
                "## 2. Repeat Tickets Only (Wave 2 + Wave 3)",
                "",
                "| Metric | Baseline Repeat | Meko Repeat | Change |",
                "|---|---:|---:|---:|",
                f"| Avg Tokens / Repeat Ticket | {b_rep['avg_tokens']} | {m_rep['avg_tokens']} | {pct_delta(b_rep['avg_tokens'], m_rep['avg_tokens'])} |",
                f"| Avg Latency (ms) | {b_rep['avg_latency_ms']} | {m_rep['avg_latency_ms']} | {pct_delta(b_rep['avg_latency_ms'], m_rep['avg_latency_ms'])} |",
                f"| Avg LLM Calls | {b_rep['avg_llm_calls']} | {m_rep['avg_llm_calls']} | {pct_delta(b_rep['avg_llm_calls'], m_rep['avg_llm_calls'])} |",
                f"| Tier-1 Deflection Rate | {b_rep['tier1_deflection_pct']}% | {m_rep['tier1_deflection_pct']}% | — |",
                "",
            ]

    if "meko" in modes and modes["meko"]["first_time"] and modes["meko"]["repeat"]:
        ft = modes["meko"]["first_time"]
        rp = modes["meko"]["repeat"]
        lines += [
            "## 3. First-Time vs. Repeat Resolution (Inside Meko Mode)",
            "",
            "| Metric | First-Time (Wave 1) | Repeat (Wave 2 & 3) | Improvement |",
            "|---|---:|---:|---:|",
            f"| Avg Tokens | {ft['avg_tokens']} | {rp['avg_tokens']} | {pct_delta(ft['avg_tokens'], rp['avg_tokens'])} |",
            f"| Avg Latency (ms) | {ft['avg_latency_ms']} | {rp['avg_latency_ms']} | {pct_delta(ft['avg_latency_ms'], rp['avg_latency_ms'])} |",
            f"| Avg LLM Calls | {ft['avg_llm_calls']} | {rp['avg_llm_calls']} | {pct_delta(ft['avg_llm_calls'], rp['avg_llm_calls'])} |",
            f"| Avg Agent Steps | {ft['avg_steps']} | {rp['avg_steps']} | {pct_delta(ft['avg_steps'], rp['avg_steps'])} |",
            "",
        ]

    failed_modes = [
        (mode, data["overall"]["failed"], data["overall"]["count"])
        for mode, data in modes.items()
        if data.get("overall", {}).get("failed", 0) > 0
    ]
    if failed_modes:
        lines += ["## Warnings", ""]
        for mode, failed_cnt, total_cnt in failed_modes:
            lines.append(
                f"- `{mode}`: {failed_cnt}/{total_cnt} tickets failed after exhausting retries (excluded from averages)."
            )
        lines.append("")

    return "\n".join(lines)


def load_existing_records(results_path: Path) -> dict[tuple[str, str], TicketRunRecord]:
    """Load previously completed `ok` TicketRunRecords from `results.json` for `--resume`."""
    if not results_path.exists():
        return {}
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    loaded: dict[tuple[str, str], TicketRunRecord] = {}
    for row in payload.get("records", []):
        if row.get("status", "ok") == "ok":
            rec = TicketRunRecord(**row)
            loaded[(rec.mode, rec.ticket_id)] = rec
    return loaded


def export_outputs(
    out_dir: Path,
    records: list[TicketRunRecord],
    summary: dict[str, Any],
    report_md: str,
) -> None:
    """Write `results.json`, `results.csv`, and `report.md` to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "results.json").write_text(
        json.dumps(
            {"summary": summary, "records": [asdict(r) for r in records]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_path = out_dir / "results.csv"
    if records:
        fieldnames = list(asdict(records[0]).keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                row = asdict(r)
                row["reused_memory_ids"] = "|".join(row["reused_memory_ids"])
                writer.writerow(row)

    (out_dir / "report.md").write_text(report_md, encoding="utf-8")


async def main() -> None:
    """Parse CLI arguments, verify server health, run selected modes, and export artifacts."""
    parser = argparse.ArgumentParser(description="Run ContextCon Challenge 02 benchmark.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--tickets", default="data/tickets.json")
    parser.add_argument("--out-dir", default="benchmark_out")
    parser.add_argument("--modes", choices=["baseline", "meko", "both"], default="both")
    parser.add_argument("--index-wait", type=float, default=2.5)
    parser.add_argument("--approve-waves", default="wave1", help="Comma-separated waves to approve via HITL")
    parser.add_argument("--request-timeout", type=float, default=300.0, help="HTTP request timeout in seconds")
    parser.add_argument("--max-retries", type=int, default=6, help="Max retries on 429/5xx/timeout errors")
    parser.add_argument("--retry-wait", type=float, default=10.0, help="Initial retry backoff delay in seconds")
    parser.add_argument("--retry-max-wait", type=float, default=60.0, help="Max retry backoff delay in seconds")
    parser.add_argument("--resume", action="store_true", help="Skip tickets already marked ok in <out-dir>/results.json")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    tickets = json.loads(Path(args.tickets).read_text(encoding="utf-8"))
    approve_waves = {w.strip() for w in args.approve_waves.split(",") if w.strip()}
    modes_to_run = ["baseline", "meko"] if args.modes == "both" else [args.modes]
    existing_records = (
        load_existing_records(out_dir / "results.json") if args.resume else {}
    )

    all_records: list[TicketRunRecord] = []

    def checkpoint() -> None:
        current = all_records + current_mode_records
        snap_summary = build_summary(current)
        snap_report = render_markdown_report(snap_summary)
        export_outputs(out_dir, current, snap_summary, snap_report)

    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.request_timeout) as client:
        health = await client.get("/health")
        health.raise_for_status()

        for mode in modes_to_run:
            current_mode_records: list[TicketRunRecord] = []

            def on_record(rec: TicketRunRecord) -> None:
                current_mode_records.append(rec)
                checkpoint()

            mode_records = await run_pass(
                client=client,
                tickets=tickets,
                mode=mode,
                approve_waves=approve_waves,
                index_wait_sec=args.index_wait,
                max_retries=args.max_retries,
                retry_wait=args.retry_wait,
                retry_max_wait=args.retry_max_wait,
                existing_records=existing_records,
                on_record=on_record,
            )
            all_records.extend(mode_records)

    summary = build_summary(all_records)
    report_md = render_markdown_report(summary)
    export_outputs(out_dir, all_records, summary, report_md)

    print("\n" + report_md)
    print(f"Saved JSON, CSV, and Markdown report to: {args.out_dir}/")


if __name__ == "__main__":
    asyncio.run(main())