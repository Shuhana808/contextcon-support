import argparse
import asyncio
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import httpx


@dataclass
class TicketRunRecord:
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


def pct_delta(baseline: float, meko: float) -> str:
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
) -> list[TicketRunRecord]:
    use_shared_memory = mode == "meko"
    records: list[TicketRunRecord] = []
    pending_index_wait = False

    print(f"\n=== Starting pass: {mode.upper()} ({len(tickets)} tickets) ===")

    for idx, t in enumerate(tickets, start=1):
        wave = t["wave"]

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

        resp = await client.post("/api/tickets/solve", json=payload)
        resp.raise_for_status()
        res = resp.json()

        metrics = res["metrics"]
        trace = res["trace"]
        candidate_id = res.get("candidate_learning_id")
        hitl_action = "none"

        # Simulate the Human-in-the-Loop gate in Meko mode
        if use_shared_memory and candidate_id:
            if wave in approve_waves:
                approve_resp = await client.post(
                    f"/api/hitl/{candidate_id}/approve",
                    json={
                        "reviewer": "benchmark_support_lead",
                        "promote_to_shared": True,
                        "notes": f"Auto-approved {wave} fix for cluster {t.get('cluster_id')}",
                    },
                )
                approve_resp.raise_for_status()
                hitl_action = "approved"
                pending_index_wait = True
            else:
                reject_resp = await client.post(f"/api/hitl/{candidate_id}/reject")
                reject_resp.raise_for_status()
                hitl_action = "rejected"

        # Expected escalation: Baseline always escalates novel/repeat issues;
        # Meko escalates Wave 1 (first encounter) and Noise, deflects Wave 2 & 3.
        expected_escalate = (
            True if not use_shared_memory else wave in {"wave1", "noise"}
        )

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

        status_tag = "ESCALATED" if record.actual_escalate else "TIER-1 HIT"
        print(
            f"  [{idx:02d}/{len(tickets)}] {t['ticket_id']} ({wave:<5}) -> "
            f"{status_tag:<10} | {record.total_tokens:>5} tok | "
            f"{record.llm_calls} calls | {record.latency_ms:>5} ms | HITL: {hitl_action}"
        )

    return records


def summarize_group(rows: list[TicketRunRecord]) -> dict[str, Any]:
    if not rows:
        return {}
    total_tokens = sum(r.total_tokens for r in rows)
    deflected = sum(1 for r in rows if not r.actual_escalate)
    correct_routing = sum(1 for r in rows if r.actual_escalate == r.expected_escalate)

    return {
        "count": len(rows),
        "total_tokens": total_tokens,
        "avg_tokens": round(mean(r.total_tokens for r in rows), 1),
        "avg_latency_ms": round(mean(r.latency_ms for r in rows), 1),
        "avg_llm_calls": round(mean(r.llm_calls for r in rows), 2),
        "avg_steps": round(mean(r.steps_count for r in rows), 2),
        "tier1_deflection_pct": round((deflected / len(rows)) * 100.0, 1),
        "routing_accuracy_pct": round((correct_routing / len(rows)) * 100.0, 1),
    }


def build_summary(records: list[TicketRunRecord]) -> dict[str, Any]:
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
        noise_rows = [r for r in mode_rows if r.wave == "noise"]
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

    return "\n".join(lines)


def export_outputs(
    out_dir: Path,
    records: list[TicketRunRecord],
    summary: dict[str, Any],
    report_md: str,
) -> None:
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
    parser = argparse.ArgumentParser(description="Run ContextCon Challenge 02 benchmark.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--tickets", default="data/tickets.json")
    parser.add_argument("--out-dir", default="benchmark_out")
    parser.add_argument("--modes", choices=["baseline", "meko", "both"], default="both")
    parser.add_argument("--index-wait", type=float, default=2.5)
    parser.add_argument("--approve-waves", default="wave1", help="Comma-separated waves to approve via HITL")
    args = parser.parse_args()

    tickets = json.loads(Path(args.tickets).read_text(encoding="utf-8"))
    approve_waves = {w.strip() for w in args.approve_waves.split(",") if w.strip()}
    modes_to_run = ["baseline", "meko"] if args.modes == "both" else [args.modes]

    all_records: list[TicketRunRecord] = []
    async with httpx.AsyncClient(base_url=args.base_url, timeout=120.0) as client:
        health = await client.get("/health")
        health.raise_for_status()

        for mode in modes_to_run:
            mode_records = await run_pass(
                client=client,
                tickets=tickets,
                mode=mode,
                approve_waves=approve_waves,
                index_wait_sec=args.index_wait,
            )
            all_records.extend(mode_records)

    summary = build_summary(all_records)
    report_md = render_markdown_report(summary)
    export_outputs(Path(args.out_dir), all_records, summary, report_md)

    print("\n" + report_md)
    print(f"Saved JSON, CSV, and Markdown report to: {args.out_dir}/")


if __name__ == "__main__":
    asyncio.run(main())