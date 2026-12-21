#!/usr/bin/env python3
"""Build the `hiimreaLLYBOREDllm/iloveattention-macros-v1` text dataset.

Generates balanced JSONL examples across three macro-compression tasks:
  1. `macro_dereferencing`: expanding `<SYM_k>` macros, counting macro occurrences,
     and answering factual questions about entities defined inside `<DEF_k>...<END_DEF_k>`.
  2. `needle_in_haystack`: locating a unique `ERROR` line hidden at varying depths
     inside repeated `OK` status lines compressed with `<DEF_k>...<END_DEF_k>` / `<SYM_k>`.
  3. `interleaved_multi_pattern`: tracking state, counts, and values across interleaved
     code snippets and structured logs containing multiple distinct macros (`<DEF_0>`,
     `<DEF_1>`, `<DEF_2>`, ...).

Every compressed context is produced by `dynamic_attention.compressor.compress` and can
be verified for exact lossless round-trip decompression via `--verify`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked directly without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dynamic_attention.compressor import compress, decompress  # noqa: E402

DATASET_REPO_ID = "hiimreaLLYBOREDllm/iloveattention-macros-v1"
TASK_TYPES = (
    "macro_dereferencing",
    "needle_in_haystack",
    "interleaved_multi_pattern",
)

_MACRO_TOKEN_RE = re.compile(r"<(DEF|END_DEF|SYM)_(\d+)>")
_DEF_OPEN_RE = re.compile(r"<DEF_(\d+)>")

SYSTEM_PROMPTS = (
    (
        "You are a helpful assistant trained to read macro-compressed text. "
        "Definitions are wrapped in <DEF_k>...<END_DEF_k> and subsequent occurrences "
        "are replaced with <SYM_k>. Answer accurately and concisely based on the "
        "full decompressed context."
    ),
    (
        "You are a precise technical assistant. The user provides context compressed "
        "with inline macros where <DEF_k>...<END_DEF_k> defines macro k and <SYM_k> "
        "references its exact content. Resolve all macros before answering."
    ),
    (
        "You analyze macro-compressed logs, configs, and code. Each <DEF_k>...<END_DEF_k> "
        "block defines a reusable pattern referenced later by <SYM_k>. Provide exact, "
        "concise answers."
    ),
    (
        "You are an expert systems and code assistant capable of reading inline "
        "<DEF_k>...<END_DEF_k> and <SYM_k> compression macros natively. "
        "Respond directly and accurately."
    ),
)

SERVICES = (
    "auth-gateway",
    "billing-worker",
    "telemetry-ingestor",
    "checkout-api",
    "kv-router",
    "search-indexer",
    "order-ledger",
    "cache-proxy",
    "session-store",
    "media-transcoder",
    "scheduler-daemon",
    "webhook-dispatcher",
    "quota-enforcer",
    "feature-flags",
    "metrics-collector",
    "audit-sink",
    "rate-limiter",
    "inventory-sync",
    "notification-hub",
    "artifact-registry",
    "stream-router",
    "policy-engine",
    "config-watcher",
    "edge-balancer",
    "shard-coordinator",
    "batch-runner",
    "event-bridge",
    "dns-resolver",
    "trace-sampler",
    "storage-compactor",
)

REGIONS = (
    "eu-central-1",
    "eu-west-1",
    "us-east-1",
    "us-west-2",
    "ap-northeast-1",
    "ap-south-1",
    "ca-central-1",
    "sa-east-1",
)

CLUSTERS = (
    "prod-blue",
    "prod-green",
    "prod-eu-01",
    "prod-us-02",
    "canary-fra",
    "canary-iad",
    "edge-mesh-a",
    "edge-mesh-b",
    "staging-core",
    "core-compute",
)

TEAMS = (
    "platform-sre",
    "core-runtime",
    "data-infra",
    "edge-net",
    "payments-eng",
    "search-ops",
    "security-iam",
    "storage-core",
    "observability",
    "release-eng",
    "compute-mesh",
    "identity-core",
)

PROTOCOLS = ("grpc", "http2", "tls-tcp", "quic", "https")
TIERS = ("tier-0", "tier-1", "tier-2", "critical", "standard")
ENVIRONMENTS = ("production", "staging", "canary", "dr-standby")

ERROR_SPECS = (
    ("ERR_TIMEOUT_504", "upstream RPC deadline exceeded after {ms}ms on shard-{shard:02d}"),
    ("ERR_DEADLOCK_409", "write lock cycle detected for tx-{tx} on partition p{part}"),
    ("ERR_OOM_KILL_137", "worker container exceeded {mem}MiB cgroup memory ceiling"),
    ("ERR_TLS_HANDSHAKE_525", "mTLS peer certificate verification failed for {host}"),
    ("ERR_QUOTA_EXCEEDED_429", "tenant-{tenant} exceeded {rate} req/s burst allowance"),
    ("ERR_CORRUPT_CHECKSUM_512", "CRC32C mismatch on block blk-{blk} expected=0x{h1} got=0x{h2}"),
    ("ERR_SHARD_UNREACHABLE_503", "raft leader election stalled for shard-{shard:02d} after {ms}ms"),
    ("ERR_AUTH_REVOKED_401", "signing key kid-{kid} rejected as revoked by policy cache"),
    ("ERR_DISK_FULL_507", "WAL volume /var/lib/data reached 100% utilization on {host}"),
    ("ERR_SCHEMA_MISMATCH_422", "incompatible protobuf wire type on field_id={part} for tx-{tx}"),
    ("ERR_POOL_EXHAUSTED_509", "zero idle connections available in db pool after {ms}ms wait"),
    ("ERR_CIRCUIT_OPEN_502", "circuit breaker tripped after {part} consecutive 5xx failures"),
    ("ERR_LEASE_EXPIRED_410", "distributed lock lease-{blk} expired prior to commit flush"),
    ("ERR_WAL_TRUNCATED_518", "incomplete write-ahead log segment seg-{shard:02d} at offset {offset}"),
    ("ERR_DNS_NXDOMAIN_530", "service discovery lookup returned NXDOMAIN for {host}"),
    ("ERR_QUEUE_OVERFLOW_533", "bounded ring buffer dropped batch-{blk} at capacity {mem}"),
    ("ERR_SOCKET_RESET_544", "peer reset TCP stream prematurely on port {port} during sync"),
    ("ERR_REPLICATION_LAG_548", "replica lag reached {ms}ms exceeding strict read-your-writes bound"),
    ("ERR_CERT_EXPIRED_551", "leaf TLS certificate expired for ingress endpoint {host}"),
    ("ERR_SPLIT_BRAIN_555", "conflicting quorum epoch {part} observed from peer {host}"),
)

CODE_ACTIONS = (
    ("validate_signature", "sig_checks", 1),
    ("record_audit_span", "audit_events", 2),
    ("refresh_local_cache", "cache_ops", 3),
    ("emit_latency_metric", "metric_points", 4),
    ("verify_rate_budget", "budget_units", 5),
    ("sync_replica_cursor", "cursor_ticks", 2),
    ("scrub_pii_payload", "scrub_passes", 3),
    ("checkpoint_wal_batch", "wal_flushes", 4),
)


@dataclass
class ParsedMacro:
    index: int
    raw_body: str
    expanded_body: str
    sym_count: int


def parse_macros(compressed_text: str) -> dict[int, ParsedMacro]:
    """Parse `<DEF_k>...<END_DEF_k>` definitions and `<SYM_k>` reference counts."""
    macros: dict[int, ParsedMacro] = {}
    sym_counts: dict[int, int] = {}

    # Walk token stream linearly so nested macro definitions expand cleanly.
    pos = 0
    stack: list[tuple[int, list[str], list[str]]] = []

    for match in _MACRO_TOKEN_RE.finditer(compressed_text):
        kind, idx_str = match.group(1), match.group(2)
        idx = int(idx_str)
        chunk = compressed_text[pos : match.start()]
        pos = match.end()

        if chunk and stack:
            stack[-1][1].append(chunk)
            stack[-1][2].append(chunk)

        if kind == "DEF":
            stack.append((idx, [], []))
        elif kind == "END_DEF":
            if stack and stack[-1][0] == idx:
                _, raw_parts, exp_parts = stack.pop()
                raw_body = "".join(raw_parts)
                expanded_body = "".join(exp_parts)
                macros[idx] = ParsedMacro(
                    index=idx,
                    raw_body=raw_body,
                    expanded_body=expanded_body,
                    sym_count=0,
                )
                if stack:
                    stack[-1][1].append(f"<DEF_{idx}>{raw_body}<END_DEF_{idx}>")
                    stack[-1][2].append(expanded_body)
        elif kind == "SYM":
            sym_counts[idx] = sym_counts.get(idx, 0) + 1
            if stack:
                stack[-1][1].append(f"<SYM_{idx}>")
                expanded = macros[idx].expanded_body if idx in macros else f"<SYM_{idx}>"
                stack[-1][2].append(expanded)

    for idx, count in sym_counts.items():
        if idx in macros:
            macros[idx].sym_count = count

    return macros


def _unique_tags(rng: random.Random, count: int, prefix: str = "") -> list[str]:
    """Generate distinct short hex tags that avoid accidental shared prefixes."""
    tags: list[str] = []
    seen: set[str] = set()
    while len(tags) < count:
        token = f"{rng.randrange(0x1000, 0xFFFF):04x}"
        if token not in seen:
            seen.add(token)
            tags.append(f"{prefix}{token}")
    return tags


def _random_timestamp(rng: random.Random) -> str:
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    hour = rng.randint(0, 23)
    minute = rng.randint(0, 59)
    second = rng.randint(0, 59)
    return f"2026-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}Z"


def _random_host(rng: random.Random, service: str) -> str:
    node_id = rng.randint(1, 96)
    zone = rng.choice(("a", "b", "c", "d"))
    domain = rng.choice(("internal.mesh", "svc.cluster.local", "prod.infra.net"))
    return f"{service}-{zone}{node_id:02d}.{domain}"


def _build_service_profile(rng: random.Random, service: str) -> dict[str, Any]:
    port = rng.choice((443, 8080, 8443, 9000, 9090, 9091, 9443, 7443, 6379, 5432, 50051))
    team = rng.choice(TEAMS)
    region = rng.choice(REGIONS)
    cluster = rng.choice(CLUSTERS)
    protocol = rng.choice(PROTOCOLS)
    tier = rng.choice(TIERS)
    version = f"v{rng.randint(1, 4)}.{rng.randint(0, 19)}.{rng.randint(0, 9)}"
    timeout_ms = rng.choice((150, 250, 500, 750, 1000, 1500, 2500, 5000))
    host = _random_host(rng, service)
    return {
        "service": service,
        "host": host,
        "port": port,
        "team": team,
        "region": region,
        "cluster": cluster,
        "protocol": protocol,
        "tier": tier,
        "version": version,
        "timeout_ms": timeout_ms,
    }


def _format_profile_block(rng: random.Random, p: dict[str, Any], style: int) -> str:
    if style == 0:
        return (
            f"[svc={p['service']} host={p['host']} port={p['port']} "
            f"proto={p['protocol']} version={p['version']} team={p['team']} "
            f"region={p['region']} timeout_ms={p['timeout_ms']}]"
        )
    if style == 1:
        return (
            f"service={p['service']} | cluster={p['cluster']} | endpoint={p['host']}:{p['port']} "
            f"| owner={p['team']} | tier={p['tier']} | release={p['version']}"
        )
    return (
        f"spec(name='{p['service']}', host='{p['host']}', port={p['port']}, "
        f"owner='{p['team']}', region='{p['region']}', proto='{p['protocol']}', "
        f"timeout_ms={p['timeout_ms']})"
    )


def _generate_macro_dereferencing(
    rng: random.Random,
    mode: str,
    max_macros: int,
) -> tuple[str, str, str, str]:
    """Generate a `macro_dereferencing` example.

    Returns (raw_context, compressed_context, prompt, completion).
    """
    subtype = rng.choice(("expand", "count", "entity_fact", "expand_line"))
    style = rng.randint(0, 2)
    num_profiles = rng.randint(1, 3) if subtype in ("expand", "count") else rng.randint(2, 3)
    chosen_services = rng.sample(SERVICES, num_profiles)
    profiles = [_build_service_profile(rng, svc) for svc in chosen_services]
    blocks = [_format_profile_block(rng, p, style) for p in profiles]

    # Build enough repeats so both `mad` and `safe` modes reliably emit macros.
    entries: list[tuple[str, int, str]] = []
    repeat_counts = [rng.randint(5, 11) for _ in range(num_profiles)]
    total_entries = sum(repeat_counts)
    tags = _unique_tags(rng, total_entries)

    schedule: list[int] = []
    for p_idx, count in enumerate(repeat_counts):
        schedule.extend([p_idx] * count)
    rng.shuffle(schedule)

    raw_lines: list[str] = []
    for tag, p_idx in zip(tags, schedule):
        line = f"rec={tag} :: {blocks[p_idx]}"
        raw_lines.append(line)
        entries.append((tag, p_idx, line))

    raw_context = "\n".join(raw_lines)
    compressed_context = compress(raw_context, mode=mode, max_macros=max_macros)
    macros = parse_macros(compressed_context)

    # Fallback if a very small max_macros prevented expected macro creation.
    if not macros:
        extra_block = blocks[0]
        raw_lines = [f"rec={t} :: {extra_block}" for t in _unique_tags(rng, 10)]
        raw_context = "\n".join(raw_lines)
        compressed_context = compress(raw_context, mode=mode, max_macros=max_macros)
        macros = parse_macros(compressed_context)
        entries = [(line.split()[0].split("=")[1], 0, line) for line in raw_lines]

    active_macros = [m for m in macros.values() if m.sym_count >= 1]
    target_macro = rng.choice(active_macros) if active_macros else next(iter(macros.values()))
    k = target_macro.index

    header = rng.choice(
        (
            "Compressed service registry log:",
            "Compressed infrastructure telemetry:",
            "Compressed deployment audit entries:",
            "Compressed runtime catalog:",
        )
    )

    if subtype == "expand":
        question = rng.choice(
            (
                f"What exact uncompressed text does <SYM_{k}> expand to? Reply with the exact text only.",
                f"Dereference <SYM_{k}> and output its exact original string.",
                f"Expand macro <SYM_{k}> verbatim without adding extra commentary.",
            )
        )
        completion = target_macro.expanded_body
    elif subtype == "count":
        non_nested_active = [
            m
            for m in active_macros
            if not any(f"<SYM_{m.index}>" in other.raw_body for other in macros.values())
        ]
        if non_nested_active:
            target_macro = rng.choice(non_nested_active)
            k = target_macro.index
        ask_total = rng.choice((True, False)) and bool(non_nested_active)
        if ask_total:
            total_occ = 1 + target_macro.sym_count
            question = (
                f"How many times does the pattern represented by <SYM_{k}> appear in total "
                f"in the context above (counting both its initial definition and every <SYM_{k}> "
                f"reference)? Reply with the integer only."
            )
            completion = str(total_occ)
        else:
            question = (
                f"How many times does the reference token <SYM_{k}> appear in the "
                f"context above? Reply with the integer only."
            )
            completion = str(target_macro.sym_count)
    elif subtype == "entity_fact":
        # Pick an entry whose tag is immediately followed by a <SYM_*> reference in compressed_context.
        sym_candidates = [
            entry for entry in entries if f"{entry[0]}<SYM_" in compressed_context
        ]
        tag, p_idx, _ = rng.choice(sym_candidates) if sym_candidates else entries[-1]
        p = profiles[p_idx]

        fact_kind = rng.choice(("owner_port", "host_version", "region_proto"))
        if fact_kind == "owner_port":
            question = (
                f"For record rec={tag}, which team owns the service and what port does it use? "
                f"Format as 'team=<team>, port=<port>'."
            )
            completion = f"team={p['team']}, port={p['port']}"
        elif fact_kind == "host_version":
            question = (
                f"For record rec={tag}, what is the service name and host? "
                f"Format as 'service=<service>, host=<host>'."
            )
            completion = f"service={p['service']}, host={p['host']}"
        else:
            question = (
                f"For record rec={tag}, what are the service name and owner team? "
                f"Format as 'service=<service>, owner=<team>'."
            )
            completion = f"service={p['service']}, owner={p['team']}"
    else:  # expand_line
        sym_candidates = [
            entry for entry in entries if f"{entry[0]}<SYM_" in compressed_context
        ]
        tag, _, full_line = rng.choice(sym_candidates) if sym_candidates else entries[-1]
        question = (
            f"Reconstruct the full uncompressed line for record rec={tag}. "
            f"Reply with the exact decompressed line only."
        )
        completion = full_line

    prompt = f"{header}\n\n{compressed_context}\n\nQuestion: {question}"
    return raw_context, compressed_context, prompt, completion


def _generate_needle_in_haystack(
    rng: random.Random,
    mode: str,
    max_macros: int,
) -> tuple[str, str, str, str]:
    """Generate a `needle_in_haystack` example with a hidden ERROR inside repeated OK lines."""
    fmt = rng.randint(0, 3)
    service = rng.choice(SERVICES)
    region = rng.choice(REGIONS)
    cluster = rng.choice(CLUSTERS)
    host = _random_host(rng, service)
    port = rng.choice((443, 8080, 8443, 9090, 9443, 50051))
    latency = rng.randint(4, 38)
    ts = _random_timestamp(rng)

    error_code, msg_template = rng.choice(ERROR_SPECS)
    error_msg = msg_template.format(
        ms=rng.randint(1200, 15000),
        shard=rng.randint(1, 32),
        tx=f"{rng.randrange(0x100000, 0xFFFFFF):06x}",
        part=rng.randint(1, 16),
        mem=rng.choice((512, 1024, 2048, 4096, 8192)),
        host=host,
        tenant=rng.randint(100, 999),
        rate=rng.choice((500, 1000, 2500, 5000)),
        blk=f"{rng.randrange(0x1000, 0xFFFF):04x}",
        h1=f"{rng.randrange(0x10000000, 0xFFFFFFFF):08x}",
        h2=f"{rng.randrange(0x10000000, 0xFFFFFFFF):08x}",
        kid=f"{rng.randrange(100, 999)}",
        offset=rng.randint(4096, 983040),
        port=port,
    )

    if fmt == 0:
        ok_lines_pool = [
            f"[OK] service={service} region={region} host={host} status=200 health=healthy latency_ms={latency} pool=ready"
        ]
        error_line = (
            f"[ERROR] ts={ts} service={service} region={region} host={host} "
            f"code={error_code} msg=\"{error_msg}\""
        )
    elif fmt == 1:
        ok_lines_pool = [
            f"STATUS=OK | component={service} | cluster={cluster} | region={region} | queue_depth=0 | heartbeat=valid"
        ]
        error_line = (
            f"STATUS=ERROR | ts={ts} | component={service} | cluster={cluster} "
            f"| code={error_code} | detail=\"{error_msg}\""
        )
    elif fmt == 2:
        ok_lines_pool = [
            f"level=INFO state=OK svc={service} host={host} port={port} check=liveness result=pass retries=0"
        ]
        error_line = (
            f"level=ERROR ts={ts} svc={service} host={host} port={port} "
            f"code={error_code} error=\"{error_msg}\""
        )
    else:
        # Two distinct repeated OK lines (heartbeat + worker check) with 1 ERROR needle.
        aux_service = rng.choice([s for s in SERVICES if s != service])
        ok_lines_pool = [
            f"[OK] component={service} cluster={cluster} check=readiness status=200 latency_ms={latency} errors=0",
            f"[OK] component={aux_service} cluster={cluster} check=heartbeat status=200 replicas_ready=4/4 errors=0",
        ]
        error_line = (
            f"[ERROR] ts={ts} component={service} cluster={cluster} "
            f"code={error_code} msg=\"{error_msg}\""
        )

    num_ok = rng.randint(14, 56)
    if len(ok_lines_pool) == 1:
        haystack = [ok_lines_pool[0]] * num_ok
    else:
        haystack = [ok_lines_pool[i % 2] for i in range(num_ok)]

    # Place the needle across diverse depths: early, middle, late, or near edges.
    depth_bucket = rng.choice(("early", "middle", "late", "edge"))
    if depth_bucket == "early":
        insert_idx = rng.randint(2, max(2, num_ok // 5))
    elif depth_bucket == "middle":
        lo = max(2, num_ok // 3)
        hi = max(lo, (2 * num_ok) // 3)
        insert_idx = rng.randint(lo, hi)
    elif depth_bucket == "late":
        lo = max(2, (3 * num_ok) // 4)
        insert_idx = rng.randint(lo, num_ok - 2)
    else:
        insert_idx = rng.choice((1, num_ok - 1))

    haystack.insert(insert_idx, error_line)
    raw_context = "\n".join(haystack)
    compressed_context = compress(raw_context, mode=mode, max_macros=max_macros)

    ask_mode = rng.choice(("exact_line", "exact_line", "structured_fields"))
    header = rng.choice(
        (
            "Compressed health-check log stream:",
            "Compressed production monitoring output:",
            "Compressed cluster status logs:",
            "Compressed service heartbeat trace:",
        )
    )

    if ask_mode == "exact_line":
        question = rng.choice(
            (
                "One ERROR entry is hidden inside the repeated OK status lines above. "
                "Identify and return the exact ERROR line verbatim.",
                "Find the single ERROR line in the compressed log stream above and output it verbatim.",
                "Locate the hidden ERROR event among the OK lines and report the exact ERROR line.",
            )
        )
        completion = error_line
    else:
        question = (
            "Locate the hidden ERROR entry in the compressed logs above. Report its timestamp, "
            "component/service, error code, and message in the format: "
            "'ts=<ts> | service=<service> | code=<code> | message=<message>'."
        )
        completion = f"ts={ts} | service={service} | code={error_code} | message={error_msg}"

    prompt = f"{header}\n\n{compressed_context}\n\nQuestion: {question}"
    return raw_context, compressed_context, prompt, completion


def _generate_interleaved_state_log(rng: random.Random) -> tuple[str, str, str]:
    """Generate an interleaved multi-pattern state-machine log with 3 distinct patterns."""
    services = rng.sample(SERVICES, 3)
    region = rng.choice(REGIONS)
    cluster = rng.choice(CLUSTERS)

    delta_a = rng.randint(10, 45)
    delta_b = -rng.randint(5, 25)
    delta_c = rng.randint(2, 18)

    patterns = [
        (
            services[0],
            "credit_quota",
            delta_a,
            f"[STAGE=INGEST svc={services[0]} region={region} cluster={cluster} op=credit_quota delta=+{delta_a} status=committed]",
        ),
        (
            services[1],
            "debit_quota",
            delta_b,
            f"[STAGE=EXECUTE svc={services[1]} region={region} cluster={cluster} op=debit_quota delta={delta_b} status=committed]",
        ),
        (
            services[2],
            "bonus_grant",
            delta_c,
            f"[STAGE=SETTLE svc={services[2]} region={region} cluster={cluster} op=bonus_grant delta=+{delta_c} status=verified]",
        ),
    ]

    initial_balance = rng.randint(50, 250)
    counts = [rng.randint(4, 6) for _ in range(3)]
    schedule: list[int] = []
    for idx, cnt in enumerate(counts):
        schedule.extend([idx] * cnt)
    rng.shuffle(schedule)

    # Ensure interleaved ordering rather than one big block per pattern.
    while any(schedule[i] == schedule[i + 1] == schedule[i + 2] for i in range(len(schedule) - 2)):
        rng.shuffle(schedule)

    tags = _unique_tags(rng, len(schedule))
    lines = [f"INIT cluster={cluster} region={region} starting_balance={initial_balance}"]

    balance = initial_balance
    history: list[tuple[str, int, str, str, int]] = []
    for tag, pat_idx in zip(tags, schedule):
        svc, op, delta, body = patterns[pat_idx]
        balance += delta
        lines.append(f"ev={tag} {body}")
        history.append((tag, pat_idx, svc, op, balance))

    raw_context = "\n".join(lines)
    q_kind = rng.choice(("final_balance", "checkpoint_balance", "service_delta_summary"))

    if q_kind == "final_balance":
        question = (
            "Starting from starting_balance, apply every event delta in order across the "
            "interleaved macros. What is the final balance? Reply with the integer only."
        )
        completion = str(balance)
    elif q_kind == "checkpoint_balance":
        target_pos = rng.randint(len(history) // 2, len(history) - 1)
        t_tag, _, t_svc, t_op, t_bal = history[target_pos]
        question = (
            f"Immediately after event ev={t_tag}, what service executed that event, what "
            f"operation did it run, and what is the running balance? "
            f"Format as 'service=<svc>, op=<op>, balance=<int>'."
        )
        completion = f"service={t_svc}, op={t_op}, balance={t_bal}"
    else:
        chosen_idx = rng.randint(0, 2)
        c_svc, c_op, c_delta, _ = patterns[chosen_idx]
        c_count = counts[chosen_idx]
        c_net = c_count * c_delta
        question = (
            f"How many events were executed by service '{c_svc}' ({c_op}), and what was "
            f"its total net delta contribution? Format as 'count=<int>, net_delta=<int>'."
        )
        completion = f"count={c_count}, net_delta={c_net}"

    return raw_context, question, completion


def _generate_interleaved_code_snippet(rng: random.Random) -> tuple[str, str, str]:
    """Generate an interleaved multi-pattern Python snippet with 3 repeating code blocks."""
    chosen_actions = rng.sample(CODE_ACTIONS, 3)
    region = rng.choice(REGIONS)
    namespace = rng.choice(("core_pipeline", "edge_runtime", "ledger_engine", "mesh_proxy"))

    code_blocks: list[tuple[str, str, int, str]] = []
    for fn_name, metric_key, cost in chosen_actions:
        block = (
            f"    ctx.require_scope('{namespace}.{fn_name}', region='{region}')\n"
            f"    ctx.record('{metric_key}', weight={cost}, mode='strict')"
        )
        code_blocks.append((fn_name, metric_key, cost, block))

    num_handlers = rng.randint(9, 13)
    handler_tags = _unique_tags(rng, num_handlers)

    # Guarantee each of the 3 blocks appears at least 4 times across handlers.
    handler_patterns: list[list[int]] = []
    block_counts = [0, 0, 0]
    for i in range(num_handlers):
        # Assign 1 or 2 distinct blocks per handler in an interleaved mix.
        first = i % 3
        if rng.random() < 0.65:
            second = (first + rng.choice((1, 2))) % 3
            chosen = [first, second]
        else:
            chosen = [first]
        handler_patterns.append(chosen)
        for b in chosen:
            block_counts[b] += 1

    lines = [f"# Module: {namespace} (region={region})"]
    handler_records: list[tuple[str, int, list[int], int]] = []
    total_all_weight = 0

    for tag, pat_indices in zip(handler_tags, handler_patterns):
        fn = f"handle_{tag}"
        base_val = rng.randint(1, 9)
        fn_weight = base_val + sum(code_blocks[p][2] for p in pat_indices)
        total_all_weight += fn_weight
        lines.append(f"def {fn}(ctx):")
        lines.append(f"    base = {base_val}")
        for p in pat_indices:
            lines.append(code_blocks[p][3])
        lines.append(f"    return base")
        handler_records.append((fn, base_val, pat_indices, fn_weight))

    raw_context = "\n".join(lines)
    q_kind = rng.choice(("block_usage_count", "handler_weight", "both_blocks_list"))

    if q_kind == "block_usage_count":
        b_idx = rng.randint(0, 2)
        fn_name, metric_key, cost, _ = code_blocks[b_idx]
        count = block_counts[b_idx]
        total_cost = count * cost
        question = (
            f"Across all handler functions in the compressed module above, how many functions "
            f"call ctx.record('{metric_key}', ...) and what is the sum of its weight across "
            f"all those calls? Format as 'functions=<int>, total_weight=<int>'."
        )
        completion = f"functions={count}, total_weight={total_cost}"
    elif q_kind == "handler_weight":
        fn, base_val, pat_indices, fn_weight = rng.choice(handler_records)
        metrics_list = ", ".join(code_blocks[p][1] for p in pat_indices)
        question = (
            f"For function {fn}(ctx), list the metric key(s) recorded in order and compute "
            f"base + sum(recorded weights). Format as 'metrics=[<keys>], total=<int>'."
        )
        completion = f"metrics=[{metrics_list}], total={fn_weight}"
    else:
        pair = rng.sample((0, 1, 2), 2)
        a_key = code_blocks[pair[0]][1]
        b_key = code_blocks[pair[1]][1]
        matching = [
            fn
            for fn, _, pats, _ in handler_records
            if pair[0] in pats and pair[1] in pats
        ]
        question = (
            f"Which handler functions record BOTH '{a_key}' and '{b_key}'? "
            f"Reply with a comma-separated list in order of appearance, or 'none' if none."
        )
        completion = ", ".join(matching) if matching else "none"

    return raw_context, question, completion


def _generate_interleaved_request_metrics(rng: random.Random) -> tuple[str, str, str]:
    """Generate interleaved multi-service telemetry logs requiring cross-macro aggregation."""
    services = rng.sample(SERVICES, 3)
    env = rng.choice(ENVIRONMENTS)

    specs: list[tuple[str, int, int, str]] = []
    for svc in services:
        region = rng.choice(REGIONS)
        kb = rng.choice((16, 24, 32, 48, 64, 96, 128))
        lat = rng.choice((8, 12, 15, 22, 35, 45, 60))
        entry = (
            f"env={env} svc={svc} region={region} route=/v2/{svc}/dispatch "
            f"payload_kb={kb} latency_ms={lat} code=200"
        )
        specs.append((svc, kb, lat, entry))

    counts = [rng.randint(4, 6) for _ in range(3)]
    schedule: list[int] = []
    for idx, cnt in enumerate(counts):
        schedule.extend([idx] * cnt)
    rng.shuffle(schedule)
    while any(schedule[i] == schedule[i + 1] == schedule[i + 2] for i in range(len(schedule) - 2)):
        rng.shuffle(schedule)

    req_tags = _unique_tags(rng, len(schedule), prefix="req_")
    lines = [f"TRACE_HEADER env={env} total_requests={len(schedule)}"]
    trace_rows: list[tuple[str, int]] = []
    for rtag, s_idx in zip(req_tags, schedule):
        lines.append(f"id={rtag} | {specs[s_idx][3]}")
        trace_rows.append((rtag, s_idx))

    raw_context = "\n".join(lines)
    q_kind = rng.choice(("total_kb", "total_latency_pair", "lookup_req"))

    if q_kind == "total_kb":
        idx = rng.randint(0, 2)
        svc, kb, _, _ = specs[idx]
        total_kb = counts[idx] * kb
        question = (
            f"Compute the total payload_kb transferred across all requests handled by "
            f"service '{svc}'. Reply with the integer only."
        )
        completion = str(total_kb)
    elif q_kind == "total_latency_pair":
        i1, i2 = rng.sample((0, 1, 2), 2)
        svc1, _, lat1, _ = specs[i1]
        svc2, _, lat2, _ = specs[i2]
        total_lat = counts[i1] * lat1 + counts[i2] * lat2
        question = (
            f"What is the combined sum of latency_ms across all requests handled by "
            f"'{svc1}' and '{svc2}' together? Reply with the integer only."
        )
        completion = str(total_lat)
    else:
        rtag, s_idx = rng.choice(trace_rows[3:])
        svc, kb, lat, _ = specs[s_idx]
        question = (
            f"Which service handled request {rtag}, and what were its payload_kb and "
            f"latency_ms? Format as 'svc=<svc>, payload_kb=<int>, latency_ms=<int>'."
        )
        completion = f"svc={svc}, payload_kb={kb}, latency_ms={lat}"

    return raw_context, question, completion


def _generate_interleaved_multi_pattern(
    rng: random.Random,
    mode: str,
    max_macros: int,
) -> tuple[str, str, str, str]:
    """Generate an `interleaved_multi_pattern` example."""
    domain = rng.choice(("state_log", "code_snippet", "request_metrics"))
    if domain == "state_log":
        raw_context, question, completion = _generate_interleaved_state_log(rng)
        header = "Compressed interleaved pipeline execution log:"
    elif domain == "code_snippet":
        raw_context, question, completion = _generate_interleaved_code_snippet(rng)
        header = "Compressed interleaved Python handler module:"
    else:
        raw_context, question, completion = _generate_interleaved_request_metrics(rng)
        header = "Compressed interleaved multi-service request trace:"

    compressed_context = compress(raw_context, mode=mode, max_macros=max_macros)
    prompt = f"{header}\n\n{compressed_context}\n\nQuestion: {question}"
    return raw_context, compressed_context, prompt, completion


def build_example(
    idx: int,
    task_type: str,
    rng: random.Random,
    mode: str,
    max_macros: int,
    verify: bool = False,
) -> dict[str, Any]:
    """Build a single dataset example conforming to the shared JSONL schema."""
    if task_type == "macro_dereferencing":
        raw_context, compressed_context, prompt, completion = _generate_macro_dereferencing(
            rng, mode=mode, max_macros=max_macros
        )
    elif task_type == "needle_in_haystack":
        raw_context, compressed_context, prompt, completion = _generate_needle_in_haystack(
            rng, mode=mode, max_macros=max_macros
        )
    elif task_type == "interleaved_multi_pattern":
        raw_context, compressed_context, prompt, completion = _generate_interleaved_multi_pattern(
            rng, mode=mode, max_macros=max_macros
        )
    else:
        raise ValueError(f"Unknown task_type: {task_type!r}")

    raw_chars = len(raw_context)
    compressed_chars = len(compressed_context)
    compression_ratio = round(compressed_chars / raw_chars, 4) if raw_chars > 0 else 1.0
    num_macros = len(_DEF_OPEN_RE.findall(compressed_context))

    if verify:
        restored = decompress(compressed_context)
        if restored != raw_context:
            raise AssertionError(
                f"Lossless decompression mismatch on example ex_{idx:05d} ({task_type}): "
                f"len(raw)={len(raw_context)} vs len(restored)={len(restored)}"
            )
        if max_macros >= 1 and num_macros < 1:
            raise AssertionError(
                f"Expected at least 1 macro on example ex_{idx:05d} ({task_type}, mode={mode})"
            )
        if task_type == "interleaved_multi_pattern" and max_macros >= 2 and num_macros < 2:
            raise AssertionError(
                f"Expected >= 2 macros on interleaved example ex_{idx:05d} (got {num_macros})"
            )
        decompressed_prompt = decompress(prompt)
        if raw_context not in decompressed_prompt:
            raise AssertionError(
                f"Decompressed prompt missing raw context on example ex_{idx:05d}"
            )
        if _MACRO_TOKEN_RE.search(decompressed_prompt):
            raise AssertionError(
                f"Leftover macro token after decompressing prompt on example ex_{idx:05d}"
            )

    system_prompt = rng.choice(SYSTEM_PROMPTS)

    return {
        "id": f"ex_{idx:05d}",
        "task_type": task_type,
        "prompt": prompt,
        "completion": completion,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ],
        "metadata": {
            "mode": mode,
            "raw_chars": raw_chars,
            "compressed_chars": compressed_chars,
            "compression_ratio": compression_ratio,
            "num_macros": num_macros,
        },
    }


def build_dataset(
    num_examples: int,
    output_path: Path,
    seed: int = 42,
    mode: str = "mad",
    max_macros: int = 64,
    verify: bool = False,
) -> dict[str, Any]:
    """Generate `num_examples` balanced JSONL examples and write them to `output_path`."""
    if num_examples <= 0:
        raise ValueError("--num-examples must be a positive integer")
    if mode not in ("mad", "safe"):
        raise ValueError(f"--mode must be 'mad' or 'safe', got {mode!r}")
    if max_macros <= 0:
        raise ValueError("--max-macros must be a positive integer")

    rng = random.Random(seed)

    # Balanced ~1/3 split across the three task types, deterministically shuffled.
    base_count, remainder = divmod(num_examples, len(TASK_TYPES))
    task_schedule: list[str] = []
    for i, task_type in enumerate(TASK_TYPES):
        count = base_count + (1 if i < remainder else 0)
        task_schedule.extend([task_type] * count)
    rng.shuffle(task_schedule)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts_by_type: dict[str, int] = {t: 0 for t in TASK_TYPES}
    total_raw_chars = 0
    total_compressed_chars = 0
    total_macros = 0

    t0 = time.perf_counter()
    with output_path.open("w", encoding="utf-8") as fh:
        for idx, task_type in enumerate(task_schedule, start=1):
            example = build_example(
                idx=idx,
                task_type=task_type,
                rng=rng,
                mode=mode,
                max_macros=max_macros,
                verify=verify,
            )
            fh.write(json.dumps(example, ensure_ascii=False) + "\n")

            meta = example["metadata"]
            counts_by_type[task_type] += 1
            total_raw_chars += meta["raw_chars"]
            total_compressed_chars += meta["compressed_chars"]
            total_macros += meta["num_macros"]

    elapsed_sec = time.perf_counter() - t0
    avg_ratio = (
        round(total_compressed_chars / total_raw_chars, 4)
        if total_raw_chars > 0
        else 1.0
    )
    avg_macros = round(total_macros / num_examples, 2)

    return {
        "dataset_repo_id": DATASET_REPO_ID,
        "output": str(output_path),
        "num_examples": num_examples,
        "seed": seed,
        "mode": mode,
        "max_macros": max_macros,
        "verified": verify,
        "counts_by_type": counts_by_type,
        "avg_compression_ratio": avg_ratio,
        "avg_macros_per_example": avg_macros,
        "elapsed_sec": round(elapsed_sec, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Generate macro-compressed text training data for {DATASET_REPO_ID} "
            "using dynamic_attention.compressor."
        )
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=5000,
        help="Total number of JSONL examples to generate (default: 5000).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/iloveattention_macros_v1.jsonl",
        help="Destination JSONL file path (default: data/iloveattention_macros_v1.jsonl).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation (default: 42).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("mad", "safe"),
        default="mad",
        help="Compression mode passed to dynamic_attention.compressor (default: mad).",
    )
    parser.add_argument(
        "--max-macros",
        type=int,
        default=64,
        help="Maximum number of macros per example (default: 64).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify lossless decompression and macro integrity for every generated example.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stats = build_dataset(
        num_examples=args.num_examples,
        output_path=Path(args.output),
        seed=args.seed,
        mode=args.mode,
        max_macros=args.max_macros,
        verify=args.verify,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
