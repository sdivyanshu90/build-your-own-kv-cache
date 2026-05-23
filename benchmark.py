"""Benchmark: paged-KV vs. naive-contiguous allocation.

Simulates ``N`` requests with Poisson-distributed arrivals, drives them
to completion through the scheduler, and compares the paged engine
against a hypothetical naive engine that pre-allocates ``max_seq_len``
slots per sequence.

Usage:
    python benchmark.py --num-requests 200 --avg-output-len 96

The benchmark uses the CPU reference attention backend so it can run
without a GPU.  Throughput numbers therefore reflect scheduler /
allocator overhead, not real attention latency.  Pass
``--simulate-step-ms`` to model a realistic per-step compute time.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from typing import List, Optional

from kv_cache_engine import (
    BlockTable,
    KVCacheConfig,
    MetricsCollector,
    SamplingParams,
    Scheduler,
    Sequence,
    SequenceGroup,
    SequenceStatus,
)

logger = logging.getLogger("benchmark")


# ---------------------------------------------------------------------------
# Workload generator
# ---------------------------------------------------------------------------


@dataclass
class Request:
    request_id: str
    prompt_len: int
    output_len: int
    arrival_time: float
    shared_prefix_id: Optional[int] = None  # for prefix-sharing scenarios


def generate_workload(
    num_requests: int,
    avg_prompt_len: int,
    avg_output_len: int,
    arrival_rate_hz: float,
    shared_prefix_fraction: float = 0.0,
    seed: int = 0,
) -> List[Request]:
    rng = random.Random(seed)
    requests: List[Request] = []
    t = 0.0
    num_prefix_pools = max(1, int(num_requests * 0.05))
    for i in range(num_requests):
        prompt_len = max(1, int(rng.gauss(avg_prompt_len, avg_prompt_len * 0.3)))
        output_len = max(1, int(rng.expovariate(1.0 / avg_output_len)))
        inter_arrival = rng.expovariate(arrival_rate_hz)
        t += inter_arrival
        prefix_id = (
            rng.randrange(num_prefix_pools)
            if rng.random() < shared_prefix_fraction
            else None
        )
        requests.append(
            Request(
                request_id=f"req-{i}",
                prompt_len=prompt_len,
                output_len=output_len,
                arrival_time=t,
                shared_prefix_id=prefix_id,
            )
        )
    return requests


def _materialise_prompt(
    rng: random.Random, req: Request, prefix_pools: dict
) -> List[int]:
    if req.shared_prefix_id is not None:
        prefix = prefix_pools.setdefault(
            req.shared_prefix_id,
            [rng.randrange(1, 32000) for _ in range(64)],
        )
        body_len = max(1, req.prompt_len - len(prefix))
        return list(prefix) + [rng.randrange(1, 32000) for _ in range(body_len)]
    return [rng.randrange(1, 32000) for _ in range(req.prompt_len)]


# ---------------------------------------------------------------------------
# Paged-engine run
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    name: str
    throughput_tokens_per_sec: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_latency_ms: float
    gpu_cache_peak_usage_perc: float
    prefix_cache_hit_rate: float
    blocks_allocated: int
    blocks_capacity: int
    num_preemptions: int
    wall_seconds: float
    completed_requests: int


def run_paged(
    config: KVCacheConfig,
    requests: List[Request],
    simulate_step_ms: float = 0.0,
) -> RunResult:
    scheduler = Scheduler(config=config)
    metrics = MetricsCollector(scheduler=scheduler, prefix_cache=scheduler.prefix_cache)
    rng = random.Random(0)
    prefix_pools: dict = {}

    pending = list(requests)
    sg_arrival: dict = {}
    completed: dict = {}
    peak_alloc = 0
    t0 = time.perf_counter()
    sim_time = 0.0

    while pending or scheduler.has_unfinished_seqs():
        # Admit any requests whose arrival_time has passed.
        while pending and pending[0].arrival_time <= sim_time:
            req = pending.pop(0)
            params = SamplingParams(max_tokens=req.output_len, n=1)
            bt = BlockTable(config.block_size, scheduler.gpu_allocator)
            prompt = _materialise_prompt(rng, req, prefix_pools)
            seq = Sequence(prompt_token_ids=prompt, sampling_params=params, block_table=bt)
            sg = SequenceGroup(request_id=req.request_id, seqs=[seq], sampling_params=params)
            scheduler.add_seq_group(sg)
            sg_arrival[req.request_id] = sim_time

        step_start = time.perf_counter()
        output = scheduler.schedule()
        # Simulate worker: append one fake token per running seq.
        for sgm in output.scheduled_seq_groups:
            if sgm.is_prompt:
                continue
            for sg in list(scheduler.running):
                if sg.request_id == sgm.request_id:
                    for seq in sg.get_seqs(SequenceStatus.RUNNING):
                        if not seq.is_finished:
                            seq.append_token_id(1)
                            seq.check_stop()
        # Track finished groups.
        for sg in list(scheduler.running) + list(scheduler.swapped):
            if sg.is_finished() and sg.request_id not in completed:
                completed[sg.request_id] = sim_time - sg_arrival.get(sg.request_id, sim_time)
        for sg in list(scheduler.waiting):
            if sg.is_finished() and sg.request_id not in completed:
                completed[sg.request_id] = sim_time - sg_arrival.get(sg.request_id, sim_time)

        scheduler.free_finished_seq_groups()
        step_real = time.perf_counter() - step_start
        sim_time += max(step_real, simulate_step_ms / 1000.0)
        metrics.record_step(output, step_time_s=max(step_real, simulate_step_ms / 1000.0))
        for req_id, latency_s in completed.items():
            if req_id in sg_arrival:
                metrics.record_request_finished(
                    prompt_len=0, output_len=0,  # unused for the agg
                    latency_ms=latency_s * 1000.0,
                )
                del sg_arrival[req_id]
        peak_alloc = max(peak_alloc, scheduler.gpu_allocator.get_num_allocated_blocks())

    wall = time.perf_counter() - t0
    m = metrics.get_metrics()
    total_tokens = sum(r.output_len for r in requests if r.request_id in completed)
    return RunResult(
        name="paged",
        throughput_tokens_per_sec=total_tokens / wall if wall > 0 else 0.0,
        p50_latency_ms=m.p50_latency_ms,
        p95_latency_ms=m.p95_latency_ms,
        p99_latency_ms=m.p99_latency_ms,
        avg_latency_ms=m.avg_latency_ms,
        gpu_cache_peak_usage_perc=peak_alloc / scheduler.gpu_allocator.num_total_blocks,
        prefix_cache_hit_rate=m.prefix_cache_hit_rate,
        blocks_allocated=peak_alloc,
        blocks_capacity=scheduler.gpu_allocator.num_total_blocks,
        num_preemptions=m.num_preemptions,
        wall_seconds=wall,
        completed_requests=len(completed),
    )


# ---------------------------------------------------------------------------
# Naive (contiguous) baseline
# ---------------------------------------------------------------------------


def run_naive(
    config: KVCacheConfig,
    requests: List[Request],
) -> RunResult:
    """Approximate a naive engine that reserves max_seq_len blocks per request.

    With paged accounting we already know the total bytes available
    (``max_num_blocks * bytes_per_block``).  The naive scheme allocates
    ``ceil(max_seq_len / block_size)`` blocks at admit time and holds
    them until the sequence finishes.

    If the per-request reservation exceeds the entire pool, naive
    can serve at most one request at a time (and only if a single one
    fits at all -- otherwise the result is empty).
    """
    blocks_per_seq = (config.max_seq_len + config.block_size - 1) // config.block_size
    capacity = config.max_num_blocks
    max_concurrent = max(1, capacity // blocks_per_seq)
    in_flight: List[Request] = []
    completed: List[Request] = []
    pending = list(requests)
    sim_time = 0.0
    t0 = time.perf_counter()

    # Track per-request remaining output budget.
    remaining = {r.request_id: r.output_len for r in requests}
    latencies: List[float] = []
    arrival: dict = {}

    while pending or in_flight:
        # Admit
        while pending and pending[0].arrival_time <= sim_time and \
              len(in_flight) < max_concurrent:
            req = pending.pop(0)
            in_flight.append(req)
            arrival[req.request_id] = sim_time

        # Advance one "step": each in-flight seq emits one token.
        sim_time += 0.001
        finished_now = []
        for req in in_flight:
            remaining[req.request_id] -= 1
            if remaining[req.request_id] <= 0:
                finished_now.append(req)
        for r in finished_now:
            in_flight.remove(r)
            completed.append(r)
            latencies.append((sim_time - arrival[r.request_id]) * 1000.0)

        if not in_flight and not pending:
            break
        # If the queue is jammed (no admit possible, nothing in flight),
        # bump sim_time to the next arrival.
        if pending and not in_flight:
            sim_time = max(sim_time, pending[0].arrival_time)

    wall = time.perf_counter() - t0
    total_tokens = sum(r.output_len for r in completed)
    sorted_lat = sorted(latencies) if latencies else [0.0]
    def pct(p): return sorted_lat[max(0, int(p * (len(sorted_lat) - 1)))]
    return RunResult(
        name="naive",
        throughput_tokens_per_sec=total_tokens / wall if wall > 0 else 0.0,
        p50_latency_ms=pct(0.5),
        p95_latency_ms=pct(0.95),
        p99_latency_ms=pct(0.99),
        avg_latency_ms=statistics.mean(latencies) if latencies else 0.0,
        gpu_cache_peak_usage_perc=min(1.0, len(completed) * blocks_per_seq / capacity)
            if completed else 0.0,
        prefix_cache_hit_rate=0.0,
        blocks_allocated=min(capacity, len(in_flight) * blocks_per_seq),
        blocks_capacity=capacity,
        num_preemptions=0,
        wall_seconds=wall,
        completed_requests=len(completed),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_table(results: List[RunResult]) -> None:
    cols = [
        "name", "throughput_tokens_per_sec", "p50_latency_ms",
        "p95_latency_ms", "p99_latency_ms", "avg_latency_ms",
        "gpu_cache_peak_usage_perc", "prefix_cache_hit_rate",
        "num_preemptions", "completed_requests", "wall_seconds",
    ]
    widths = [max(len(c), 12) for c in cols]
    header = " | ".join(f"{c:>{w}}" for c, w in zip(cols, widths))
    print(header)
    print("-" * len(header))
    for r in results:
        row = []
        d = asdict(r)
        for c, w in zip(cols, widths):
            v = d[c]
            if isinstance(v, float):
                row.append(f"{v:>{w}.4f}")
            else:
                row.append(f"{v:>{w}}")
        print(" | ".join(row))


def _write_csv(results: List[RunResult], path: str) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--avg-prompt-len", type=int, default=128)
    parser.add_argument("--avg-output-len", type=int, default=128)
    parser.add_argument("--arrival-rate-hz", type=float, default=20.0)
    parser.add_argument("--num-gpu-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--simulate-step-ms", type=float, default=0.5,
                        help="Pretend the worker takes this long per step.")
    parser.add_argument("--shared-prefix-fraction", type=float, default=0.0)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--csv", type=str, default=None,
                        help="Optional path to write the comparison CSV.")
    parser.add_argument("--skip-naive", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = KVCacheConfig(
        num_layers=2, num_heads=4, head_dim=32,
        block_size=args.block_size,
        max_num_blocks=args.num_gpu_blocks,
        num_cpu_blocks=args.num_gpu_blocks // 2,
        max_seq_len=args.max_seq_len,
        max_num_seqs=128,
        max_num_batched_tokens=2048,
        enable_prefix_caching=args.enable_prefix_caching,
        watermark=0.0,
        device="cpu",
    )

    requests = generate_workload(
        num_requests=args.num_requests,
        avg_prompt_len=args.avg_prompt_len,
        avg_output_len=args.avg_output_len,
        arrival_rate_hz=args.arrival_rate_hz,
        shared_prefix_fraction=args.shared_prefix_fraction,
        seed=args.seed,
    )

    print(f"Generated {len(requests)} requests "
          f"(avg prompt={args.avg_prompt_len}, avg output={args.avg_output_len}, "
          f"rate={args.arrival_rate_hz} Hz, shared_prefix_frac={args.shared_prefix_fraction})")
    results: List[RunResult] = []
    print("Running paged engine...")
    results.append(run_paged(config, requests, simulate_step_ms=args.simulate_step_ms))
    if not args.skip_naive:
        print("Running naive baseline...")
        results.append(run_naive(config, requests))

    print()
    _print_table(results)
    if args.csv:
        _write_csv(results, args.csv)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
