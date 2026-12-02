"""Latency benchmark for the pattern layer: python eval/bench_speed.py"""

import statistics
import time

from naqaab.analyzer import Analyzer

SAMPLE = (
    "Name: Rahul Sharma, DOB: 12/03/1990. Aadhaar 2345 6789 0124, PAN ABCPE1234F. "
    "Call +91 98765 43210, email rahul.s@example.co.in, UPI rahul@okaxis. "
    "Card 4111 1111 1111 1111. A/C no 50100123456789 IFSC HDFC0001234. "
    "The quarterly report covers revenue, hiring plans and the new office in Pune. "
)


def bench(text: str, runs: int = 200) -> tuple[float, float]:
    a = Analyzer()
    a.analyze(text)  # warm-up
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        a.analyze(text)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return statistics.median(times), times[int(len(times) * 0.95)]


if __name__ == "__main__":
    for kb in (1, 10, 100):
        text = (SAMPLE * (kb * 1024 // len(SAMPLE) + 1))[: kb * 1024]
        p50, p95 = bench(text, runs=200 if kb < 100 else 20)
        print(f"{kb:>4} KB  p50 {p50:8.2f} ms  p95 {p95:8.2f} ms")
