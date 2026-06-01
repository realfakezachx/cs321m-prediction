import zlib


_seen_benchmark = {}
_seen_pair = {}


def _hash01(text):
    hashed = zlib.crc32(str(text).encode("utf-8")) & 0xFFFFFFFF
    return hashed / 4294967295.0


def acquisition_function(input: dict) -> float:
    benchmark = str(input.get("benchmark", ""))
    condition = str(input.get("condition", "none") or "none")
    item = str(input.get("item_content", ""))

    benchmark_count = _seen_benchmark.get(benchmark, 0)
    pair_key = benchmark + "\t" + condition
    pair_count = _seen_pair.get(pair_key, 0)

    _seen_benchmark[benchmark] = benchmark_count + 1
    _seen_pair[pair_key] = pair_count + 1

    score = 4.0 / (1.0 + benchmark_count)
    score += 1.0 / (1.0 + pair_count)
    score += 0.01 * _hash01(item[:512])
    return float(score)
