import json
import math
import os
import re
import zlib


HERE = os.path.dirname(__file__) or "."
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+.#/-]*|\d+(?:\.\d+)?")

MIN_PROB = 1e-6
MAX_PROB = 1.0 - 1e-6
PRIOR_FLOOR = 0.42
PRIOR_CEILING = 0.86

LABEL_GLOBAL_WEIGHT = 0.12
LABEL_BENCH_WEIGHT = 0.08
GLOBAL_LABEL_PRIOR = 180.0
BENCH_LABEL_PRIOR = 60.0

with open(os.path.join(HERE, "residual_artifacts.json"), "r", encoding="utf-8") as f:
    ARTIFACTS = json.load(f)

TEST_PRIOR = float(ARTIFACTS.get("test_prior", 0.65))
PUBLIC_GLOBAL = float(ARTIFACTS.get("public_global", TEST_PRIOR))
BENCHMARK_ALPHA = float(ARTIFACTS.get("benchmark_alpha", 0.35))
CONDITION_ALPHA = float(ARTIFACTS.get("condition_alpha", 0.10))
N_FEATURES = int(ARTIFACTS.get("n_features", 32768))
RESIDUAL_SCALE = float(ARTIFACTS.get("residual_scale", 0.0))
INTERCEPT = float(ARTIFACTS.get("intercept", 0.0))
BENCH_RATE = ARTIFACTS.get("benchmark_rate", {})
PAIR_RATE = ARTIFACTS.get("benchmark_condition_rate", {})
WEIGHTS = {int(k): float(v) for k, v in ARTIFACTS.get("weights", {}).items()}

_LAST_LABELED_OBJECT = None
_LAST_LABEL_STATS = None
_ITEM_TOKEN_CACHE = {}


def _stable_hash(text):
    return zlib.crc32(str(text).encode("utf-8")) & 0xFFFFFFFF


def _clip_prior(p):
    return min(PRIOR_CEILING, max(PRIOR_FLOOR, float(p)))


def _pair_key(benchmark, condition):
    return str(benchmark) + "\t" + str(condition)


def _subject_name(text):
    text = str(text or "")
    if text.startswith("Name:"):
        return text.split("\n", 1)[0].split(":", 1)[1].strip()
    return text


def _tokenize(text, max_unigrams=48, max_bigrams=32):
    tokens = [t.lower() for t in TOKEN_RE.findall(str(text or "")) if len(t) <= 48]
    tokens = [t for t in tokens if len(t) > 1 or t.isdigit()]
    tokens = tokens[:max_unigrams]
    bigrams = [a + " " + b for a, b in zip(tokens, tokens[1:])][:max_bigrams]
    return tokens + bigrams


def _base_probability(example):
    benchmark = str(example.get("benchmark", ""))
    condition = str(example.get("condition", "none") or "none")

    bench_rate = float(BENCH_RATE.get(benchmark, PUBLIC_GLOBAL))
    pair_rate = float(PAIR_RATE.get(_pair_key(benchmark, condition), bench_rate))

    p = TEST_PRIOR
    p += BENCHMARK_ALPHA * (bench_rate - PUBLIC_GLOBAL)
    p += CONDITION_ALPHA * (pair_rate - bench_rate)
    return _clip_prior(p)


def _item_feature_indices(benchmark, item_content):
    key = benchmark + "\t" + str(item_content or "")
    cached = _ITEM_TOKEN_CACHE.get(key)
    if cached is not None:
        return cached

    indices = []
    for token in _tokenize(item_content):
        indices.append(_stable_hash("T=" + token) % N_FEATURES)
        indices.append(_stable_hash("BT=" + benchmark + "\t" + token) % N_FEATURES)

    indices = list(dict.fromkeys(indices))
    if len(_ITEM_TOKEN_CACHE) < 20000:
        _ITEM_TOKEN_CACHE[key] = indices
    return indices


def _feature_indices(example):
    subject = _subject_name(example.get("subject_content", ""))
    benchmark = str(example.get("benchmark", ""))
    condition = str(example.get("condition", "none") or "none")

    indices = [
        _stable_hash("S=" + subject) % N_FEATURES,
        _stable_hash("B=" + benchmark) % N_FEATURES,
        _stable_hash("C=" + condition) % N_FEATURES,
        _stable_hash("SB=" + subject + "\t" + benchmark) % N_FEATURES,
        _stable_hash("BC=" + benchmark + "\t" + condition) % N_FEATURES,
    ]
    indices.extend(_item_feature_indices(benchmark, example.get("item_content", "")))
    return list(dict.fromkeys(indices))


def _residual(example):
    indices = _feature_indices(example)
    if not indices:
        return INTERCEPT

    value = 1.0 / math.sqrt(len(indices))
    score = INTERCEPT
    for index in indices:
        score += WEIGHTS.get(index, 0.0) * value
    return score


def _label_stats(labeled):
    global _LAST_LABELED_OBJECT, _LAST_LABEL_STATS

    if not labeled:
        return TEST_PRIOR, {}
    if labeled is _LAST_LABELED_OBJECT:
        return _LAST_LABEL_STATS

    total = 0.0
    count = 0.0
    by_benchmark = {}

    for example in labeled:
        try:
            y = int(example.get("label"))
        except Exception:
            continue
        if y not in (0, 1):
            continue

        total += y
        count += 1.0
        benchmark = str(example.get("benchmark", ""))
        bucket = by_benchmark.setdefault(benchmark, [0.0, 0.0])
        bucket[0] += y
        bucket[1] += 1.0

    if count == 0.0:
        stats = (TEST_PRIOR, {})
    else:
        global_center = (total + GLOBAL_LABEL_PRIOR * TEST_PRIOR) / (count + GLOBAL_LABEL_PRIOR)
        bench_centers = {}
        for benchmark, (bench_total, bench_count) in by_benchmark.items():
            base = TEST_PRIOR + BENCHMARK_ALPHA * (
                float(BENCH_RATE.get(benchmark, PUBLIC_GLOBAL)) - PUBLIC_GLOBAL
            )
            bench_centers[benchmark] = (
                bench_total + BENCH_LABEL_PRIOR * base
            ) / (bench_count + BENCH_LABEL_PRIOR)
        stats = (global_center, bench_centers)

    _LAST_LABELED_OBJECT = labeled
    _LAST_LABEL_STATS = stats
    return stats


def predict(input: dict, labeled: list[dict] | None = None) -> float:
    p = _base_probability(input)
    p += RESIDUAL_SCALE * _residual(input)

    if labeled:
        global_center, bench_centers = _label_stats(labeled)
        benchmark = str(input.get("benchmark", ""))
        p += LABEL_GLOBAL_WEIGHT * (global_center - TEST_PRIOR)
        if benchmark in bench_centers:
            p += LABEL_BENCH_WEIGHT * (bench_centers[benchmark] - p)

    p = _clip_prior(p)
    return float(min(MAX_PROB, max(MIN_PROB, p)))
