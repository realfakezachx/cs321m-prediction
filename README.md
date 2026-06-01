# Predictive Evaluation Submission

This folder contains the code used for our final Codabench submission.

The submission predicts whether a subject model will pass a benchmark item. At
test time the platform calls:

```python
predict(input: dict, labeled: list[dict] | None = None) -> float
```

where `input` has four string fields: `benchmark`, `condition`,
`subject_content`, and `item_content`. If adaptive labels are available, they
are passed through `labeled`.

## Files

```text
model.py
labeling.py
residual_artifacts.json
requirements.txt
models.txt
README.md
```

`handout.pdf` is only the course handout. It is useful for reference, but it is
not needed inside the Codabench zip.

## Method

The model is intentionally small because the evaluation container has strict
runtime constraints.

The prediction has three parts:

1. A benchmark prior. The code starts from the global pass rate, then adjusts it
   using benchmark and benchmark-condition rates saved in
   `residual_artifacts.json`.
2. A hashed residual model. Subject metadata, benchmark name, condition, and
   item text are tokenized and mapped into 32,768 hash buckets with `crc32`.
   The saved linear weights give a small correction to the prior.
3. Online calibration. If the platform reveals a few labels for the current
   round, the prediction is nudged toward the observed global and
   benchmark-specific pass rates.

The acquisition function in `labeling.py` is also simple. It gives higher scores
to examples from benchmarks and benchmark-condition pairs that have appeared
less often so far in the candidate stream. A small deterministic hash term is
added only to break ties.

## Runtime

The submission uses only the Python standard library. `requirements.txt` is
empty on purpose, and `models.txt` does not list any HuggingFace models.

To smoke-test locally:

```bash
python - <<'PY'
from model import predict
from labeling import acquisition_function

x = {
    "benchmark": "MMLU",
    "condition": "zero-shot",
    "subject_content": "Name: Llama-3-8B-Instruct\nOrganization: Meta",
    "item_content": "What is the capital of France?",
}

print(predict(x, labeled=[]))
print(acquisition_function(x))
PY
```

Both functions should return native Python floats. `predict` should return a
number between 0 and 1, and `acquisition_function` should return a finite score.

## Submission Note

When zipping for Codabench or Gradescope, put the files at the root of the zip.
Do not zip the parent folder itself. The zip should open directly to
`model.py`, `labeling.py`, and `residual_artifacts.json`.
