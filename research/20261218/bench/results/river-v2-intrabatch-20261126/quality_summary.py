"""Score paired natural-stop generations using the frozen local lm-eval GSM8K task."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median
import sys

from quality import (ARCHIVE, CAPACITIES, INPUT_HASH, INPUTS, MODES, ROOT, RUN, TOKEN_LIMIT,
                     load_inputs, sampling_options, save_new, spec_hash, validate_group)


PAPER = ROOT / "River-LLM/results/paper-repro-20261110"
SCORER = PAPER / "scorer.py"
SCORE_KEYS = ("flexible", "strict")


def load_scorer():
    """Load exactly the wrapper, YAML, RegexFilter and exact match used in the archive."""
    source_hashes = json.loads((ARCHIVE / "source-sha256.json").read_text())
    files = {SCORER: source_hashes[str(SCORER.relative_to(ROOT))]}
    rules = json.loads((PAPER / "research/scorer-source-hashes.json").read_text())
    files.update({ROOT / "River-LLM" / name: digest for name, digest in rules.items()})
    for path, digest in files.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed archived scoring source: {path}")
    spec = importlib.util.spec_from_file_location("frozen_gsm8k_scorer", SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fn, path in ((module.RegexFilter, "lm_eval/filters/extraction.py"),
                     (module.exact_match_hf_evaluate, "lm_eval/api/metrics.py")):
        if Path(sys.modules[fn.__module__].__file__).resolve() != ROOT / "River-LLM" / path:
            raise ValueError(f"Incorrect imported scoring module for {path}")
    return module


def bootstrap_interval(totals, denominator):
    """Exact percentile distribution for drawing K equally sized groups K times."""
    counts = Counter(totals)
    distribution = {0: 1}
    for _ in totals:
        updated = Counter()
        for subtotal, multiplicity in distribution.items():
            for gain, count in counts.items():
                updated[subtotal + gain] += multiplicity * count
        distribution = updated
    draws = len(totals) ** len(totals)
    # Nearest ranks at 1/40 and 39/40 (a discrete percentile interval).
    ranks = [(draws + 39) // 40, (39 * draws + 39) // 40]
    cumulative = 0
    values = []
    for total, count in sorted(distribution.items()):
        cumulative += count
        while len(values) < 2 and cumulative >= ranks[len(values)]:
            values.append(100 * total / denominator)
    return values


def paired_delta(reference, candidate, cluster_size):
    """Candidate minus reference, pairing questions before resampling whole cohorts."""
    if len(reference) != len(candidate) or not reference or cluster_size <= 0 or len(reference) % cluster_size:
        raise ValueError("Incomplete or unequal matched groups")
    differences = [int(b) - int(a) for a, b in zip(reference, candidate, strict=True)]
    totals = [sum(differences[i:i + cluster_size]) for i in range(0, len(differences), cluster_size)]
    n = len(reference)
    return dict(delta_pp=100 * sum(totals) / n, cluster_bootstrap_95_pp=bootstrap_interval(totals, n),
                clusters=len(totals), cluster_size=cluster_size, cluster_net_correct=totals,
                candidate_only=differences.count(1), reference_only=differences.count(-1),
                both_correct=sum(bool(a) and bool(b) for a, b in zip(reference, candidate, strict=True)),
                both_wrong=sum(not a and not b for a, b in zip(reference, candidate, strict=True)))


def load_case(path, mode, capacity, rows):
    manifest = json.loads((path / "manifest.json").read_text())
    spec = manifest["spec"]
    if (spec["mode"] != mode or spec["batch_size"] != capacity or spec["capture_sizes"] != [capacity]
            or spec["questions"] != len(rows) or spec["input_sha256"] != INPUT_HASH
            or spec["sampling"] != sampling_options()):
        raise ValueError(f"Mismatched case configuration: {path}")
    identity = spec_hash(spec)
    complete = json.loads((path / "complete.json").read_text())
    groups, hashes = [], {}
    for i in range(0, len(rows), capacity):
        group_path = path / f"group-{i // capacity:03}.json"
        raw = group_path.read_bytes()
        hashes[group_path.name] = sha256(raw).hexdigest()
        group = json.loads(raw)
        validate_group(group, identity, i // capacity, rows[i:i + capacity])
        groups.append(group)
    if complete != dict(case_sha256=identity, questions=len(rows), group_sha256=hashes):
        raise ValueError(f"Published JSON fingerprints differ: {path}")
    return groups


def summarize_case(scorer, groups, rows, capacity):
    requests = [request for group in groups for request in group["requests"]]
    marks = scorer.score_predictions([r["text"] for r in requests], [r["answer"] for r in rows])
    stop_reasons = Counter("length" if r["finish_reason"] == "length" else
                           (f"eos/{r['token_ids'][-1]}" if r["stop_reason"] is None else str(r["stop_reason"]))
                           for r in requests)
    lengths = [len(r["token_ids"]) for r in requests]
    live_rows = Counter(step[1] for group in groups for step in group["steps"][1:])
    stats = dict(questions=len(rows), submissions=len(groups), batch_size=capacity,
                 length_limited=sum(r["finish_reason"] == "length" for r in requests),
                 stop_counts=dict(stop_reasons), mean_output_tokens=mean(lengths),
                 median_output_tokens=median(lengths), generated_tokens=sum(lengths),
                 audited_graph_replays=sum(live_rows.values()),
                 audited_padded_replays=sum(n for live, n in live_rows.items() if live < capacity),
                 live_decode_rows=sum(live * n for live, n in live_rows.items()),
                 decode_steps_by_live_rows=dict(sorted(live_rows.items())))
    for name in SCORE_KEYS:
        values = marks[name]
        totals = [sum(values[i:i + capacity]) for i in range(0, len(values), capacity)]
        stats[name] = dict(correct=sum(values), accuracy_pct=100 * sum(values) / len(values),
                           correct_by_submission=totals, cluster_bootstrap_95_pct=bootstrap_interval(totals, len(values)),
                           invalid_extractions=marks[name + "_predictions"].count("[invalid]"))
    scored = [dict(index=r["index"], prompt_sha256=r["prompt_sha256"],
                   **{key: results[i] for key, results in marks.items()})
              for i, r in enumerate(requests)]
    return stats, marks, scored


def summarize(quality_root, count):
    rows = load_inputs(count)
    scorer = load_scorer()
    cases, marks, scores = {}, {}, {}
    for cap in CAPACITIES:
        for mode in MODES:
            name = f"{mode}-b{cap}"
            groups = load_case(quality_root / name, mode, cap, rows)
            cases[name], marks[name], scores[name] = summarize_case(scorer, groups, rows, cap)
            print("QUALITY_SCORE", name, cases[name]["flexible"]["correct"],
                  cases[name]["strict"]["correct"], "/", count, flush=True)

    def compare(reference, candidate, size):
        return dict(reference=reference, candidate=candidate,
                    **{key: paired_delta(marks[reference][key], marks[candidate][key], size)
                       for key in SCORE_KEYS})

    within = {f"b{cap}": {f"{b}-minus-{a}": compare(f"{a}-b{cap}", f"{b}-b{cap}", cap)
                          for a, b in combinations(MODES, 2)}
              for cap in CAPACITIES}
    # Each B64 cohort contains two adjacent B32 cohorts. The larger cluster
    # keeps the batch companions from both configurations intact.
    sensitivity = {mode: compare(f"{mode}-b32", f"{mode}-b64", 64) for mode in MODES}
    rules = json.loads((PAPER / "research/scorer-source-hashes.json").read_text())
    protocol = dict(dataset="GSM8K/main test, first contiguous test indices, zero based",
                    questions=count, fewshot=5, fewshot_train_indices=[5238, 912, 204, 6074, 2253],
                    input_path=str(INPUTS), input_sha256=INPUT_HASH,
                    input_preparation=str(PAPER / "runner.py") + "::prepare",
                    archived_submissions=str(ARCHIVE / "quality/shared.jsonl"),
                    generation_source=str(ARCHIVE / "collect.py") + "::generate",
                    scoring_source=str(ARCHIVE / "score_quality.py") + "::main",
                    scorer=str(SCORER), scorer_sha256=sha256(SCORER.read_bytes()).hexdigest(),
                    scoring_rule_sha256=rules, scoring_python=sys.executable,
                    sampling=sampling_options(), scoring_text="Completion before the first Question: delimiter",
                    max_new_tokens=TOKEN_LIMIT,
                    cluster_interval="Exact percentile empirical cluster bootstrap, equal-sized submissions, "
                                     "2.5% and 97.5% nearest ranks. Every comparison pairs individual questions "
                                     "before resampling groups. Within-capacity groups have 32 or 64 contiguous "
                                     "questions. Cross-capacity comparisons use the common 64-question groups.",
                    scope="One fixed test prefix; B32/B64 repeat the same questions. With only "
                          f"{count // 32} and {count // 64} clusters, percentile endpoints are coarse. "
                          "Pairwise intervals are descriptive and have no multiplicity adjustment.")
    return dict(protocol=protocol, cases=cases, within_batch_size=within,
                batch_size_sensitivity=sensitivity, scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-root", type=Path, default=RUN / "quality")
    parser.add_argument("--questions", type=int, choices=(128, 256), default=256)
    parser.add_argument("--output", type=Path, default=RUN / "quality-summary.json")
    args = parser.parse_args()
    result = summarize(args.quality_root, args.questions)
    if args.output.exists():
        # JSON converts histogram keys to strings. Compare the serialized data.
        if json.loads(args.output.read_text()) != json.loads(json.dumps(result)):
            raise ValueError(f"Results changed; choose a fresh output path: {args.output}")
    else:
        save_new(args.output, result)
    print("QUALITY_SUMMARY", args.output, flush=True)


if __name__ == "__main__":
    main()
