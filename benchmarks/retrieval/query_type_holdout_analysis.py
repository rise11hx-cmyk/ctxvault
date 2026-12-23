#!/usr/bin/env python3
"""DS1223_AM A17: offline query-type holdout failure analysis.

This script performs a descriptive, pre-registered secondary analysis of the
fixed-split rankings already archived by DS1219_v2 A17.  It does NOT build an
index, call a network service, tune a threshold, or modify any upstream file.

Strategies compared (identical definitions to DS1223 A17):
  vector       : archived vector-only ranking
  existing     : archived share10_floor10 RRF hybrid ranking
  conservative : existing if its top-1 equals vector top-1, else vector

Pre-registered query-type rules and the SHA-256 50/50 analysis/holdout split
are documented in 09_REPORTS/DS1223_AM/A17/PREREGISTRATION.md.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

DATASETS = ["nfcorpus", "scifact", "cosqa", "stackoverflow-qa"]
CODE_DATASETS = ["cosqa", "stackoverflow-qa"]
NL_DATASETS = ["nfcorpus", "scifact"]
EXISTING_KEY = "share10_floor10"
QUERY_TYPES = ["code_syntax", "identifier_only", "short_keyword", "natural_language"]

# Reused verbatim from DS1219_v2 sweep_benchmark.py for comparability.
IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9]*[0-9_][A-Za-z0-9_]*|"
    r"[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z]?[0-9]*)(?![A-Za-z0-9_])"
)

# Pre-registered structural code-syntax markers (see PREREGISTRATION.md §2).
CODE_PATTERNS = {
    "newline_tab": re.compile(r"[\n\t]"),
    "backtick": re.compile(r"`"),
    "url": re.compile(r"https?://"),
    "brace_semi": re.compile(r"[{};]"),
    "arrow_scope": re.compile(r"::|->|=>"),
    "html_tag": re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s+[^>]*)?>"),
    "assignment": re.compile(r"(?<![<>!])=(?!=)"),
    "line_code": re.compile(
        r"(?m)^\s*(?:import|from|def|class|SELECT|INSERT|UPDATE|DELETE)\s+(?:\w|['\"`])"
    ),
    "prompt": re.compile(r"(?m)^\s*(?:\$|>|>>>)\s"),
}

QUESTION_RE = re.compile(
    r"\?|^\s*(?:how|what|why|when|where|which|who|can|do|does|is|are|should|"
    r"could|would|did|will|has|have|i'm|i am|i have|i want|i need)\b",
    re.I,
)

EPS = 1e-12


def classify_query(text: str) -> dict:
    """Apply the pre-registered query-type hierarchy and binary flags."""
    tokens = text.split()
    code_hits = [name for name, pattern in CODE_PATTERNS.items() if pattern.search(text)]
    has_ident = bool(IDENT_RE.search(text))
    question = bool(QUESTION_RE.search(text))
    if code_hits:
        qtype = "code_syntax"
    elif has_ident:
        qtype = "identifier_only"
    elif len(tokens) <= 4 and not question:
        qtype = "short_keyword"
    else:
        qtype = "natural_language"
    return {
        "query_type": qtype,
        "code_syntax_hits": code_hits,
        "has_identifier": has_ident,
        "question_form": question,
        "token_count": len(tokens),
        "char_count": len(text),
    }


def hash_split(dataset: str, qid: str) -> str:
    digest = hashlib.sha256(f"{dataset}:{qid}".encode("utf-8")).digest()
    return "analysis" if digest[0] % 2 == 0 else "holdout"


def apply_conservative_fallback(vector_ranking: list[str], existing_ranking: list[str]) -> list[str]:
    if not vector_ranking or not existing_ranking or existing_ranking[0] != vector_ranking[0]:
        return list(vector_ranking)
    return list(existing_ranking)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pinned(dataset: str, pinned: dict, manifest: dict) -> dict:
    corpus, queries, qrels = pinned["corpus"], pinned["queries"], pinned["qrels"]
    pairs = [f"{qid}\t{did}" for qid, rels in qrels.items() for did in rels]
    lengths = [len(t) for t in corpus.values()]
    got = {
        "pinned_counts": {
            "corpus": len(corpus),
            "queries": len(queries),
            "positive_pairs": sum(len(v) for v in qrels.values()),
            "corpus_total_chars": sum(lengths),
            "corpus_mean_chars": round(statistics.mean(lengths), 1),
            "corpus_max_chars": max(lengths),
        },
        "digests": {
            "corpus_ids_sha256": _sha("\n".join(sorted(corpus))),
            "query_ids_sha256": _sha("\n".join(sorted(queries))),
            "qrel_pairs_sha256": _sha("\n".join(sorted(pairs))),
            "corpus_texts_sha256": _sha("\n".join(f"{cid}\t{corpus[cid]}" for cid in sorted(corpus))),
            "queries_text_sha256": _sha("\n".join(f"{qid}\t{queries[qid]}" for qid in sorted(queries))),
        },
    }
    ok = (got["pinned_counts"] == manifest.get("pinned_counts")
          and got["digests"] == manifest.get("digests"))
    return {"ok": ok, "computed": got, "expected_counts": manifest.get("pinned_counts"),
            "expected_digests": manifest.get("digests")}


def metrics_for(rankings: dict, qrels: dict, qids: list[str], k: int) -> dict:
    precisions, recalls, rrs, ndcgs = [], [], [], []
    for qid in qids:
        returned = rankings[qid]
        relevant = qrels[qid]
        top = returned[:k]
        hits = [d for d in top if d in relevant]
        precisions.append(len(hits) / k)
        recalls.append(len(hits) / len(relevant))
        rr = 0.0
        for i, d in enumerate(top, 1):
            if d in relevant:
                rr = 1.0 / i
                break
        rrs.append(rr)
        dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(top) if d in relevant)
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
        ndcgs.append(dcg / ideal if ideal > 0 else 0.0)
    return {
        "P@k": round(statistics.mean(precisions) * 100, 2),
        "R@k": round(statistics.mean(recalls) * 100, 2),
        "MRR": round(statistics.mean(rrs), 4),
        "nDCG@k": round(statistics.mean(ndcgs), 4),
        "k": k,
    }


def recall_at_k(returned: list[str], relevant: set[str], k: int) -> float:
    return len([d for d in returned[:k] if d in relevant]) / len(relevant)


def paired_bootstrap(records: list[dict], other_key: str, base_key: str,
                     n_boot: int = 2000, seed: int = 7) -> dict:
    """Paired percentile bootstrap over query-level R@5 differences."""
    diffs = [r[other_key] - r[base_key] for r in records]
    n = len(diffs)
    mean = sum(diffs) / n
    wins = sum(1 for d in diffs if d > EPS)
    losses = sum(1 for d in diffs if d < -EPS)
    out = {
        "delta_R5_pp": round(mean * 100, 2),
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "n_queries": n,
    }
    if n < 10:
        out["ci95_pp"] = None
        out["ci_note"] = "omitted: n<10 (pre-registered)"
        return out
    rng = random.Random(seed)
    rr = rng.randrange
    boots = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += diffs[rr(n)]
        boots.append(total / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]
    out["ci95_pp"] = [round(lo * 100, 2), round(hi * 100, 2)]
    return out


def point_delta(records: list[dict], other_key: str, base_key: str) -> dict:
    diffs = [r[other_key] - r[base_key] for r in records]
    wins = sum(1 for d in diffs if d > EPS)
    losses = sum(1 for d in diffs if d < -EPS)
    return {
        "delta_R5_pp": round(sum(diffs) / len(diffs) * 100, 2),
        "ci95_pp": None,
        "ci_note": "not computed for auxiliary flag slice",
        "wins": wins,
        "losses": losses,
        "ties": len(diffs) - wins - losses,
        "n_queries": len(diffs),
    }


def summarize_records(records: list[dict], compute_ci: bool = True) -> dict:
    n = len(records)
    if n == 0:
        return {"n_queries": 0}
    mean_r5 = {
        "vector": round(statistics.mean(r["r5_vector"] for r in records) * 100, 2),
        "existing": round(statistics.mean(r["r5_existing"] for r in records) * 100, 2),
        "conservative": round(statistics.mean(r["r5_conservative"] for r in records) * 100, 2),
    }
    tokens = [r["token_count"] for r in records]
    existing_failures = sum(1 for r in records if r["existing_failure"])
    conservative_failures = sum(1 for r in records if r["conservative_failure"])
    triggered = sum(1 for r in records if r["triggered"])
    top1_changed = sum(1 for r in records if r["top1_changed"])
    top5_changed = sum(1 for r in records if r["top5_set_changed"])
    kept = [r for r in records if not r["triggered"]]
    injected = sum(r["injected_count"] for r in records)
    injected_rel = sum(r["injected_relevant"] for r in records)
    removed_rel = sum(r["removed_relevant"] for r in records)
    out = {
        "n_queries": n,
        "token_mean": round(statistics.mean(tokens), 1),
        "token_median": round(statistics.median(tokens), 1),
        "share_has_identifier_pct": round(100 * sum(r["has_identifier"] for r in records) / n, 1),
        "share_question_form_pct": round(100 * sum(r["question_form"] for r in records) / n, 1),
        "mean_R5_pct": mean_r5,
        "existing_minus_vector": (paired_bootstrap(records, "r5_existing", "r5_vector")
                                  if compute_ci else point_delta(records, "r5_existing", "r5_vector")),
        "conservative_minus_vector": (paired_bootstrap(records, "r5_conservative", "r5_vector")
                                      if compute_ci else point_delta(records, "r5_conservative", "r5_vector")),
        "counts": {
            "existing_failures": existing_failures,
            "existing_failure_pct": round(100 * existing_failures / n, 2),
            "existing_gains": sum(1 for r in records if r["existing_gain"]),
            "conservative_failures": conservative_failures,
            "conservative_failure_pct": round(100 * conservative_failures / n, 2),
            "conservative_gains": sum(1 for r in records if r["conservative_gain"]),
            "rescued_vs_existing": sum(1 for r in records if r["rescued"]),
            "blocked_gain_vs_existing": sum(1 for r in records if r["blocked_gain"]),
            "triggered": triggered,
            "kept_hybrid": n - triggered,
            "triggered_pct": round(100 * triggered / n, 1),
            "top1_changed": top1_changed,
            "top5_set_changed": top5_changed,
            "top5_set_changed_pct": round(100 * top5_changed / n, 1),
            "top1_agree_top5_set_changed": sum(1 for r in kept if r["top5_set_changed"]),
            "conservative_failures_kept": sum(1 for r in records if r["conservative_failure"] and not r["triggered"]),
            "conservative_failures_triggered": sum(1 for r in records if r["conservative_failure"] and r["triggered"]),
            "injected_docs": injected,
            "injected_relevant": injected_rel,
            "injection_precision_pct": round(100 * injected_rel / injected, 2) if injected else None,
            "removed_relevant_docs": removed_rel,
        },
    }
    return out


def record_from_rankings(dataset: str, qid: str, query_text: str, vector: list[str],
                         existing: list[str], qrels: set[str]) -> dict:
    classif = classify_query(query_text)
    conservative = apply_conservative_fallback(vector, existing)
    triggered = (not vector) or (not existing) or vector[0] != existing[0]
    top1_changed = bool(vector and existing and vector[0] != existing[0]) or (not vector) or (not existing)
    v5, h5, c5 = vector[:5], existing[:5], conservative[:5]
    v_set, h_set, c_set = set(v5), set(h5), set(c5)
    r5v = recall_at_k(vector, qrels, 5)
    r5e = recall_at_k(existing, qrels, 5)
    r5c = recall_at_k(conservative, qrels, 5)
    injected = h_set - v_set
    injected_rel = injected & qrels
    removed_rel = (v_set - h_set) & qrels
    existing_failure = r5e < r5v - EPS
    existing_gain = r5e > r5v + EPS
    conservative_failure = r5c < r5v - EPS
    conservative_gain = r5c > r5v + EPS
    rescued = existing_failure and r5c > r5e + EPS
    blocked_gain = existing_gain and r5c < r5e - EPS
    return {
        "dataset": dataset,
        "qid": qid,
        "query_text": query_text,
        "split": hash_split(dataset, qid),
        **classif,
        "r5_vector": r5v,
        "r5_existing": r5e,
        "r5_conservative": r5c,
        "r10_vector": recall_at_k(vector, qrels, 10),
        "r10_existing": recall_at_k(existing, qrels, 10),
        "r10_conservative": recall_at_k(conservative, qrels, 10),
        "triggered": triggered,
        "top1_changed": top1_changed,
        "top5_set_changed": v_set != h_set,
        "existing_failure": existing_failure,
        "existing_gain": existing_gain,
        "conservative_failure": conservative_failure,
        "conservative_gain": conservative_gain,
        "rescued": rescued,
        "blocked_gain": blocked_gain,
        "injected_count": len(injected),
        "injected_relevant": len(injected_rel),
        "removed_relevant": len(removed_rel),
        "relevant_docs": sorted(qrels),
        "vector_top5": v5,
        "existing_top5": h5,
        "conservative_top5": c5,
    }


def _snippet(text: str, limit: int = 260) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def type_distribution(records: list[dict]) -> dict:
    counts = Counter(r["query_type"] for r in records)
    n = len(records)
    return {qt: {"n": counts.get(qt, 0), "pct": round(100 * counts.get(qt, 0) / n, 1) if n else 0.0}
            for qt in QUERY_TYPES}


def by_type(records: list[dict], compute_ci: bool = True) -> dict:
    out = {}
    for qt in QUERY_TYPES:
        subset = [r for r in records if r["query_type"] == qt]
        if subset:
            out[qt] = summarize_records(subset, compute_ci=compute_ci)
    return out


def by_flag(records: list[dict], flag: str) -> dict:
    out = {}
    for val in (True, False):
        subset = [r for r in records if bool(r[flag]) is val]
        if subset:
            out["true" if val else "false"] = summarize_records(subset, compute_ci=False)
    return out


def failure_composition(records: list[dict]) -> dict:
    out = {"all": type_distribution(records)}
    for key, field in (("existing_failures", "existing_failure"),
                       ("conservative_failures", "conservative_failure")):
        subset = [r for r in records if r[field]]
        out[key] = {"n": len(subset), "types": type_distribution(subset)}
    return out


def load_dataset(dataset: str, pinned_dir: Path, manifests_dir: Path, rankings_dir: Path) -> dict:
    pinned_path = pinned_dir / f"{dataset}.json.gz"
    manifest_path = manifests_dir / f"{dataset}.manifest.json"
    rankings_path = rankings_dir / f"{dataset}_main.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with gzip.open(pinned_path, "rt", encoding="utf-8") as fh:
        pinned = json.load(fh)
    verification = verify_pinned(dataset, pinned, manifest)
    if not verification["ok"]:
        raise SystemExit(f"pinned manifest mismatch for {dataset}")
    archived = json.loads(rankings_path.read_text(encoding="utf-8"))
    pq = archived["per_query_rankings"]
    if "vector" not in pq or EXISTING_KEY not in pq:
        raise SystemExit(f"missing required rankings in {rankings_path}")
    queries = pinned["queries"]
    qrels = {q: set(v) for q, v in pinned["qrels"].items()}
    qids = sorted(queries)
    missing = [q for q in qids if q not in pq["vector"] or q not in pq[EXISTING_KEY]]
    if missing:
        raise SystemExit(f"{dataset}: missing rankings for {len(missing)} queries, e.g. {missing[:3]}")
    vector = {q: list(pq["vector"][q]) for q in qids}
    existing = {q: list(pq[EXISTING_KEY][q]) for q in qids}
    conservative = {q: apply_conservative_fallback(vector[q], existing[q]) for q in qids}
    records = [
        record_from_rankings(dataset, q, queries[q], vector[q], existing[q], qrels[q])
        for q in qids
    ]
    # Archive consistency check for vector and existing (recompute metrics from rankings).
    mapped = {"vector": vector, "existing": existing, "conservative": conservative}
    consistency = {}
    all_ok = True
    for name, archived_name in (("vector", "vector"), ("existing", EXISTING_KEY)):
        for k, mkey in ((5, "k5"), (10, "k10")):
            got = metrics_for(mapped[name], qrels, qids, k)
            exp = archived["metrics"][archived_name][mkey]
            ok = (abs(got["R@k"] - exp["R@k"]) <= 0.005 and abs(got["P@k"] - exp["P@k"]) <= 0.005
                  and abs(got["MRR"] - exp["MRR"]) <= 0.00005
                  and abs(got["nDCG@k"] - exp["nDCG@k"]) <= 0.00005)
            consistency[f"{name}_{mkey}"] = {"ok": ok, "computed": got, "archived": exp}
            all_ok = all_ok and ok
    return {
        "dataset": dataset,
        "inputs": {
            "pinned_path": str(pinned_path),
            "manifest_path": str(manifest_path),
            "rankings_path": str(rankings_path),
            "pinned_sha256": _sha_file(pinned_path),
            "manifest_sha256": _sha_file(manifest_path),
            "rankings_sha256": _sha_file(rankings_path),
            "archived_generated_at": archived.get("generated_at"),
            "archived_config": archived.get("config"),
        },
        "manifest_verification": verification,
        "archive_consistency": {"ok": all_ok, "checks": consistency},
        "records": records,
        "qrels": qrels,
        "queries": queries,
        "mapped": mapped,
    }


def build_dataset_result(data: dict) -> dict:
    records = data["records"]
    splits = {
        "full": records,
        "analysis": [r for r in records if r["split"] == "analysis"],
        "holdout": [r for r in records if r["split"] == "holdout"],
    }
    split_results = {}
    for split_name, subset in splits.items():
        split_results[split_name] = {
            "overall": summarize_records(subset),
            "by_type": by_type(subset),
            "by_has_identifier": by_flag(subset, "has_identifier"),
            "by_question_form": by_flag(subset, "question_form"),
            "failure_composition": failure_composition(subset),
        }
    failures = sorted([r for r in records if r["conservative_failure"]], key=lambda r: r["qid"])
    examples = []
    for r in failures[:2]:
        examples.append({
            "qid": r["qid"],
            "query_type": r["query_type"],
            "query": _snippet(r["query_text"]),
            "r5": {"vector": round(r["r5_vector"], 4), "existing": round(r["r5_existing"], 4),
                   "conservative": round(r["r5_conservative"], 4)},
            "triggered": r["triggered"],
            "top1_changed": r["top1_changed"],
            "top5_set_changed": r["top5_set_changed"],
            "injected_docs": r["injected_count"],
            "injected_relevant": r["injected_relevant"],
            "removed_relevant": r["removed_relevant"],
            "vector_top5": r["vector_top5"],
            "existing_top5": r["existing_top5"],
        })
    return {
        "dataset": data["dataset"],
        "inputs": data["inputs"],
        "manifest_verification": {
            "ok": data["manifest_verification"]["ok"],
            "pinned_counts": data["manifest_verification"]["computed"]["pinned_counts"],
            "digests": data["manifest_verification"]["computed"]["digests"],
        },
        "archive_consistency": data["archive_consistency"],
        "type_distribution": {k: type_distribution(v) for k, v in splits.items()},
        "splits": split_results,
        "failure_examples": {
            "selection_rule": "first two qids in lexical order among conservative failures (full split)",
            "examples": examples,
        },
    }


def build_family_result(family_name: str, datasets: list[str], all_data: dict) -> dict:
    records = []
    for ds in datasets:
        records.extend(all_data[ds]["records"])
    splits = {
        "full": records,
        "analysis": [r for r in records if r["split"] == "analysis"],
        "holdout": [r for r in records if r["split"] == "holdout"],
    }
    per_dataset = {}
    for ds in datasets:
        recs = all_data[ds]["records"]
        summ = summarize_records(recs)
        per_dataset[ds] = {
            "n_queries": len(recs),
            "existing_minus_vector": summ["existing_minus_vector"],
            "conservative_minus_vector": summ["conservative_minus_vector"],
            "type_distribution": type_distribution(recs),
        }
    out = {
        "datasets": datasets,
        "per_dataset": per_dataset,
        "splits": {},
    }
    for split_name, subset in splits.items():
        out["splits"][split_name] = {
            "overall": summarize_records(subset),
            "by_type": by_type(subset),
            "by_has_identifier": by_flag(subset, "has_identifier"),
            "by_question_form": by_flag(subset, "question_form"),
            "failure_composition": failure_composition(subset),
        }
    return out


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def fmt_delta(delta: dict | None) -> str:
    if not delta:
        return "—"
    s = f"{delta['delta_R5_pp']:+.2f}pp"
    if delta.get("ci95_pp") is not None:
        s += f" [{delta['ci95_pp'][0]:+.2f},{delta['ci95_pp'][1]:+.2f}]"
    else:
        s += " (n<10, no CI)"
    s += f" ({delta['wins']}/{delta['losses']}/{delta['ties']})"
    return s


def write_markdown_tables(out_path: Path, result: dict) -> None:
    lines = ["# 查询类型留出失败分析 · 自动生成表", ""]
    lines.append("由 `query_type_holdout_analysis.py` 生成；Δ 为相对 vector-only 的 R@5（pp），括号为 W/L/T，CI 为 paired bootstrap 95%（2000 次，seed 7；n<10 按事前登记省略）。")
    lines.append("")

    # Table A: dataset totals
    lines.append("## A. 数据集总体（full 固定切分；与 DS1223 结果交叉核对）")
    lines.append("")
    rows = []
    for ds in DATASETS:
        d = result["datasets"][ds]
        o = d["splits"]["full"]["overall"]
        rows.append([
            ds, str(o["n_queries"]), f"{o['mean_R5_pct']['vector']:.2f}",
            fmt_delta(o["existing_minus_vector"]), fmt_delta(o["conservative_minus_vector"]),
            str(o["counts"]["triggered"]), str(o["counts"]["conservative_failures"]),
            f"{o['counts']['injection_precision_pct']:.2f}%" if o["counts"]["injection_precision_pct"] is not None else "—",
            str(o["counts"]["kept_hybrid"]), str(o["counts"]["top1_agree_top5_set_changed"]),
        ])
    lines.append(md_table(["dataset", "n", "vector R@5", "existing−vector (CI) W/L/T",
                           "conservative−vector (CI) W/L/T", "triggered", "cons failures",
                           "注入精度", "kept", "kept top5 changed"], rows))
    lines.append("")

    # Table B: type composition
    lines.append("## B. 查询类型构成（full）")
    lines.append("")
    rows = []
    for ds in DATASETS:
        dist = result["datasets"][ds]["type_distribution"]["full"]
        rows.append([ds] + [f"{dist[qt]['n']} ({dist[qt]['pct']:.1f}%)" for qt in QUERY_TYPES])
    for fam in ("code", "nl"):
        dist = result["families"][fam]["splits"]["full"]["overall"]
        # derive composition from by_type counts
        bt = result["families"][fam]["splits"]["full"]["by_type"]
        n = dist["n_queries"]
        rows.append([f"{fam} (all)", *[f"{bt[qt]['n_queries']} ({100*bt[qt]['n_queries']/n:.1f}%)" if qt in bt else "0 (0.0%)" for qt in QUERY_TYPES]])
    lines.append(md_table(["dataset/family", *QUERY_TYPES], rows))
    lines.append("")

    # Table C1: type performance full per dataset
    lines.append("## C1. 按数据集的查询类型分层表现（full）")
    lines.append("")
    rows = []
    for ds in DATASETS:
        bt = result["datasets"][ds]["splits"]["full"]["by_type"]
        for qt in QUERY_TYPES:
            if qt not in bt:
                continue
            s = bt[qt]
            rows.append([
                ds, qt, str(s["n_queries"]), f"{s['token_mean']:.1f}/{s['token_median']:.1f}",
                f"{s['mean_R5_pct']['vector']:.2f}", f"{s['mean_R5_pct']['existing']:.2f}",
                f"{s['mean_R5_pct']['conservative']:.2f}",
                fmt_delta(s["existing_minus_vector"]), fmt_delta(s["conservative_minus_vector"]),
                str(s["counts"]["conservative_failures"]), str(s["counts"]["existing_failures"]),
            ])
    lines.append(md_table(["dataset", "type", "n", "tokens mean/med", "vector R@5", "existing R@5",
                           "conservative R@5", "existing−vector", "conservative−vector",
                           "cons fail", "existing fail"], rows))
    lines.append("")

    # Table C2: mechanism counts full
    lines.append("## C2. 机制计数（full）：触发、top-1/top-5、注入与救回")
    lines.append("")
    rows = []
    for ds in DATASETS:
        bt = result["datasets"][ds]["splits"]["full"]["by_type"]
        for qt in QUERY_TYPES:
            if qt not in bt:
                continue
            s = bt[qt]
            c = s["counts"]
            rows.append([
                ds, qt, str(s["n_queries"]), f"{c['triggered_pct']:.1f}%",
                str(c["top5_set_changed"]), str(c["top1_agree_top5_set_changed"]),
                str(c["rescued_vs_existing"]), str(c["blocked_gain_vs_existing"]),
                str(c["conservative_failures_kept"]), str(c["conservative_failures_triggered"]),
                f"{c['injected_docs']}/{c['injected_relevant']}",
                f"{c['injection_precision_pct']:.2f}%" if c["injection_precision_pct"] is not None else "—",
                str(c["removed_relevant_docs"]),
            ])
    lines.append(md_table(["dataset", "type", "n", "trigger", "top5 changed", "kept top5 changed",
                           "rescued", "blocked gain", "cons fail kept", "cons fail triggered",
                           "injected docs/rel", "inj precision", "removed rel docs"], rows))
    lines.append("")

    # Table D: code vs nl family summary
    lines.append("## D. 代码组 vs 自然语言组（full，按查询汇总；描述性）")
    lines.append("")
    rows = []
    for fam_name, fam in (("code", "code"), ("nl", "nl")):
        for split in ("full",):
            overall = result["families"][fam]["splits"][split]["overall"]
            rows.append([
                fam, split, str(overall["n_queries"]),
                f"{overall['mean_R5_pct']['vector']:.2f}", f"{overall['mean_R5_pct']['existing']:.2f}",
                f"{overall['mean_R5_pct']['conservative']:.2f}",
                fmt_delta(overall["existing_minus_vector"]),
                fmt_delta(overall["conservative_minus_vector"]),
                str(overall["counts"]["conservative_failures"]),
                f"{overall['counts']['injection_precision_pct']:.2f}%" if overall["counts"]["injection_precision_pct"] is not None else "—",
            ])
    lines.append(md_table(["family", "split", "n", "vector R@5", "existing R@5", "conservative R@5",
                           "existing−vector", "conservative−vector", "cons fail", "inj precision"], rows))
    lines.append("")
    rows = []
    for fam in ("code", "nl"):
        bt = result["families"][fam]["splits"]["full"]["by_type"]
        for qt in QUERY_TYPES:
            if qt not in bt:
                continue
            s = bt[qt]
            c = s["counts"]
            rows.append([
                fam, qt, str(s["n_queries"]), f"{s['mean_R5_pct']['vector']:.2f}",
                fmt_delta(s["existing_minus_vector"]), fmt_delta(s["conservative_minus_vector"]),
                str(c["existing_failures"]), str(c["conservative_failures"]),
                str(c["rescued_vs_existing"]), str(c["blocked_gain_vs_existing"]),
                str(c["top1_agree_top5_set_changed"]),
                f"{c['injection_precision_pct']:.2f}%" if c["injection_precision_pct"] is not None else "—",
            ])
    lines.append(md_table(["family", "type", "n", "vector R@5", "existing−vector", "conservative−vector",
                           "existing fail", "cons fail", "rescued", "blocked gain", "kept top5 changed", "inj precision"], rows))
    lines.append("")

    # Table E: holdout confirmation by dataset and type
    lines.append("## E. 留出半（holdout）方向确认（每数据集）")
    lines.append("")
    rows = []
    for ds in DATASETS:
        for split in ("analysis", "holdout"):
            o = result["datasets"][ds]["splits"][split]["overall"]
            rows.append([
                ds, split, str(o["n_queries"]), f"{o['mean_R5_pct']['vector']:.2f}",
                fmt_delta(o["existing_minus_vector"]), fmt_delta(o["conservative_minus_vector"]),
                str(o["counts"]["conservative_failures"]),
            ])
    lines.append(md_table(["dataset", "split", "n", "vector R@5", "existing−vector", "conservative−vector", "cons fail"], rows))
    lines.append("")
    rows = []
    for ds in DATASETS:
        bt = result["datasets"][ds]["splits"]["holdout"]["by_type"]
        for qt in QUERY_TYPES:
            if qt not in bt:
                continue
            s = bt[qt]
            rows.append([
                ds, qt, str(s["n_queries"]), f"{s['mean_R5_pct']['vector']:.2f}",
                fmt_delta(s["existing_minus_vector"]), fmt_delta(s["conservative_minus_vector"]),
                str(s["counts"]["conservative_failures"]),
            ])
    lines.append(md_table(["dataset", "type", "n", "vector R@5", "existing−vector", "conservative−vector", "cons fail"], rows))
    lines.append("")

    # Table F: failure composition
    lines.append("## F. 失败查询的类型构成（full）")
    lines.append("")
    rows = []
    for ds in DATASETS:
        comp = result["datasets"][ds]["splits"]["full"]["failure_composition"]
        for label, key in (("all", "all"), ("existing_fail", "existing_failures"),
                           ("conservative_fail", "conservative_failures")):
            block = comp[key] if key != "all" else comp["all"]
            n = block["n"] if key != "all" else sum(v["n"] for v in block.values())
            parts = []
            for qt in QUERY_TYPES:
                if key == "all":
                    c = block[qt]["n"]
                else:
                    c = block["types"].get(qt, {"n": 0})["n"]
                parts.append(f"{qt}:{c}")
            rows.append([ds, label, str(n), ", ".join(parts)])
    lines.append(md_table(["dataset", "subset", "n", "counts by type"], rows))
    lines.append("")

    # Table G: examples
    lines.append("## G. 确定性失败样例（每数据集按 qid 字典序前 2 个 conservative 失败）")
    lines.append("")
    rows = []
    for ds in DATASETS:
        for ex in result["datasets"][ds]["failure_examples"]["examples"]:
            rows.append([
                ds, ex["qid"], ex["query_type"], f"{ex['r5']['vector']:.2f}/{ex['r5']['existing']:.2f}/{ex['r5']['conservative']:.2f}",
                str(ex["triggered"]), str(ex["top5_set_changed"]),
                f"{ex['injected_docs']}/{ex['injected_relevant']}", str(ex["removed_relevant"]),
                ex["query"].replace("|", "\\|"),
            ])
    lines.append(md_table(["dataset", "qid", "type", "R@5 v/ex/cons", "triggered", "top5 changed",
                           "inj docs/rel", "removed rel", "query snippet"], rows))
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def selftest() -> None:
    # Classification edge cases including a backtick in a Python string.
    assert classify_query("python3 ctypes return float array")["query_type"] == "identifier_only"
    assert classify_query("How do I read a file?")["query_type"] == "natural_language"
    assert classify_query("fava beans")["query_type"] == "short_keyword"
    assert classify_query("what is a bean")["query_type"] == "natural_language"
    assert classify_query("use `x = 1` here")["query_type"] == "code_syntax"
    assert classify_query("see https://example.com")["query_type"] == "code_syntax"
    assert classify_query("plain text sentence with many words in it")["query_type"] == "natural_language"
    # Deterministic split, exhaustive and mutually exclusive.
    splits = {hash_split("cosqa", f"q{i}") for i in range(100)}
    assert splits == {"analysis", "holdout"}
    qids = [f"q{i}" for i in range(100)]
    assert all(hash_split("cosqa", q) in ("analysis", "holdout") for q in qids)
    # Fallback semantics.
    assert apply_conservative_fallback(["a", "b"], ["a", "c"]) == ["a", "c"]
    assert apply_conservative_fallback(["a", "b"], ["x", "y"]) == ["a", "b"]
    assert apply_conservative_fallback([], ["x"]) == []
    # Recall denominator is len(relevant), not min(5, len(relevant)).
    assert abs(recall_at_k(["a", "b", "c"], {"a", "x", "y", "z"}, 5) - 0.25) < 1e-12
    # Zero-difference bootstrap interval is [0, 0].
    recs = [{"r5_vector": 0.5, "r5_existing": 0.5, "r5_conservative": 0.5} for _ in range(12)]
    boot = paired_bootstrap(recs, "r5_existing", "r5_vector")
    assert boot["delta_R5_pp"] == 0.0 and boot["ci95_pp"] == [0.0, 0.0]
    # Bootstrap is omitted for n<10.
    small = [{"r5_vector": 0.5, "r5_existing": 0.5, "r5_conservative": 0.5} for _ in range(3)]
    assert paired_bootstrap(small, "r5_existing", "r5_vector")["ci95_pp"] is None
    # Manifest verification rejects a tampered expectation.
    pinned = {"corpus": {"d1": "abc", "d2": "de"}, "queries": {"q1": "x"},
              "qrels": {"q1": ["d1"]}}
    manifest = {"pinned_counts": {"corpus": 2, "queries": 1, "positive_pairs": 1,
                                  "corpus_total_chars": 5, "corpus_mean_chars": 2.5,
                                  "corpus_max_chars": 3},
                "digests": {}}
    # Build expected digests by calling once with placeholder then reusing computed.
    probe = verify_pinned("x", pinned, {"pinned_counts": manifest["pinned_counts"], "digests": {}})
    manifest["digests"] = probe["computed"]["digests"]
    assert verify_pinned("x", pinned, manifest)["ok"] is True
    manifest["pinned_counts"]["queries"] = 2
    assert verify_pinned("x", pinned, manifest)["ok"] is False
    print("SELFTEST_OK: 6 groups of assertions passed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pinned-dir", default=None, help="directory containing <dataset>.json.gz")
    ap.add_argument("--manifests-dir", default=None, help="directory containing <dataset>.manifest.json")
    ap.add_argument("--rankings-dir", default=None, help="directory containing <dataset>_main.json")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.pinned_dir or not args.manifests_dir or not args.rankings_dir or not args.output_dir:
        raise SystemExit("--pinned-dir, --manifests-dir, --rankings-dir and --output-dir are required")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pinned_dir = Path(args.pinned_dir)
    manifests_dir = Path(args.manifests_dir)
    rankings_dir = Path(args.rankings_dir)

    all_data = {}
    results = {}
    for ds in DATASETS:
        data = load_dataset(ds, pinned_dir, manifests_dir, rankings_dir)
        if not data["archive_consistency"]["ok"]:
            raise SystemExit(f"archive consistency failed for {ds}")
        all_data[ds] = data
        results[ds] = build_dataset_result(data)

    families = {
        "code": build_family_result("code", CODE_DATASETS, all_data),
        "nl": build_family_result("nl", NL_DATASETS, all_data),
    }
    payload = {
        "schema_version": 1,
        "description": "DS1223_AM A17 offline query-type holdout failure analysis; no new retrieval, no threshold tuning",
        "constants": {
            "datasets": DATASETS,
            "code_datasets": CODE_DATASETS,
            "nl_datasets": NL_DATASETS,
            "existing_key": EXISTING_KEY,
            "query_types": QUERY_TYPES,
            "identifier_regex": IDENT_RE.pattern,
            "code_patterns": {k: v.pattern for k, v in CODE_PATTERNS.items()},
            "question_regex": QUESTION_RE.pattern,
            "split_rule": "analysis iff sha256(f'{dataset}:{qid}').digest()[0] % 2 == 0 else holdout",
            "bootstrap": {"n_boot": 2000, "seed": 7, "ci": "percentile 95%; omitted if n<10"},
            "recall_definition": "hits in top-5 / len(all relevant docs for query)",
        },
        "datasets": results,
        "families": families,
    }
    json_path = out_dir / "query_type_holdout_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path = out_dir / "query_type_holdout_tables.md"
    write_markdown_tables(md_path, payload)

    # Compact stdout summary for the command log.
    print("=== DS1223_AM A17 query-type holdout analysis ===")
    for ds in DATASETS:
        d = results[ds]
        print(f"{ds}: manifest_ok={d['manifest_verification']['ok']} archive_ok={d['archive_consistency']['ok']} "
              f"queries={d['splits']['full']['overall']['n_queries']}")
        for split in ("full", "analysis", "holdout"):
            o = d["splits"][split]["overall"]
            print(f"  {split}: n={o['n_queries']} R5_v={o['mean_R5_pct']['vector']:.2f} "
                  f"d_ex={o['existing_minus_vector']['delta_R5_pp']:+.2f} "
                  f"d_cons={o['conservative_minus_vector']['delta_R5_pp']:+.2f} "
                  f"cons_fail={o['counts']['conservative_failures']}")
        dist = d["type_distribution"]["full"]
        print("  types: " + ", ".join(f"{qt}={dist[qt]['n']}" for qt in QUERY_TYPES))
    for fam in ("code", "nl"):
        o = families[fam]["splits"]["full"]["overall"]
        print(f"family {fam}: n={o['n_queries']} R5_v={o['mean_R5_pct']['vector']:.2f} "
              f"d_ex={o['existing_minus_vector']['delta_R5_pp']:+.2f} "
              f"d_cons={o['conservative_minus_vector']['delta_R5_pp']:+.2f} "
              f"cons_fail={o['counts']['conservative_failures']}")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()