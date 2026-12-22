"""DS1223 A17: compare vector-only, existing hybrid fusion, and a conservative
top-1-agreement fallback on the four fixed-split retrieval datasets.

Inputs are the fixed splits and per-query rankings from the DS1219_v2 A17
benchmark (the same pinned files whose manifests are re-verified here).  The
conservative fallback is deterministic and query-local:

    if existing_hybrid[q][0] == vector_only[q][0]:
        conservative[q] = existing_hybrid[q]
    else:
        conservative[q] = vector_only[q]       # fall back for the whole query

That is: keep lexical fusion only when it agrees with the vector leg's leader;
if the keyword leg changes the top answer, answer vector-only instead.

Outputs JSON metrics/CI/query examples and a Markdown summary. No network.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

DATASETS = ["nfcorpus", "scifact", "cosqa", "stackoverflow-qa"]
EXISTING_KEY = "share10_floor10"   # status-quo PR #75 rule: max(10, 10% of chunks), RRF k=60
TOP_K_REPORT = (5, 10)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def apply_conservative_fallback(vector_ranking: list[str], existing_ranking: list[str]) -> list[str]:
    """Return vector-only when the existing fusion changes the top-1 answer.

    The fallback is deterministic and query-local: a lexical rewrite of the
    leader is treated as a reason to distrust the whole fused list for that
    query. If the two lists agree on top-1, the existing fused order is kept.
    Empty rankings fall back to the vector side (which may itself be empty).
    """
    if not vector_ranking or not existing_ranking or existing_ranking[0] != vector_ranking[0]:
        return list(vector_ranking)
    return list(existing_ranking)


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


def metrics_for(rankings: dict, qrels: dict, k: int) -> dict:
    precisions, recalls, rrs, ndcgs = [], [], [], []
    for qid, returned in rankings.items():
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


def recall_per_query(rankings: dict, qrels: dict, k: int = 5) -> dict:
    return {
        qid: len([d for d in returned[:k] if d in qrels[qid]]) / len(qrels[qid])
        for qid, returned in rankings.items()
    }


def paired_bootstrap(base: dict, other: dict, qids: list[str], n_boot: int = 2000, seed: int = 7) -> dict:
    diffs = [other[q] - base[q] for q in qids]
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    return {
        "delta_R5_pp": round(mean * 100, 2),
        "ci95_pp": [round(lo * 100, 2), round(hi * 100, 2)],
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "n_queries": n,
    }


def snippet(text: str, limit: int = 240) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def doc_info(doc_id: str, corpus: dict, qrels: set, limit: int = 180) -> dict:
    return {
        "doc_id": doc_id,
        "relevant_to_query": doc_id in qrels,
        "text": snippet(corpus.get(doc_id, ""), limit),
    }


def make_example(qid: str, dataset_ctx: dict, vector: list, existing: list,
                 conservative: list, triggered: bool) -> dict:
    rel = dataset_ctx["qrels"][qid]
    corpus = dataset_ctx["corpus"]
    v5, h5, c5 = vector[:5], existing[:5], conservative[:5]
    v_set, h_set, c_set = set(v5), set(h5), set(c5)
    return {
        "qid": qid,
        "query": snippet(dataset_ctx["queries"][qid], 500),
        "relevant_docs": sorted(rel),
        "fallback_triggered": triggered,
        "recall@5": {
            "vector_only": round(dataset_ctx["r5"]["vector_only"][qid], 4),
            "existing_fusion": round(dataset_ctx["r5"]["existing_fusion"][qid], 4),
            "conservative_fallback": round(dataset_ctx["r5"]["conservative_fallback"][qid], 4),
        },
        "vector_top5": [doc_info(d, corpus, rel) for d in v5],
        "existing_top5": [doc_info(d, corpus, rel) for d in h5],
        "conservative_top5": [doc_info(d, corpus, rel) for d in c5],
        "relevant_lost_by_conservative": sorted((v_set - c_set) & rel),
        "relevant_gained_by_conservative": sorted((c_set - v_set) & rel),
        "existing_relevant_lost_vs_vector": sorted((v_set - h_set) & rel),
        "existing_relevant_gained_vs_vector": sorted((h_set - v_set) & rel),
        "top1_vector": vector[0] if vector else None,
        "top1_existing": existing[0] if existing else None,
        "top1_conservative": conservative[0] if conservative else None,
    }


def run_dataset(dataset: str, args, manifests_dir: Path) -> dict:
    pinned_path = Path(args.pinned_dir) / f"{dataset}.json.gz"
    manifest_path = manifests_dir / f"{dataset}.manifest.json"
    rankings_path = Path(args.rankings_dir) / f"{dataset}_main.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with gzip.open(pinned_path, "rt", encoding="utf-8") as fh:
        pinned = json.load(fh)
    verification = verify_pinned(dataset, pinned, manifest)
    if not verification["ok"]:
        raise SystemExit(f"pinned manifest mismatch for {dataset}")

    archived = json.loads(rankings_path.read_text(encoding="utf-8"))
    pq = archived["per_query_rankings"]
    if "vector" not in pq or EXISTING_KEY not in pq:
        raise SystemExit(f"missing required rankings in {rankings_path}: {list(pq)}")
    queries = pinned["queries"]
    qrels = {q: set(v) for q, v in pinned["qrels"].items()}
    qids = sorted(queries)
    missing_q = [q for q in qids if q not in pq["vector"] or q not in pq[EXISTING_KEY]]
    if missing_q:
        raise SystemExit(f"{dataset}: missing {len(missing_q)} queries, e.g. {missing_q[:3]}")

    vector = {q: list(pq["vector"][q]) for q in qids}
    existing = {q: list(pq[EXISTING_KEY][q]) for q in qids}
    conservative = {}
    fallback_qids = []
    fallback_set = set()
    for q in qids:
        v, h = vector[q], existing[q]
        conservative[q] = apply_conservative_fallback(v, h)
        triggered = (not h) or (not v) or (h[0] != v[0])
        if triggered:
            fallback_qids.append(q)
            fallback_set.add(q)
    rankings = {"vector_only": vector, "existing_fusion": existing,
                "conservative_fallback": conservative}

    metrics = {name: {f"k{k}": metrics_for(r, qrels, k) for k in TOP_K_REPORT}
               for name, r in rankings.items()}
    r5 = {name: recall_per_query(r, qrels, 5) for name, r in rankings.items()}
    deltas = {
        "existing_vs_vector": paired_bootstrap(r5["vector_only"], r5["existing_fusion"], qids),
        "conservative_vs_vector": paired_bootstrap(r5["vector_only"], r5["conservative_fallback"], qids),
        "conservative_vs_existing": paired_bootstrap(r5["existing_fusion"], r5["conservative_fallback"], qids),
    }
    archived_existing_delta = (archived.get("delta_vs_vector") or {}).get(EXISTING_KEY)
    consistency = {
        "archived_existing_delta": archived_existing_delta,
        "existing_vs_vector_matches_archive": archived_existing_delta == deltas["existing_vs_vector"],
    }

    # Query-level outcomes of the fallback decision.
    outcomes = {"rescued_vs_existing": [], "blocked_gain_vs_existing": [],
                "fallback_neutral_vs_existing": [], "kept_hybrid_gain": [],
                "kept_hybrid_loss": [], "kept_hybrid_neutral": []}
    for q in qids:
        e = r5["existing_fusion"][q] - r5["conservative_fallback"][q]
        in_fallback = q in fallback_set
        if in_fallback:
            if e > 1e-12:
                outcomes["blocked_gain_vs_existing"].append(q)
            elif e < -1e-12:
                outcomes["rescued_vs_existing"].append(q)
            else:
                outcomes["fallback_neutral_vs_existing"].append(q)
        else:
            d = r5["existing_fusion"][q] - r5["vector_only"][q]
            if d > 1e-12:
                outcomes["kept_hybrid_gain"].append(q)
            elif d < -1e-12:
                outcomes["kept_hybrid_loss"].append(q)
            else:
                outcomes["kept_hybrid_neutral"].append(q)

    dataset_ctx = {"corpus": pinned["corpus"], "queries": queries, "qrels": qrels, "r5": r5}
    fallback_set = set(fallback_qids)
    categories = {
        "conservative_failures_vs_vector": [q for q in qids if r5["conservative_fallback"][q] < r5["vector_only"][q] - 1e-12],
        "existing_failures_vs_vector": [q for q in qids if r5["existing_fusion"][q] < r5["vector_only"][q] - 1e-12],
        "rescued_by_fallback": outcomes["rescued_vs_existing"],
        "blocked_gains_by_fallback": outcomes["blocked_gain_vs_existing"],
    }
    examples = {}
    for cat, cat_qids in categories.items():
        ordered = sorted(cat_qids, key=lambda q: (r5["conservative_fallback"][q] - r5["vector_only"][q],
                                                   r5["existing_fusion"][q] - r5["vector_only"][q], q))
        examples[cat] = [
            make_example(q, dataset_ctx, vector[q], existing[q], conservative[q], q in fallback_set)
            for q in ordered[: args.max_examples]
        ]

    return {
        "dataset": dataset,
        "inputs": {
            "pinned_path": str(pinned_path),
            "manifest_path": str(manifest_path),
            "rankings_path": str(rankings_path),
            "rankings_sha256": hashlib.sha256(rankings_path.read_bytes()).hexdigest(),
            "pinned_sha256": hashlib.sha256(pinned_path.read_bytes()).hexdigest(),
            "archived_config": archived.get("config"),
            "archived_generated_at": archived.get("generated_at"),
        },
        "manifest_verification": {"ok": verification["ok"], "digests": verification["computed"]["digests"]},
        "archive_consistency": consistency,
        "counts": {"corpus": len(pinned["corpus"]), "queries": len(qids),
                   "positive_pairs": sum(len(v) for v in qrels.values())},
        "fallback": {
            "rule": "if existing_hybrid[q][0] == vector_only[q][0] keep existing, else return vector_only[q]",
            "triggered_queries": len(fallback_qids),
            "kept_hybrid_queries": len(qids) - len(fallback_qids),
            "triggered_share_pct": round(len(fallback_qids) / len(qids) * 100, 2),
            "top1_disagreement_queries": len(fallback_qids),
            "kept_hybrid_net_r5_contribution_pp": round(
                sum(r5["conservative_fallback"][q] - r5["vector_only"][q]
                    for q in qids if q not in fallback_set) * 100 / len(qids), 2),
            "triggered_net_r5_contribution_pp": 0.0,
            "outcomes": {k: len(v) for k, v in outcomes.items()},
        },
        "metrics": metrics,
        "delta_R5": deltas,
        "query_categories": {k: len(v) for k, v in categories.items()},
        "query_examples": examples,
    }


def fmt_delta(d: dict) -> str:
    return f"{d['delta_R5_pp']:+.2f} [{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}] ({d['wins']}/{d['losses']}/{d['ties']})"


def render_summary(results: dict) -> str:
    lines = [
        "# DS1223 A17 — vector-only vs existing fusion vs conservative fallback",
        "",
        "Fixed-split deterministic comparison over the four DS1219_v2 A17 pinned splits. "
        "ΔR@5 is in percentage points vs vector-only, with a 2000-resample paired bootstrap "
        "95% CI (seed 7) over queries. W/L/T are query-level R@5 wins/losses/ties.",
        "",
        "| dataset | strategy | R@5 | P@5 | MRR | nDCG@5 | R@10 | ΔR@5 vs vector (95% CI) W/L/T |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for ds in DATASETS:
        r = results[ds]
        for name, label in [("vector_only", "vector-only"), ("existing_fusion", "existing fusion"),
                            ("conservative_fallback", "conservative fallback")]:
            m5 = r["metrics"][name]["k5"]
            m10 = r["metrics"][name]["k10"]
            if name == "vector_only":
                delta = "—"
            else:
                key = "existing_vs_vector" if name == "existing_fusion" else "conservative_vs_vector"
                delta = fmt_delta(r["delta_R5"][key])
            lines.append(
                f"| {ds} | {label} | {m5['R@k']:.2f} | {m5['P@k']:.2f} | {m5['MRR']:.4f} | "
                f"{m5['nDCG@k']:.4f} | {m10['R@k']:.2f} | {delta} |"
            )
        d = r["delta_R5"]["conservative_vs_existing"]
        lines.append(
            f"| {ds} | conservative − existing | | | | | | {d['delta_R5_pp']:+.2f} "
            f"[{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}] "
            f"({d['wins']}/{d['losses']}/{d['ties']}) |"
        )
    lines += ["", "## Conservative fallback decision counts", "",
              "| dataset | queries | fallback triggered | kept hybrid | trigger share | rescued vs existing | blocked gains | "
              "conservative failures vs vector | existing failures vs vector |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        r = results[ds]
        fb = r["fallback"]
        qc = r["query_categories"]
        lines.append(
            f"| {ds} | {r['counts']['queries']} | {fb['triggered_queries']} | {fb['kept_hybrid_queries']} | "
            f"{fb['triggered_share_pct']:.2f}% | {qc['rescued_by_fallback']} | {qc['blocked_gains_by_fallback']} | "
            f"{qc['conservative_failures_vs_vector']} | {qc['existing_failures_vs_vector']} |"
        )
    lines += ["", "## Manifest verification", "",
              "| dataset | docs | queries | positive pairs | corpus ids sha256[:16] | query ids sha256[:16] | qrel pairs sha256[:16] | verified |",
              "|---|---:|---:|---:|---|---|---|---|"]
    for ds in DATASETS:
        r = results[ds]
        d = r["manifest_verification"]["digests"]
        c = r["counts"]
        lines.append(
            f"| {ds} | {c['corpus']} | {c['queries']} | {c['positive_pairs']} | "
            f"{d['corpus_ids_sha256'][:16]} | {d['query_ids_sha256'][:16]} | {d['qrel_pairs_sha256'][:16]} | "
            f"{r['manifest_verification']['ok']} |"
        )
    return "\n".join(lines) + "\n"


def render_examples(results: dict) -> str:
    lines = ["# DS1223 A17 — query-level examples (conservative fallback and existing fusion)", ""]
    titles = {
        "conservative_failures_vs_vector": "Conservative-fallback failures vs vector-only",
        "existing_failures_vs_vector": "Existing-fusion failures vs vector-only",
        "rescued_by_fallback": "Queries rescued by fallback (existing lost, conservative avoids loss)",
        "blocked_gains_by_fallback": "Queries where fallback blocked an existing-fusion gain",
    }
    for ds in DATASETS:
        r = results[ds]
        lines.append(f"## {ds} — fallback triggered {r['fallback']['triggered_queries']} / {r['counts']['queries']} queries")
        lines.append("")
        lines.append("`*` marks a qrel-relevant document. `triggered=True` means the existing fusion's top-1 "
                     "differed from vector-only, so this query fell back to vector-only ranking.")
        lines.append("")
        if not r["fallback"]["triggered_queries"]:
            lines.append("- (no query triggered the fallback)")
            lines.append("")
        for cat, title in titles.items():
            exs = r["query_examples"].get(cat, [])
            lines.append(f"### {title} — {r['query_categories'].get(cat, 0)} queries; showing {len(exs)}")
            if not exs:
                lines.append("- none")
                lines.append("")
                continue
            for ex in exs:
                lines.append(f"- **{ex['qid']}** (triggered={ex['fallback_triggered']}) — query: {ex['query']}")
                rel_show = ex["relevant_docs"][:25]
                more = f" …(+{len(ex['relevant_docs']) - len(rel_show)})" if len(ex["relevant_docs"]) > len(rel_show) else ""
                lines.append(f"  - relevant: {', '.join(rel_show) if rel_show else '(none)'}{more}")
                lines.append(f"  - R@5 vector/existing/conservative: {ex['recall@5']['vector_only']:.4f} / "
                             f"{ex['recall@5']['existing_fusion']:.4f} / {ex['recall@5']['conservative_fallback']:.4f}")
                lines.append(f"  - vector top5: {', '.join(d['doc_id'] + ('*' if d['relevant_to_query'] else '') for d in ex['vector_top5'])}")
                lines.append(f"  - existing top5: {', '.join(d['doc_id'] + ('*' if d['relevant_to_query'] else '') for d in ex['existing_top5'])}")
                lines.append(f"  - conservative top5: {', '.join(d['doc_id'] + ('*' if d['relevant_to_query'] else '') for d in ex['conservative_top5'])}")
                if ex['existing_relevant_lost_vs_vector']:
                    lines.append(f"  - relevant lost by existing vs vector: {', '.join(ex['existing_relevant_lost_vs_vector'])}")
                if ex['relevant_lost_by_conservative']:
                    lines.append(f"  - relevant lost by conservative vs vector: {', '.join(ex['relevant_lost_by_conservative'])}")
                if ex['existing_relevant_gained_vs_vector']:
                    lines.append(f"  - relevant gained by existing vs vector: {', '.join(ex['existing_relevant_gained_vs_vector'])}")
            lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pinned-dir", required=True)
    ap.add_argument("--manifests-dir", default=None)
    ap.add_argument("--rankings-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-examples", type=int, default=3)
    args = ap.parse_args()
    manifests_dir = Path(args.manifests_dir) if args.manifests_dir else Path(args.pinned_dir).parent / "manifests"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for ds in DATASETS:
        print(f"[{ds}] computing...", flush=True)
        results[ds] = run_dataset(ds, args, manifests_dir)
        r = results[ds]
        print(f"[{ds}] fallback {r['fallback']['triggered_queries']}/{r['counts']['queries']} "
              f"conservative_vs_vector={r['delta_R5']['conservative_vs_vector']['delta_R5_pp']:+.2f} "
              f"CI={r['delta_R5']['conservative_vs_vector']['ci95_pp']}", flush=True)
    summary = render_summary(results)
    examples = render_examples(results)
    (out_dir / "strategy_comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "SUMMARY.md").write_text(summary, encoding="utf-8")
    (out_dir / "QUERY_EXAMPLES.md").write_text(examples, encoding="utf-8")
    print(summary)
    print(f"wrote {out_dir/'strategy_comparison.json'}")
    print(f"wrote {out_dir/'SUMMARY.md'}")
    print(f"wrote {out_dir/'QUERY_EXAMPLES.md'}")


if __name__ == "__main__":
    main()