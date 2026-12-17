"""Validate and summarize attained channel conditions, retaining zero-match exposures."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from docsemharq.experiments.manifests import sha256_file
from paper.array_revision_data import load_rows


def key(row):
    loss = row["loss_rate"]
    if row["burst_profile"] is not None:
        # Burst profiles define loss probabilities; reconstruction uses a dummy zero.
        if loss not in (None, 0.0):
            raise ValueError("unexpected Bernoulli loss rate on a burst condition")
        loss = None
    elif loss is None:
        raise ValueError("missing Bernoulli loss rate")
    return (row["dataset"], row["image_id"], row["reconstruction_mode"],
            row["nominal_budget_bits"], loss, row["burst_profile"], row["channel_seed"])


def detection_index(rows):
    indexed = {}
    for row in rows:
        identity = key(row)
        if identity in indexed:
            raise ValueError(f"duplicate detection condition: {identity}")
        indexed[identity] = row
    return indexed


def measures(row):
    calls = row["channel_calls"]
    if len(calls) != 1:
        raise ValueError("expected one fresh channel call per page-condition")
    call = calls[0]
    if call["seed"] != row["channel_seed"]:
        raise ValueError("channel RNG identity differs")
    ids = [i for stream in call["streams"].values() for i in stream["packet_ids"]]
    lost = set(call["lost_packet_ids"])
    if (len(ids) != call["num_sent"] or len(set(ids)) != len(ids)
            or not lost <= set(ids) or len(lost) != call["num_lost"]
            or len(call["states"]) != len(ids)
            or len(call["packet_payload_bytes"]) != len(ids)):
        raise ValueError("inconsistent packet accounting")
    for stream in call["streams"].values():
        if stream["survived"] != (not bool(lost.intersection(stream["packet_ids"]))):
            raise ValueError("incorrect stream survival flag")
    states = call["states"]
    if row["burst_profile"] is None:
        if any(state is not None for state in states):
            raise ValueError("Bernoulli condition has channel states")
    elif any(state not in ("good", "bad") for state in states):
        raise ValueError("burst condition has unknown state")
    log = row["decoder_log"]
    if log.get("harq_rounds_used", 0) != 0 or log.get("retransmit_bits", 0) != 0:
        raise ValueError("unexpected retransmission")
    streams = list(call["streams"].values())
    return {"sent": len(ids), "lost": len(lost), "streams": len(streams),
            "streams_survived": sum(s["survived"] for s in streams),
            "bad_states": states.count("bad"), "state_observations": sum(s is not None for s in states),
            "ever_bad": "bad" in states, "any_loss": bool(lost),
            "all_streams_survived": bool(streams) and all(s["survived"] for s in streams),
            "page_decoded": log.get("page_decoded"), "scope_a_present": row["n_matched"] > 0,
            "n_matched": row["n_matched"], "n_gt": row["n_gt"],
            "n_predictions": row["n_predictions"],
            "actual_total_bits": row["actual_total_bits"],
            "fec_overhead_bits": log.get("initial_fec_overhead_bits")}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def aggregate(rows):
    totals = {name: sum(r[name] for r in rows) for name in (
        "sent", "lost", "streams", "streams_survived", "bad_states", "state_observations",
        "n_matched", "n_gt", "n_predictions", "actual_total_bits")}
    decoded = [r["page_decoded"] for r in rows if r["page_decoded"] is not None]
    fec = [r["fec_overhead_bits"] for r in rows if r["fec_overhead_bits"] is not None]
    return {"page_condition_exposures": len(rows), **totals,
            "packet_loss_fraction": ratio(totals["lost"], totals["sent"]),
            "stream_survival_fraction": ratio(totals["streams_survived"], totals["streams"]),
            "bad_state_fraction": ratio(totals["bad_states"], totals["state_observations"]),
            "page_exposure_any_loss_fraction": ratio(sum(r["any_loss"] for r in rows), len(rows)),
            "page_exposure_ever_bad_fraction": ratio(sum(r["ever_bad"] for r in rows), len(rows))
                if totals["state_observations"] else None,
            "scope_a_available_fraction": ratio(sum(r["scope_a_present"] for r in rows), len(rows)),
            "all_streams_survived_fraction": ratio(sum(r["all_streams_survived"] for r in rows), len(rows)),
            "page_decoded_fraction": ratio(sum(decoded), len(decoded)),
            "fec_overhead_bits_known": sum(fec) if fec else None,
            "fec_overhead_exposures_recorded": len(fec),
            "sent_packet_count_quantiles": np.quantile([r["sent"] for r in rows], [0, .25, .5, .75, 1]).tolist()
                if rows else None}


def summarize(records):
    output = aggregate(records)
    output["scope_a_present"] = aggregate([r for r in records if r["scope_a_present"]])
    output["scope_a_absent"] = aggregate([r for r in records if not r["scope_a_present"]])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    projection = json.loads((args.projection / "manifest.json").read_text())
    if projection["geometry"] != "corrected":
        raise ValueError("Expected numerical records combining corrected crops with unchanged reconstruction modes")
    correction_manifest = args.corrected / "run_manifest.json"
    correction = json.loads(correction_manifest.read_text())
    replay_manifest = args.replay / "manifest.json"
    replay = json.loads(replay_manifest.read_text())
    if (correction["status"] != "complete" or replay["status"] != "complete"
            or sha256_file(correction_manifest) != projection["revision_manifest_sha256"]
            or replay["identity"]["parent_manifest_sha256"] != projection["parent_manifest_sha256"]
            or replay["identity"]["generation_source_manifest_sha256"] != correction["identity"]["source_manifest_sha256"]
            or len(correction["pages"]) != 166 or len(replay["pages"]) != 166):
        raise ValueError("incomplete or inconsistent channel inputs")
    detection = detection_index(r for dataset in ("sroie", "funsd")
                                for r in load_rows(args.projection, dataset, "detection")
                                if r["reconstruction_mode"] != "clean"
                                and r["experiment_arm"] in ("primary", "burst_holdout"))
    if len(detection) != 49800:
        raise ValueError("unexpected primary/burst detection grid")
    groups, broad, seen = defaultdict(list), defaultdict(list), set()
    inputs = []
    for root, manifest, corrected in ((args.replay, replay, False), (args.corrected / "pages", correction, True)):
        for entry in manifest["pages"]:
            path = root / entry["dataset"] / f"{entry['page_index']:03d}-{entry['image_id']}" / "telemetry.jsonl"
            expected = entry["sha256"]["telemetry.jsonl"] if corrected else entry["sha256"]
            if sha256_file(path) != expected:
                raise ValueError(f"telemetry hash mismatch: {path}")
            inputs.append({"path": str(path), "sha256": expected})
            for line in path.open():
                row = json.loads(line)
                identity = key(row)
                if identity in seen or identity not in detection:
                    raise ValueError(f"duplicate or unexpected telemetry condition: {identity}")
                seen.add(identity)
                det = detection[identity]
                if (row["image_id"] != entry["image_id"] or row["page_index"] != entry["page_index"]
                        or row["channel_seed"] != det["trace_seed"] + 17*row["page_index"]):
                    raise ValueError("page identity or derived-seed mapping differs")
                if row["decoder_log"]["total_bits"] != det["actual_total_bits"]:
                    raise ValueError("channel accounting differs from OCR generation")
                if row["split"] != det["split"] or row["codec"] != det["codec"]:
                    raise ValueError("split or codec differs from OCR generation")
                row["loss_rate"] = identity[4]
                row.update({name: det[name] for name in ("n_matched", "n_gt", "n_predictions", "actual_total_bits", "experiment_arm")})
                record = measures(row)
                group = (row["dataset"], row["split"], row["experiment_arm"], row["reconstruction_mode"],
                         row["nominal_budget_bits"], row["loss_rate"], row["burst_profile"])
                groups[group].append(record)
                broad[(row["dataset"], row["split"], row["experiment_arm"], row["reconstruction_mode"], row["burst_profile"])].append(record)
    if seen != set(detection):
        raise ValueError("missing telemetry exposures")
    report = {"status": "complete", "kind": "descriptive_channel_selection_audit",
              "exposures": len(seen), "script_sha256": sha256_file(Path(__file__)),
              "replay_manifest_sha256": sha256_file(replay_manifest),
              "corrected_manifest_sha256": sha256_file(correction_manifest),
              "projection_manifest_sha256": sha256_file(args.projection / "manifest.json"),
              "assumptions": {"state_reset": "good at each page-condition; transition before packet loss draw",
                              "burst_loss_label": "null; reconstruction dummy 0.0 normalized only for named burst profiles",
                              "fec": "nominal rate affects bit accounting only; no parity or recovery decoder",
                              "full_page_selection": "Scope A availability is conditional on reconstruction and matched detections"},
              "inputs": inputs, "conditions": [], "summaries": []}
    for group, rows in sorted(groups.items(), key=lambda pair: str(pair[0])):
        report["conditions"].append({"group": list(group), **summarize(rows)})
    for group, rows in sorted(broad.items(), key=lambda pair: str(pair[0])):
        report["summaries"].append({"group": list(group), **summarize(rows)})
    report["input_counts"] = dict(Counter(entry["dataset"] for entry in correction["pages"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(f"ATTAINED CHANNEL SUMMARY COMPLETE: {len(seen)} page-condition exposures")


if __name__ == "__main__":
    main()
