#!/usr/bin/env python
"""G1: machine-generated structural report over the three real models.

Reads results/g0/graph_audit.json (GraphDef level) and results/g1/<tag>.dpce
(IR level) and emits results/g1/structure_report.json plus a readable table.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.schema import load_package, check_resources   # noqa: E402

from ir.paths import ROOT                  # noqa: E402, package
TAGS = [("v1", "v1_water_compress"),
        ("newC", "new_residual_compress"),
        ("newP", "new_residual_plain")]


def main():
    audit = json.load(open(os.path.join(ROOT, "results", "g0", "graph_audit.json")))
    out = {}
    for tag, ref in TAGS:
        pkg = package(tag)
        ir, T, smap = load_package(pkg)
        blob = os.path.getsize(os.path.join(pkg, "tensors.bin"))
        res = check_resources(ir, blob_size=blob, tensors=T)
        a = audit[ref]
        rec = {
            "tag": tag,
            "graph": {"path": a["path"], "sha256": a["sha256"], "size": a["size"],
                      "n_nodes": a["n_nodes"],
                      "n_nodes_energy_slice": a["n_nodes_energy_slice"],
                      "op_hist_slice": a["op_hist_slice"]},
            "ir": {
                "schema_version": ir["schema_version"],
                "n_nodes": len(ir["dag"]["nodes"]),
                "n_tensors": len(ir["tensors"]),
                "tensor_bytes": blob,
                "op_counts": dict(Counter(n["op"] for n in ir["dag"]["nodes"])),
                "embedding_kind": ir["embedding"]["kind"],
                "type_map": ir["model"]["type_map"],
            },
            "geometry": {k: ir["geometry"][k] for k in
                         ("cutoff", "cutoff_smoothing", "type_count", "sel",
                          "type_one_side", "n_slots", "n_dim", "n_channels",
                          "axis_neuron", "descriptor_dim")},
            "normalization_divisor": ir["geometry"]["normalization"]["divisor"],
            "resources": res,
            "matcher_proofs": smap.get("proofs", []),
        }
        if ir["embedding"]["kind"] == "tabulated":
            rec["tables"] = [
                {"center_type": t["center_type"], "neighbor_type": t["neighbor_type"],
                 "n_segments": t["n_segments"], "channels": t["channels"],
                 "order": t["order"], "table_info": t["table_info"]}
                for t in ir["embedding"]["tables"]]
        else:
            rec["embedding_groups"] = [
                {"center_type": g["center_type"], "neighbor_type": g["neighbor_type"],
                 "n_subdag_nodes": len(g["subdag"]["nodes"]),
                 "ops": dict(Counter(n["op"] for n in g["subdag"]["nodes"]))}
                for g in ir["embedding"]["groups"]]
        out[tag] = rec

    path = os.path.join(ROOT, "results", "g1", "structure_report.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)

    print("%-6s %-9s %8s %8s %7s %7s %6s %6s %6s  %s"
          % ("tag", "kind", "g_nodes", "ir_nodes", "tensors", "KiB",
             "M", "axis", "slots", "tables / groups"))
    for tag, _ in TAGS:
        r = out[tag]
        n_tab = len(r.get("tables", []))
        n_grp = len(r.get("embedding_groups", []))
        extra = ("%d tables" % n_tab) if n_tab else ("%d MLP groups" % n_grp)
        print("%-6s %-9s %8d %8d %7d %7d %6d %6d %6d  %s"
              % (tag, r["ir"]["embedding_kind"], r["graph"]["n_nodes"],
                 r["ir"]["n_nodes"], r["ir"]["n_tensors"],
                 r["ir"]["tensor_bytes"] // 1024, r["geometry"]["n_channels"],
                 r["geometry"]["axis_neuron"], r["geometry"]["n_slots"], extra))
    if out["newC"].get("tables"):
        print("\nnewC per-table grids (the per-table independence the guide flagged):")
        for t in out["newC"]["tables"]:
            print("  (c=%d,n=%d)  %5d segments  table_info=%s"
                  % (t["center_type"], t["neighbor_type"], t["n_segments"],
                     t["table_info"]))
    print("\nwrote %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
