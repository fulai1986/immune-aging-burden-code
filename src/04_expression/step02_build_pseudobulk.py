#!/usr/bin/env python3
"""Sum raw OneK1K UMI counts by eligible donor x L2 subtype."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path("__WORK__/onek/results/muscat_xgboost_iaa_high_vs_low")
H5AD = Path("__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad")
CHUNK_CELLS = 5000


def decode(g):
    if isinstance(g, h5py.Dataset):
        return g.asstr()[:] if g.dtype.kind in "OS" else g[:]
    categories = decode(g["categories"])
    codes = g["codes"][:]
    return np.where(codes >= 0, categories[np.maximum(codes, 0)], "NA")


def main():
    counts = pd.read_table(ROOT.parents[1] / "oneK1K_19_subtypes_donor_counts.tsv")
    iaa = pd.read_table(ROOT.parent / "aucell_l2/age_prediction_12composition_9state/xgboost_acceleration/donor_xgboost_immune_age_acceleration.tsv")
    manifest = counts.merge(iaa[["donor_id", "acceleration_group", "immune_age_acceleration"]],
                            on="donor_id", validate="many_to_one")
    manifest["IAA_group"] = manifest.acceleration_group.map({"High 20%": "High", "Low 20%": "Low"})
    manifest = manifest.loc[manifest.IAA_group.notna() & (manifest.subtype_cells >= 20)].copy()
    sizes = pd.crosstab(manifest.subtype, manifest.IAA_group)
    manifest = manifest.loc[manifest.subtype.isin(sizes.index[sizes.min(axis=1) >= 30])]
    manifest = manifest.sort_values(["subtype", "donor_id"]).reset_index(drop=True)
    assert len(manifest) == 3712 and manifest.subtype.nunique() == 14 and manifest.subtype_cells.sum() == 465211
    manifest.insert(0, "sample_id", ["sample_%05d" % i for i in range(len(manifest))])
    manifest.to_csv(ROOT / "sample_manifest.tsv", sep="\t", index=False)
    if manifest.duplicated(["donor_id", "subtype"]).any():
        raise ValueError("Duplicate donor x subtype in manifest")
    sample_map = {(r.donor_id, r.subtype): i for i, r in enumerate(manifest.itertuples())}

    with h5py.File(H5AD) as f:
        donor = decode(f["obs/donor_id"])
        subtype = decode(f["obs/predicted.celltype.l2"])
        gene_ids = decode(f["var/_index"])
        gene_names = decode(f["var/feature_name"])
        n_cells, n_genes = f["X"].attrs.get("shape", (len(donor), len(gene_ids)))
        n_cells, n_genes = int(n_cells), int(n_genes)
        assert len(donor) == len(subtype) == n_cells
        assert len(gene_ids) == len(gene_names) == n_genes
        if len(set(gene_ids)) != n_genes:
            raise ValueError("Duplicate gene IDs")
        pd.DataFrame({"gene_id": gene_ids, "gene_name": gene_names}).to_csv(
            ROOT / "step02_genes.tsv", sep="\t", index=False
        )

        sample_idx = np.fromiter(
            (sample_map.get((a, b), -1) for a, b in zip(donor, subtype)),
            dtype=np.int32,
            count=n_cells,
        )
        expected_cells = manifest.subtype_cells.to_numpy(dtype=np.int64)
        actual_cells = np.bincount(sample_idx[sample_idx >= 0], minlength=len(manifest))
        if not np.array_equal(actual_cells, expected_cells):
            bad = np.flatnonzero(actual_cells != expected_cells)
            raise ValueError(f"Cell count mismatch in {len(bad)} samples; first: {bad[:10]}")

        acc_path = ROOT / "step02_counts_working.int64"
        counts = np.memmap(acc_path, dtype=np.int64, mode="w+", shape=(len(manifest), n_genes))
        counts[:] = 0
        expected_umis = np.zeros(len(manifest), dtype=np.int64)
        ptr = f["X/indptr"][:]
        if len(ptr) != n_cells + 1:
            raise ValueError("Invalid CSR indptr length")
        if ptr[-1] != len(f["X/data"]) or ptr[-1] != len(f["X/indices"]):
            raise ValueError("Invalid CSR index/data length")

        selected = 0
        for start in range(0, n_cells, CHUNK_CELLS):
            end = min(start + CHUNK_CELLS, n_cells)
            local_rows = np.flatnonzero(sample_idx[start:end] >= 0)
            if len(local_rows) == 0:
                continue
            a, b = int(ptr[start]), int(ptr[end])
            data = f["X/data"][a:b]
            indices = f["X/indices"][a:b]
            if not np.isfinite(data).all() or (data < 0).any() or not np.equal(data, np.floor(data)).all():
                raise ValueError(f"Noninteger, negative, or nonfinite count in chunk {start}:{end}")
            if len(indices) and (indices.min() < 0 or indices.max() >= n_genes):
                raise ValueError(f"Out-of-range gene index in chunk {start}:{end}")
            chunk = sparse.csr_matrix(
                (data.astype(np.int64), indices.astype(np.int32), ptr[start:end + 1] - a),
                shape=(end - start, n_genes),
            )[local_rows]
            gids = sample_idx[start:end][local_rows]
            np.add.at(expected_umis, gids, np.asarray(chunk.sum(axis=1)).ravel().astype(np.int64))
            unique, inverse = np.unique(gids, return_inverse=True)
            selector = sparse.csr_matrix(
                (np.ones(len(gids), dtype=np.int64), (inverse, np.arange(len(gids)))),
                shape=(len(unique), len(gids)),
            )
            grouped = (selector @ chunk).tocsr()
            for j, gid in enumerate(unique):
                lo, hi = grouped.indptr[j:j + 2]
                cols = grouped.indices[lo:hi]
                counts[gid, cols] += grouped.data[lo:hi]
            selected += len(local_rows)
            if start // CHUNK_CELLS % 25 == 0:
                print(f"{end:,}/{n_cells:,} cells scanned; {selected:,} selected", flush=True)

        if selected != int(expected_cells.sum()):
            raise ValueError("Selected-cell total mismatch")
        actual_umis = np.asarray(counts.sum(axis=1), dtype=np.int64)
        if not np.array_equal(actual_umis, expected_umis):
            bad = np.flatnonzero(actual_umis != expected_umis)
            raise ValueError(f"UMI sum mismatch in {len(bad)} pseudobulk samples")
        if np.max(counts) > np.iinfo(np.int32).max:
            raise OverflowError("Pseudobulk gene count exceeds int32")

        manifest["library_size"] = actual_umis
        manifest["detected_genes"] = np.count_nonzero(counts, axis=1)
        manifest.to_csv(ROOT / "step02_pseudobulk_samples.tsv", sep="\t", index=False)
        if (actual_umis <= 0).any():
            raise ValueError("Zero-library pseudobulk sample")
        for subtype_name, part in manifest.groupby("subtype", sort=False):
            ids = part.index.to_numpy()
            safe = subtype_name.replace(" ", "_").replace("+", "plus").replace("/", "_")
            out = ROOT / f"step02_counts_{safe}.int32.bin"
            # Sample-major C order equals gene x sample column-major order in R.
            np.asarray(counts[ids, :], dtype=np.int32).tofile(out)
            print(f"Wrote {subtype_name}: {len(ids)} samples, {out.stat().st_size / 1e6:.1f} MB", flush=True)

        report = {
            "source_h5ad": str(H5AD),
            "source_layer": "X",
            "aggregation": "raw UMI sum by donor_id x predicted.celltype.l2",
            "n_cells_scanned": n_cells,
            "n_genes_unfiltered": n_genes,
            "n_donors": int(manifest.donor_id.nunique()),
            "n_subtypes": int(manifest.subtype.nunique()),
            "n_pseudobulk_samples": len(manifest),
            "n_cells_aggregated": selected,
            "total_umis": int(actual_umis.sum()),
            "min_library_size": int(actual_umis.min()),
            "max_library_size": int(actual_umis.max()),
            "max_single_gene_count": int(np.max(counts)),
            "cell_counts_match_manifest": True,
            "umi_sums_match_independent_cell_sums": True,
            "noninteger_or_negative_counts": False,
        }
        (ROOT / "step02_qc.json").write_text(json.dumps(report, indent=2) + "\n")
        counts.flush()
        del counts
        acc_path.unlink()


if __name__ == "__main__":
    main()
