"""OneK1K burden correlations and normalized Table S5D export."""
from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats


def export_s5d(tab, out):
    keys = [("All", "Raw"), ("All", "Adjusted"), ("Complete21", "Adjusted")]
    indexed = tab.set_index(["subset", "model"], verify_integrity=True)
    tests = indexed.loc[keys, ["n", "df", "Pearson_r", "CI_low", "CI_high", "P_two_sided"]].reset_index()
    if list(zip(tests["n"], tests["df"])) != [(981, 979), (981, 902), (435, 360)]:
        raise ValueError("Unexpected S5D donor counts or degrees of freedom")
    tests["subset"] = tests["subset"].map({"All": "All donors", "Complete21": "All 21 measured"})
    tests["model"] = tests["model"].map({"Raw": "None", "Adjusted": "Full"})
    tests.columns = ["Donors", "Adjustment", "N", "df", "Pearson r", "95% CI low", "95% CI high", "Two-sided P"]
    tests.to_csv(out / "D_burden_correlations.tsv", sep="\t", index=False)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    data = Path('__WORK__/onek/results/aucell_l2/global_burden_12composition_9state')
    a = pd.read_table(data / 'donor_global_burden.tsv', index_col='donor_id')
    b = pd.read_table(data / 'iaa_stratified_composition_state_residual_quadrants_donors.tsv', index_col='donor_id')
    assert a.index.is_unique and b.index.is_unique and (set(a.index) == set(b.index)) and (len(a) == 981)
    cols = ['composition_burden', 'state_burden']
    assert not a[cols + ['age', 'sex', 'pool', 'total_cells']].isna().any().any()
    for (c, p, n) in zip(cols, ['z__L', 'z__state__'], [12, 9]):
        z = a.filter(regex='^' + p)
        assert z.shape[1] == n and np.allclose(z.mean(axis=1), a[c])
    rows = []
    for (subset, d) in [('All', a), ('Complete21', a[a.n_global_available == 21])]:
        y = d[cols].values
        full = np.column_stack([np.ones(len(d)), d.age, pd.get_dummies(d.sex, drop_first=True), np.log10(d.total_cells), pd.get_dummies(d.pool, drop_first=True)]).astype(float)
        for (model, x) in [('Raw', full[:, :1]), ('Age', full[:, :2]), ('Adjusted', full)]:
            (co, _, rank, _) = np.linalg.lstsq(x, y, rcond=None)
            u = y - np.einsum('ij,jk->ik', x, co) if model != 'Raw' else y
            if model == 'Adjusted' and subset == 'All':
                frozen = b.loc[d.index, [c + '_residual' for c in cols]].values
                print('Max residual discrepancy', np.abs(frozen - u).max())
                assert np.allclose(u, frozen, atol=1e-10, rtol=0)
                u = frozen
            df = len(d) - rank - 1
            r = np.corrcoef(u.T)[0, 1]
            (lo, hi) = np.tanh(np.arctanh(r) + np.array([-1, 1]) * stats.norm.ppf(0.975) / np.sqrt(df - 1))
            p = 2 * stats.t.sf(abs(r) * np.sqrt(df / (1 - r * r)), df)
            rho = stats.spearmanr(*u.T)[0]
            rows.append([subset, model, len(d), rank, df, r, lo, hi, p, rho])
    tab = pd.DataFrame(rows, columns='subset model n design_rank df Pearson_r CI_low CI_high P_two_sided Spearman_on_scores_or_residuals'.split())
    print(tab.to_string(index=False))
    tab.to_csv(out / 'results.tsv', sep='\t', index=False)
    assert (a.n_global_available == 21).sum() == 435
    assert np.isfinite(frozen).all() and (frozen != 0).all()
    export_s5d(tab, out)
