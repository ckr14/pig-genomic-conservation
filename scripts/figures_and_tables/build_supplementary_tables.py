"""Consolidate the 29 V4 supplementary TSVs into one clean 9-sheet Excel workbook
(Supplementary_Tables.xlsx) for MDPI Animals submission.

Run from PowerShell:
    python -B build_supplementary_tables.py
"""
import os
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
V4_SUP = Path(os.environ.get("PIG_SUP_DIR", REPO / "outputs" / "Supplementary"))
OUT_XLSX = Path(os.environ.get("PIG_OUT_XLSX", REPO / "outputs" / "Supplementary_Tables.xlsx"))
OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)


def rd(name):
    return pd.read_csv(V4_SUP / name, sep="\t", dtype={"density": str, "band": str, "fold": str}, low_memory=False)


def main():
    # Table S1: 32 breeds overview + cohort QC totals
    breeds = rd("Table_Breed_Overview.tsv")
    qc = rd("S06_QC_populations_and_denominators.tsv")
    qc_cohort = qc.loc[qc.row_type.isin(["cohort", "cross_identity"]), ["cohort", "row_type", "metric", "n", "detail"]]

    # Table S2: Core marker-density response + coancestry rank agreement + selection stability
    s10 = rd("S10_Equal_population_density_summary.tsv")
    keep_m = [
        "both_rate", "random_both_rate", "both_gain_pp", "loss_vs_full_pp",
        "gain_retained_pct", "relative_loss_reduction", "allele_losses_avoided",
        "he_nei", "he_nei_gain", "ho", "ho_gain", "design_poly", "r2_saturation_rate",
    ]
    s2_density = s10.loc[(s10.scenario == "primary") & (s10.metric.isin(keep_m))].copy()
    s02 = rd("S02_Diversity_and_coancestry_diagnostics.tsv.gz")
    rank_cols = ["rho_vs_design_full", "rho_vs_held"]
    s2_rank = (
        s02.groupby(["cohort", "density", "population", "fold"])[rank_cols].mean()
        .groupby(["cohort", "density", "population"]).mean()
        .groupby(["cohort", "density"]).mean()
        .reset_index()
    )
    s16 = rd("S16_Selection_stability_summary.tsv")
    s2_stab = (
        s16.groupby(["cohort", "retention_pct", "strategy", "density"], as_index=False)
        [["mean_Jaccard_vs_Full", "median_Jaccard_between_panels", "mean_Jaccard_between_panels"]]
        .mean()
    )

    # Table S3: Breed-level & replicate-panel deficit summary (50% target)
    s22 = rd("S22_breed_deficits.tsv")
    s23 = rd("S23_panel_summary.tsv")
    s23b_3k = rd("S23b_panels_by_breed.tsv").query("density == '3000'")

    # Table S4: Carrier loss composition & Full-density carrier/MAC gains
    s9b = rd("S09b_loss_composition.tsv")
    s12_full = rd("S12_Carrier_and_MAC_summary.tsv").query("cohort == '30tk6' and scenario == 'primary' and density == 'Full'")

    # Table S5: Paired strategy contrasts + exact optimality summary
    s11 = rd("S11_Strategy_contrasts.tsv").query("metric in ['both_rate', 'he_nei', 'ho']")
    s04 = rd("S04_Exact_solution_check.tsv")
    s04_sum = (
        s04.groupby(["strategy", "density"], as_index=False)
        .agg(
            cases=("population", "size"),
            hits_R1=("hits_global_minimum", "sum"),
            max_gap_F=("gap_F", "max"),
            hits_R2=("hits_global_maximum", "sum"),
            max_gap_coverage=("gap_coverage", "max"),
        )
    )

    # Table S6: High-MAF sensitivity & objective interaction contrasts
    s18 = rd("S18_MAF_panel_summary.tsv")
    s20 = rd("S20_MAF_by_objective.tsv")
    s20b_south = rd("S20b_interaction_by_population.tsv").query("cohort == 'South'")

    # Table S7: Fixed-15 candidate pool sensitivity + breed-level summary ranges & distinct pools
    s21 = rd("S21_fixed15.tsv")
    s21b = rd("S21b_fixed15_by_breed.tsv")
    s21_ranges = (
        s21b.groupby(["retention_pct", "strategy", "density"], as_index=False)
        .agg(
            breeds=("population", "size"),
            min_gain_pp=("gain_pp", "min"),
            median_gain_pp=("gain_pp", "median"),
            max_gain_pp=("gain_pp", "max"),
            min_diff_pp=("difference_pp", "min"),
            max_diff_pp=("difference_pp", "max"),
        )
    )
    s21_pools = (
        s21b[["population", "n_original", "draws", "distinct_pools", "mean_sites"]]
        .drop_duplicates()
        .sort_values("population")
    )

    # Table S8: Between-breed correlations (Full outcomes + exploratory 3k deficits)
    s13b = rd("S13b_Population_associations.tsv")
    s24 = rd("S24_coancestry.tsv")

    # Table S9: Genetic outliers, commercial IBS comparison, and exclusion sensitivity
    s05_flags = rd("S05_Relatedness_and_outlier_flags.tsv").query("row_type == 'individual' and flagged == 1")
    s14 = rd("S14_Commercial_reference_IBS.tsv")
    s01_excl = rd("S01_Population_effects.tsv").query("density == 'Full' and retention_pct == 50 and strategy in ['R1','R2'] and scenario != 'primary'")
    excl_pops = s01_excl[["cohort", "population"]].drop_duplicates()
    s9_excl = rd("S01_Population_effects.tsv").query("density == 'Full' and retention_pct == 50 and strategy in ['R1','R2']").merge(
        excl_pops, on=["cohort", "population"], validate="m:1"
    )[["cohort", "population", "scenario", "strategy", "eligible_animals", "selected_animals", "both_gain_pp", "relative_loss_reduction"]]

    readme = pd.DataFrame([
        ("Table_S1_Breeds_QC", "32-breed overview, coordinates, baseline Nei He, Full gains, and cohort QC totals"),
        ("Table_S2_Density_Stability", "Marker-density response (100 SNPs to Full), coancestry rank agreement, and Jaccard stability"),
        ("Table_S3_Deficits_Replicates", "Breed-level and 840 breed-replicate deficit summaries at 50% retention + 3,000-SNP breed breakdown"),
        ("Table_S4_Carrier_Loss", "Expected random vs. net avoided loss composition (S09b) and Full carrier/MAC gains"),
        ("Table_S5_Contrasts_Exact", "Paired strategy contrasts (R2 vs. R1; R2_tieR1 vs. R2) and exact enumeration summary"),
        ("Table_S6_MAF_Interaction", "High-MAF vs. uniform sensitivity summary and R2-minus-R1 interaction contrasts"),
        ("Table_S7_Fixed15_Pools", "Standardized 15-candidate pool sensitivity summary, breed ranges, and distinct-pool counts"),
        ("Table_S8_Breed_Associations", "Between-breed Spearman correlations for Full gains, relative loss reduction, and 3,000-SNP deficits"),
        ("Table_S9_Outliers", "All 22 flagged outlier pigs, commercial-reference IBS distances, and outlier-exclusion sensitivity"),
    ], columns=["Sheet", "Contents"])

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        readme.to_excel(writer, sheet_name="README", index=False)

        # Write stacked sections cleanly onto each sheet with a blank separator row
        def write_blocks(sheet, blocks):
            row = 0
            for title, df in blocks:
                pd.DataFrame([[title]]).to_excel(writer, sheet_name=sheet, startrow=row, index=False, header=False)
                row += 1
                df.to_excel(writer, sheet_name=sheet, startrow=row, index=False)
                row += len(df) + 2

        write_blocks("Table_S1_Breeds_QC", [("A. Breed overview (32 populations)", breeds), ("B. Cohort quality-control totals", qc_cohort)])
        write_blocks("Table_S2_Density_Stability", [("A. Equal-population density summary", s2_density), ("B. Mean off-diagonal coancestry rank agreement", s2_rank), ("C. Mean Jaccard selection stability", s2_stab)])
        write_blocks("Table_S3_Deficits_Replicates", [("A. Breed-mean deficit counts (50% target)", s22), ("B. Replicate-level deficit summary (840 combinations)", s23), ("C. Breed-level 3,000-SNP replicate breakdown", s23b_3k)])
        write_blocks("Table_S4_Carrier_Loss", [("A. Expected random vs. net avoided site-allele loss composition", s9b), ("B. Full-density carrier and MAC stratified summary (28 main breeds)", s12_full)])
        write_blocks("Table_S5_Contrasts_Exact", [("A. Paired strategy contrasts", s11), ("B. Exact global optimality enumeration summary (4 smallest breeds)", s04_sum)])
        write_blocks("Table_S6_MAF_Interaction", [("A. Objective-by-ascertainment interaction contrasts (R2 minus R1)", s20), ("B. High-MAF vs. uniform summary across strategies", s18), ("C. South China group-level interaction contrasts", s20b_south)])
        write_blocks("Table_S7_Fixed15_Pools", [("A. Standardized 15-candidate pool summary (28 main breeds, 100 draws each)", s21), ("B. Breed-level gain and difference ranges across scenarios", s21_ranges), ("C. Distinct 15-animal pools sampled per breed", s21_pools)])
        write_blocks("Table_S8_Breed_Associations", [("A. Full-density between-breed Spearman correlations", s13b), ("B. Exploratory coancestry SD correlations with Full gain and 3,000-SNP deficit", s24)])
        write_blocks("Table_S9_Outliers", [("A. Flagged outlier individuals (21 main + 1 South China)", s05_flags[["cohort", "population", "n", "iid", "distance", "flagged"]]), ("B. Commercial-reference IBS comparisons (21 main flagged pigs)", s14), ("C. Full 50% gains before and after outlier exclusion", s9_excl)])

    print(f"Saved consolidated workbook: {OUT_XLSX}")


if __name__ == "__main__":
    main()
