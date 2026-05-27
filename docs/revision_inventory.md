# LoFEC-NeRF TCSVT Revision Inventory

Generated from repository inspection on 2026-05-26. This inventory is an editorial map only; it does not rewrite the manuscript.

## LaTeX Project

- Main TeX source: `paper_experiment_data_curated_20260522/latex_project/main.tex`
- Included sections:
  - `paper_experiment_data_curated_20260522/latex_project/sections/01_introduction.tex`
  - `paper_experiment_data_curated_20260522/latex_project/sections/02_related_work.tex`
  - `paper_experiment_data_curated_20260522/latex_project/sections/03_methods.tex`
  - `paper_experiment_data_curated_20260522/latex_project/sections/04_results.tex`
  - `paper_experiment_data_curated_20260522/latex_project/sections/05_discussion.tex`
  - `paper_experiment_data_curated_20260522/latex_project/sections/06_conclusion.tex`
  - `paper_experiment_data_curated_20260522/latex_project/sections/07_reproducibility.tex`
- Bibliography file: `paper_experiment_data_curated_20260522/latex_project/references.bib`
- Figure directory used by LaTeX: `paper_experiment_data_curated_20260522/latex_project/figures/`
- Current compiled manuscript PDF: `paper_experiment_data_curated_20260522/latex_project/build/main.pdf`
- Build entry point: `paper_experiment_data_curated_20260522/latex_project/Makefile`

## Existing PDFs

- Current manuscript PDF: `paper_experiment_data_curated_20260522/latex_project/build/main.pdf`
- Current figure PDFs: `paper_experiment_data_curated_20260522/latex_project/figures/fig_method_overview.pdf`, `fig_principle_decomposition.pdf`, `fig_decomposition_visual.pdf`, `fig_lom_visual_grid.pdf`, `fig_lush_stress_visual.pdf`
- Prior paper documents: `paper_experiment_data_curated_20260522/paper_docs/副本2511(1).pdf`, `paper_experiment_data_curated_20260522/paper_docs/基于体素网格的光照鲁棒性新视角合成算法研究.pdf`
- Curated diagnostic PDFs: `paper_experiment_data_curated_20260522/reports/journal_d3/J01_D3_core_confirmation/J01_D3_core_confirmation.pdf`, `J02_checkpoint_protocol/J02_checkpoint_protocol.pdf`, `J03_LOM_data_audit/J03_LOM_data_audit.pdf`, `J04_Aleth_LOM_baseline/J04_Aleth_LOM_summary.pdf`, and scene-level Aleth PDFs under `J04_Aleth_LOM_baseline/`
- Live log diagnostic PDFs: `logs/diagnostics/journal_d3/J01_D3_core_confirmation/J01_D3_core_confirmation.pdf`, `J02_checkpoint_protocol/J02_checkpoint_protocol.pdf`, `J03_LOM_data_audit/J03_LOM_data_audit.pdf`, `J04_Aleth_LOM_baseline/*.pdf`
- Legacy diagnostics: `logs/diagnostics/final_experiments/*.pdf`, `logs/diagnostics/phase*/**/*.pdf`, `paper_experiment_data_curated_20260522/reports/phase49_50_final/phase49_50_final_report.pdf`

## Figure Sources And Plotting Scripts

### Figure Assets

- Method figures: `fig_method_overview.{pdf,png,svg,tiff}`, `fig_principle_decomposition.{pdf,png,svg,tiff}`
- Main result figures: `fig_lom_summary.png`, `fig_lom_visual_grid.{pdf,png,svg,tiff}`, `fig_decomposition_visual.{pdf,png,svg,tiff}`, `fig_lush_stress_visual.{pdf,png,svg,tiff}`
- Diagnostic figures: `fig_j34_texture_leakage_bike.png`, `fig_quality_time.png`
- Unused or legacy comparison PNGs: `fig_buu_comparison.png`, `fig_chair_comparison.png`, `fig_sofa_comparison.png`
- Frequency-decoupling leakage visuals: `paper_experiment_data_curated_20260522/reports/journal_d3/J34_frequency_decoupling_sweep/visuals/J34_texture_leakage_{bike,buu,chair,shrub,sofa}.png`
- Orbit/video contact sheets and MP4s: `paper_experiment_data_curated_20260522/rendered_videos/`

### Figure And Video Scripts

- `paper_experiment_data_curated_20260522/latex_project/scripts/make_method_figures.py`
- `paper_experiment_data_curated_20260522/latex_project/scripts/make_experiment_visual_figures.py`
- `paper_experiment_data_curated_20260522/scripts/journal_d3_j21_image_video_indexing.py`
- `paper_experiment_data_curated_20260522/scripts/journal_d3_j23_paper_figure_plan.py`
- `scripts/journal_d3_j23_paper_figure_plan.py`
- `scripts/journal_d3_package_aleth_style_nvs_comparisons.py`
- `scripts/journal_d3_package_true_nvs_comparisons.py`
- `scripts/journal_d3_render_aleth_true_nvs_orbits.py`
- `scripts/journal_d3_render_camp_true_nvs_orbits.py`
- `scripts/journal_d3_render_ngp_true_nvs_orbits.py`
- `scripts/phase43_render_true_novel_view_video.py`
- `scripts/render_lom_outputs.py`

## Table-Generation And Summary Scripts

- `paper_experiment_data_curated_20260522/scripts/journal_d3_j14_paper_tables_figures.py`
- `paper_experiment_data_curated_20260522/scripts/journal_d3_j22_generate_paper_tables.py`
- `scripts/journal_d3_j14_paper_tables_figures.py`
- `scripts/journal_d3_j22_generate_paper_tables.py`
- `scripts/journal_d3_j35_revision_summaries.py`
- `scripts/export_tables.py`
- Experiment-specific table producers include `paper_experiment_data_curated_20260522/scripts/journal_d3_j05_lom_core_methods.py`, `journal_d3_j06_ngp_concealment.py`, `journal_d3_j07_d3_ablation_suite.py`, `journal_d3_j10_complexity_runtime_final.py`, `journal_d3_j12_lush_synthetic_external_validation.py`, `journal_d3_j25_2d_enhancement_zip.py`, `journal_d3_j26_d3_tau_sensitivity.py`, `journal_d3_j31_full_tau_sensitivity.py`, plus root-level `scripts/journal_d3_j27_seed_variance_core_methods.py`, `scripts/journal_d3_j34_frequency_decoupling_sweep.py`, and `scripts/journal_d3_j35_revision_summaries.py`.
- LaTeX-project-local diagnostic scripts: `paper_experiment_data_curated_20260522/latex_project/scripts/journal_d3_j32_lush_failure_diagnostic.py`, `journal_d3_j33_adaptive_exposure_prior.py`

## Likely Result Artifact Folders

- Curated report tables and summaries: `paper_experiment_data_curated_20260522/reports/journal_d3/`
- Curated rendered/evaluator outputs: `paper_experiment_data_curated_20260522/results/journal_d3/`
- Curated final experiment outputs: `paper_experiment_data_curated_20260522/results/final_experiments/`
- Curated orbit videos/contact sheets: `paper_experiment_data_curated_20260522/rendered_videos/`
- Curated logs backup: `paper_experiment_data_curated_20260522/_backup_from_old_experiment_results_paper/logs/`
- Current live report mirror: `reports/journal_d3/` if present in future runs
- Current live rendered/evaluator outputs: `results/journal_d3/`
- Current live diagnostic logs: `logs/diagnostics/journal_d3/`
- Live checkpoint roots: `external_ckpts/journal_d3/`, `external_ckpts/final_experiments/`, `ckpts/lom/`
- Config roots: `configs/final_experiments/`, `configs/journal_d3/`, `paper_experiment_data_curated_20260522/configs/`
- Legacy exploratory outputs: `results/phase*/`, `logs/diagnostics/phase*/`, `paper_experiment_data_curated_20260522/reports/phase49_50_final/`
- Code-only export mirror: `LoFEC-NeRF-TCSVT-code-only/`

## Experiment Inventory

| Friendly paper name | Internal ID | Raw artifact path | Metrics/artifacts available | Current manuscript location | Placement recommendation |
|---|---:|---|---|---|---|
| Experiment registry | J00 | `paper_experiment_data_curated_20260522/reports/journal_d3/J00_registry/` | `experiment_registry.{json,md}` | Not directly cited | Supplement provenance only |
| Core D3 confirmation | J01 | `paper_experiment_data_curated_20260522/reports/journal_d3/J01_D3_core_confirmation/` | PSNR/SSIM/LPIPS/brightness table, JSON/MD/PDF | Background for Results and Reproducibility | Supplement provenance; do not foreground in main |
| Fixed-checkpoint protocol audit | J02 | `paper_experiment_data_curated_20260522/reports/journal_d3/J02_checkpoint_protocol/` | checkpoint protocol table, JSON/MD/PDF | `sections/04_results.tex:6`; `sections/07_reproducibility.tex:3` | Main paper concise protocol statement; detailed audit in supplement |
| LOM data audit and splits | J03 | `paper_experiment_data_curated_20260522/reports/journal_d3/J03_LOM_data_audit/` | split/statistics JSON/MD/PDF | `sections/04_results.tex:10`; `sections/07_reproducibility.tex:5` | Main paper compact dataset table; full split manifest in supplement |
| Aleth-NeRF LOM external baseline | J04 | `paper_experiment_data_curated_20260522/reports/journal_d3/J04_Aleth_LOM_baseline/` | per-scene and average PSNR/SSIM/LPIPS/brightness, reports, commands | `sections/04_results.tex:30`, `sections/04_results.tex:50`, `sections/04_results.tex:79`, `sections/04_results.tex:110` | Main paper comparison; per-scene command/report details in supplement |
| Main LOM internal method comparison | J05 | `paper_experiment_data_curated_20260522/reports/journal_d3/J05_LOM_core_methods/`; raw outputs under `results/journal_d3/J05_LOM_core_methods/` | PSNR, SSIM, LPIPS, brightness ratio, prediction/high means, low-recon metrics, phi stats, train time, params, checkpoint paths, visual panels | `sections/04_results.tex:50`, `sections/04_results.tex:79`, `sections/04_results.tex:137` | Main paper: compact averages plus selected per-scene summary; full audit table in supplement |
| NGP/HashGrid concealment diagnostic baseline | J06 | `paper_experiment_data_curated_20260522/reports/journal_d3/J06_NGP_concealment/`; raw outputs under `results/journal_d3/J06_NGP_concealment/` | PSNR, SSIM, LPIPS, brightness, low-recon metrics, train time, params, memory, failure notes, visuals | `sections/04_results.tex:30`, `sections/04_results.tex:50`, `sections/04_results.tex:79`, `sections/04_results.tex:112`, `sections/04_results.tex:314` | Main paper only as diagnostic baseline; full 5K caveat/provenance in supplement |
| Ablation of exposure anchor, schedule, and related design factors | J07 | `paper_experiment_data_curated_20260522/reports/journal_d3/J07_D3_ablation/` | PSNR, SSIM, LPIPS, brightness, low-recon, Y_log, tau_scene, phi leakage/saturation, params/time, contact sheets | `sections/04_results.tex:116`, `sections/04_results.tex:118` | Main paper compact ablation; optional variants and paths in supplement |
| Identifiability diagnostic | J08 | `paper_experiment_data_curated_20260522/reports/journal_d3/J08_identifiability_analysis/` | controlled reciprocal rescaling analysis, JSON/MD | `sections/03_methods.tex:258`; discussed conceptually in `sections/05_discussion.tex:29` | Supplement or short limitation note; avoid overclaim in main |
| Qualitative/video failure analysis | J09 | `paper_experiment_data_curated_20260522/reports/journal_d3/J09_visual_video_failure/`; raw visuals under `results/journal_d3/J09_visual_video_failure/` | qualitative panels, video/failure notes | Indirectly supports `sections/04_results.tex:101`, `sections/04_results.tex:430` | Main paper selected visual panels; complete qualitative audit in supplement |
| Complexity/runtime/system cost | J10 | `paper_experiment_data_curated_20260522/reports/journal_d3/J10_complexity_runtime/` | params, train time, checkpoint size, memory where retained, complexity report | `sections/04_results.tex:312`; merged with J35 in table | Main paper concise system table; raw logs/protocol notes in supplement |
| LuSh data audit | J11 | `paper_experiment_data_curated_20260522/reports/journal_d3/J11_LuSh_data_audit/` | LuSh scene/data statistics, JSON/MD | `sections/04_results.tex:8`, `sections/04_results.tex:355` | Supplement dataset/protocol provenance |
| LuSh second-dataset stress test | J12 | `paper_experiment_data_curated_20260522/reports/journal_d3/J12_LuSh_external/`; raw outputs under `results/journal_d3/J12_LuSh_external/` | PSNR, SSIM, LPIPS, brightness, pred/high means, low-recon PSNR, train time, failure notes | `sections/04_results.tex:355`, `sections/04_results.tex:362` | Main paper stress-test table; additional scenes/baseline caveats in supplement |
| Modern baseline availability audit | J13 | `paper_experiment_data_curated_20260522/reports/journal_d3/J13_modern_baseline_audit/` | implementation/runnability notes, smoke logs | Related-work/protocol background only | Supplement or internal planning; not main camera-ready |
| Paper table/figure planning | J14 | `paper_experiment_data_curated_20260522/reports/journal_d3/J14_paper_tables_figures/` | figure plan, table drafts | Not directly cited | Internal only |
| Image/video index | J21 | `paper_experiment_data_curated_20260522/reports/journal_d3/J21_image_video_index/` | visual index CSV/JSON | Not directly cited | Supplement provenance or internal only |
| Paper table drafts | J22 | `paper_experiment_data_curated_20260522/reports/journal_d3/J22_paper_tables/` | generated table JSON/MD | Current tables appear manually in `sections/04_results.tex` | Internal/source provenance only |
| Paper figure plan | J23 | `paper_experiment_data_curated_20260522/reports/journal_d3/J23_paper_figures/` | figure plan JSON/MD | Not directly cited | Internal only |
| Claim-boundary audit | J24 | `paper_experiment_data_curated_20260522/reports/journal_d3/J24_claim_boundary/` | claim summary JSON/MD | Supports limitations in `sections/05_discussion.tex` | Supplement or internal checklist |
| 2-D enhancement plus Zip-NeRF brightness baseline | J25 | `paper_experiment_data_curated_20260522/reports/journal_d3/J25_2D_enhance_zip/`; raw outputs under `results/journal_d3/J25_2D_enhance_zip/` | PSNR, SSIM, LPIPS, brightness, enhanced input stats, low-only flags, D3 deltas, params, train time, visual panels | `sections/04_results.tex:30`, `sections/04_results.tex:50`, `sections/04_results.tex:79`, `sections/04_results.tex:112`, `sections/04_results.tex:337` | Main paper as compact diagnostic baseline; full per-scene table and enhancer audit in supplement |
| Early tau sensitivity subset | J26 | `paper_experiment_data_curated_20260522/reports/journal_d3/J26_D3_tau_sensitivity/` | tau 0.40/0.46/0.52 for Buu/Chair/Sofa, progress, table | Superseded by J31 in main | Supplement only if needed as provenance for reused rows |
| All-scene multi-seed audit | J27 | `paper_experiment_data_curated_20260522/reports/journal_d3/J27_seed_variance/`; raw outputs under `results/journal_d3/J27_seed_variance/` | 45 rows: 5 scenes x 3 methods x 3 seeds, PSNR, SSIM, LPIPS, brightness, low-recon, phi stats, train time, paths, visuals | `sections/04_results.tex:196`, `sections/04_results.tex:198`; provenance in `sections/07_reproducibility.tex:42` | Main paper summarized statistics only; full 45-row table in supplement |
| True-NVS orbit videos | J27 videos | `logs/diagnostics/journal_d3/J27_true_nvs_orbit_videos/`; `paper_experiment_data_curated_20260522/rendered_videos/` | MP4s, contact sheets, orbit frame products | `sections/04_results.tex:289`, `sections/04_results.tex:437` via J35 summaries | Main paper metrics only; videos/contact sheets in supplement |
| Schedule sensitivity | J28 | `logs/diagnostics/journal_d3/J28_schedule_sensitivity/`; raw outputs under `results/journal_d3/J28_schedule_sensitivity/` | no-schedule/early/default/late metrics for Buu/Chair/Sofa | `sections/04_results.tex:196`; `sections/05_discussion.tex:13` | Supplement or brief main text; avoid large table in main |
| Quality-time curve | J29 | `logs/diagnostics/journal_d3/J29_quality_time_curve/`; raw outputs under `results/journal_d3/J29_quality_time_curve/` | 2K/5K/10K/20K checkpoints, PSNR/quality-time plot | `sections/04_results.tex:217` | Main figure if readable; raw rows in supplement |
| Controlled identifiability stress | J30 | `logs/diagnostics/journal_d3/J30_identifiability_controlled/`; raw outputs under `results/journal_d3/J30_identifiability_controlled/` | reciprocal scaling diagnostic outputs | `sections/03_methods.tex:258`; limitation text | Supplement or limitations only |
| Full-scene tau sensitivity | J31 | `paper_experiment_data_curated_20260522/reports/journal_d3/J31_full_tau_sensitivity/`; raw outputs under `results/journal_d3/J31_full_tau_sensitivity/` | 21 rows: LOM 5 scenes + LuSh 2 scenes at tau 0.40/0.46/0.52, PSNR, SSIM, LPIPS, brightness, means, low-recon, train time, config/manifest | `sections/04_results.tex:222`, `sections/04_results.tex:224`, `sections/04_results.tex:260`; discussion at `sections/05_discussion.tex:13` | Main paper average/selected table or plot; full 21-row table in supplement |
| LuSh failure analysis | J32 | `paper_experiment_data_curated_20260522/reports/journal_d3/J32_lush_failure_diagnostic/` | method summary, per-frame brightness, histogram summary, phi distribution, LuSh tau subset, JSON/MD report | `sections/04_results.tex:380`, `sections/04_results.tex:398`, `sections/04_results.tex:400`; limitations at `sections/05_discussion.tex:27` | Main paper condensed failure table; histograms/per-frame details in supplement |
| Adaptive low-only exposure prior | J33 | `paper_experiment_data_curated_20260522/reports/journal_d3/J33_adaptive_exposure_prior/` | low-only scene statistics, fixed/adaptive tau, PSNR/SSIM/LPIPS/brightness deltas, reused-row status | `sections/03_methods.tex:137`, `sections/04_results.tex:402`, `sections/04_results.tex:404`; discussion at `sections/05_discussion.tex:15` | Main paper concise mitigation result; full rule/statistics/provenance in supplement |
| Frequency-decoupling feature-fraction sweep | J34 | `paper_experiment_data_curated_20260522/reports/journal_d3/J34_frequency_decoupling_sweep/`; raw outputs under `results/journal_d3/J34_frequency_decoupling_sweep/` | 25 rows: 5 LOM scenes x 5 feature fractions, PSNR, SSIM, LPIPS, brightness, low-recon, phi mean/p05/p95/leakage/saturation, train time, texture-leakage visuals | `sections/03_methods.tex:202`, `sections/04_results.tex:159`, `sections/04_results.tex:161`, `sections/04_results.tex:182`; discussion at `sections/05_discussion.tex:17` | Main paper compact average table/one visual; full per-scene sweep and all visuals in supplement |
| Local exposure/color diagnostics | J35 local | `paper_experiment_data_curated_20260522/reports/journal_d3/J35_revision_response_backlog/J35_local_exposure_color_{summary,table}.csv` | saturation rate, under-exposure rate, local luminance MAE, CIEDE2000 DeltaE, RGB L1, per-scene and summary | `sections/04_results.tex:42`, `sections/04_results.tex:335`, `sections/04_results.tex:337` | Main paper compact summary table; per-scene table in supplement |
| Orbit/view consistency | J35 view | `paper_experiment_data_curated_20260522/reports/journal_d3/J35_revision_response_backlog/J35_view_consistency_{summary,table}.csv`; videos under `rendered_videos/` | brightness variance, brightness drift std, adjacent-frame RGB L1 mean/p95, frames/fps, contact sheets, MP4 paths | `sections/04_results.tex:42`, `sections/04_results.tex:289`, `sections/04_results.tex:291`, `sections/04_results.tex:437` | Main paper compact summary table; full video/contact-sheet index in supplement |
| Runtime/system metrics | J35 system plus J10 | `paper_experiment_data_curated_20260522/reports/journal_d3/J35_revision_response_backlog/J35_system_metrics_table.csv`; `J10_complexity_runtime/` | params, added params, checkpoint MB, train time, warm render seconds/frame, FPS, rays/s, JIT time, peak memory where retained, protocol notes | `sections/04_results.tex:312`, `sections/04_results.tex:314`; discussion at `sections/05_discussion.tex:23` | Main paper concise system table; long protocol notes and missing-memory caveats in supplement |
| Qualitative panels and current paper figures | J35/figure assets | `paper_experiment_data_curated_20260522/latex_project/figures/`; supporting assets in `rendered_videos/` and J34 visuals | LOM grid, LuSh grid, decomposition visualization, texture leakage, quality-time curve | Figure labels in `sections/03_methods.tex` and `sections/04_results.tex` | Main paper needs fewer, clearer panels; full galleries in supplement |
| Snapshot/provenance package | J35 provenance | `paper_experiment_data_curated_20260522/reports/journal_d3/J35_revision_response_backlog/` | snapshot manifest, source/config/LaTeX SHA list, frozen artifact tarball/checksum, split manifests, revision reports | `sections/07_reproducibility.tex:41`, `sections/07_reproducibility.tex:47` | Supplement/Data Availability; avoid long hashes/paths in main |

## Publication-Quality Risks In Current Figures And Tables

| Item | Current location | Risk | Concrete reason | Suggested disposition |
|---|---|---|---|---|
| Mechanism comparison table | `sections/02_related_work.tex:29` | Borderline for main paper | Large prose cells in a full-width table; reads like review-response material; likely cramped in two-column PDF | Keep only concise mechanism axes in main or move expanded version to supplement |
| Dataset protocol table | `sections/04_results.tex:10` | Mostly acceptable | Includes low/high means useful for protocol, but table is wide and may duplicate reproducibility table | Keep compact in main; move detailed split stats to supplement if space is tight |
| Detailed LOM audit table | `sections/04_results.tex:79` | Not publication-quality for main | Each scene cell packs PSNR/SSIM/LPIPS/brightness/N; cells are overcrowded and hard to scan | Main paper should use compact averages plus selected per-scene highlights; full table to supplement |
| Ablation table | `sections/04_results.tex:118` | Borderline | Multi-metric slash cells; many variants; still tied to Buu/Chair/Sofa only | Main paper can retain a simplified design-ablation table; full variants in supplement |
| Phi diagnostics table | `sections/04_results.tex:137` | Acceptable but terse | Diagnostic names require definitions; `n/a` for NGP-CF may distract | Keep only if definitions are nearby; otherwise move to supplement |
| Feature-fraction sweep table | `sections/04_results.tex:161` | Too dense for main as-is | Five fraction rows with five metrics plus phi diagnostics; caption includes internal ID | Use a compact average table or plot in main; full 25-row sweep in supplement |
| Texture leakage figure | `sections/04_results.tex:182`; `fig_j34_texture_leakage_bike.png` | Not publication-quality as-is | 720 x 785 PNG; 5 rows x 4 columns; small panels likely unreadable in a single column; internal ID in caption | Regenerate high-resolution/vector or use one/two representative rows in main; full grid in supplement |
| Decomposition visual | `sections/04_results.tex:189`; `fig_decomposition_visual.pdf` | Dense | Five scenes x five columns makes small maps/error panels; colorbar/normalization may be hard to read | Consider 2-3 representative scenes in main; all scenes in supplement |
| Multi-seed table | `sections/04_results.tex:198` | Dense | Mean(std; CI) across five metrics in a full-width table; internal ID in caption | Main paper should summarize PSNR/LPIPS/brightness stability; full statistics in supplement |
| Quality-time figure | `sections/04_results.tex:217`; `fig_quality_time.png` | Needs regeneration | 816 x 612 PNG is low for print; likely raster fonts; no vector source in figure folder | Regenerate as PDF/SVG with IEEE-sized fonts |
| Full tau-sensitivity table | `sections/04_results.tex:224` | Too large for main | 21 rows, four quality metrics, scene/tau repetition; caption has internal ID; audit style | Main paper should show average table and maybe one plot; full per-scene table in supplement |
| Average tau-sensitivity table | `sections/04_results.tex:260` | Main-paper suitable after wording cleanup | Compact but still caption uses internal ID | Keep in main after removing internal ID |
| View-consistency table | `sections/04_results.tex:291` | Main-paper suitable but needs wording cleanup | Compact metrics; caption uses internal ID; NGP-CF can mislead due under-bright collapse | Keep in main with careful caption; full video table in supplement |
| System metrics table | `sections/04_results.tex:314` | Main-paper suitable but needs cleanup | `n/a` values and mixed GS/NeRF methods; caption uses internal ID; protocol notes live in CSV not table | Keep concise table in main; put missing-memory caveats and logs in supplement |
| Local exposure/color table | `sections/04_results.tex:337` | Borderline | Five local metrics in one table; may be small in single column; caption uses internal ID | Keep compact summary in main if space allows; per-scene table in supplement |
| LuSh result table | `sections/04_results.tex:362` | Acceptable | Compact stress-test table; ensure negative-result framing remains concise | Keep in main |
| LuSh failure diagnostic table | `sections/04_results.tex:380` | Dense for main | Many diagnostic columns; tau columns reference internal sweep; caption uses internal IDs | Main paper should condense; per-frame/histogram/phi tables in supplement |
| Adaptive prior table | `sections/04_results.tex:404` | Not camera-ready as-is | Status/reused column and internal-ID caption read like audit log; many zero deltas on LOM | Main paper should summarize LOM unchanged + LuSh mitigation; detailed low-only statistics in supplement |
| LuSh stress visual | `sections/04_results.tex:430`; `fig_lush_stress_visual.pdf` | Dense | Full-view plus crops for two scenes/methods; likely small text/crops in two-column layout; negative result may need simpler visual | Keep one clean stress-test figure or move expanded crop panel to supplement |
| Reproducibility metadata table | `sections/07_reproducibility.tex:23` | Not main-paper quality | Long artifact paths, SHA hashes, split paths, and runner-log details are better suited to supplement | Move detailed provenance to supplement; main paper should retain protocol paragraph and Data Availability pointer |
| Unused Buu/Chair/Sofa comparison PNGs | `fig_buu_comparison.png`, `fig_chair_comparison.png`, `fig_sofa_comparison.png` | Not current publication figures | Low 1040 x 380 raster images; unclear provenance from filename; not currently included | Keep as internal or supplement only after source verification |

## Immediate Camera-Ready Cleanup Targets

- Remove internal IDs such as J31/J32/J33/J34/J35 from captions and running prose in the main manuscript.
- Convert reviewer-response phrasing such as "audit", "diagnostic", "reused", "failure-boundary", and long artifact provenance into concise IEEE paper wording.
- Move long paths, SHA hashes, runner logs, reused-row status, and exhaustive manifest references to supplementary material.
- Preserve low-only language: training uses low-light RGB only; high-light/well-exposed frames are evaluation-only.
- Prefer main-paper tables that have one number per cell or a small metric set; move slash-packed per-scene audit cells to supplement.
- Regenerate raster figures that will appear in the main paper as vector PDF/SVG or high-resolution images with fonts readable at IEEE two-column width.
