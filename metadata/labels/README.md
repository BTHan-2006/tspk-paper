Label metadata used for PCA/SI/KNN evaluation.

Files
- `1kgp_phase3_superpopulation.tsv`: sample-to-population and sample-to-superpopulation map for the phased 1000 Genomes Project analyses.

Expected columns
- `sample_id`
- `population`
- `superpopulation`

The current evaluation scripts require `sample_id` and one chosen label column, typically `superpopulation`.
