## Task

Given two affiliation strings, we need to produce a score that reflects how likely they are to refer to the same organization. This problem can thus be understood as reranking task, where, given a set of candidates matches returned by a retrieval process, we need to sort the candidates so the correct match is also the highest scoring match.

## Base Model

We fine-tune [jina-reranker-v2-base-multilingual](https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual), a cross-encoder reranker from Jina AI.

## Training Data Generation

### Primary Dataset

The primary training dataset (~8K curated triplets, hosted on HuggingFace as `cometadata/triplet-loss-for-embedding-affiliations-sample-1`) is generated through a six-stage pipeline that takes real-world affiliation strings with known ROR assignments and produces triplets of (anchor, positive, negative) examples.

#### Stage 1: Load

The pipeline starts with a Parquet file of affiliation strings extracted from [OpenAlex](https://openalex.org/), each paired with a ROR ID assigned by one of their matching processes and a sampling weight reflecting how frequently that affiliation-ROR pair appears across the OpenAlex corpus. More common affiliations are proportionally represented in the training data.

#### Stage 2: Validate

Each affiliation is then validated against the ROR data dump to confirm the assignment is plausible. To do so, two checks are made:

- The affiliation text must contain at least one name variant from the assigned ROR record (using normalized substring matching). For example, "Department of Physics, Stanford University" passes because "Stanford University" appears as a name in Stanford's ROR record.
- If a country can be detected in the affiliation text (using `pycountry` plus some common variants like "USA", "UK", "P.R. China"), it must match the country in the ROR record. This catches misassignments where, say, for example a French university is incorrectly linked to a ROR ID for a US organizations. These checks typically retain 60-80% of the input affiliations.

#### Stage 3: Match

Each validated affiliation is then queried against a local instance of the ROR API's single search affiliation matching endpoint. This confirms that the API's match (i.e. the`"chosen"=True` result) agrees with the ROR ID assinged by OpenAlex. Only affiliations where the API and the pre-assignment agree are kept, as a second layer of validation.

In this stage, we  also captures the candidate ROR IDs that the API considered high-scoring potential matches, but did not choose. These candidates become the source of hard negatives in the next stage, as they are organizations that are semantically close enough to confuse the API's own matching algorithm, making for instructive negative examples.

#### Stage 4: Generate Triplets

For each confirmed match, we constructs triplets with two types of negatives:

- For hard negatives (which we target ~80% of the dataset to comprise), we check each unmatched candidate ROR ID returned by the API and select the most similar affiliation string from that organization's pool in the OpenAlex dataset. Organizations related to the anchor's organization in ROR's hierarchy (parent, child, sibling) are excluded from negative selection to prevent weak negatives like "MIT Lincoln Lab" appearing as a negative for "MIT".

- For easy negatives (targetting ~20% of the dataset), we randomly select affiliations from unrelated organizations to provide a baseline contrast and help the model learn obvious distinctions.

This hard-to-easy ratio can be controlled by a configurable parameter. For each triplet anchor, the number of easy negatives is computed dynamically to achieve the target ratio based on how many hard negatives were available.

Positive selection uses one of two similarity modes:

- We selects positives from the same ROR ID, spread across the similarity range using fuzzy string matching with rapidfuzz. 
- We can separately use the [AffilGood dense retriever](https://huggingface.co/SIRIS-Lab/affilgood-dense-retriever) to compute cosine similarity on sentence embeddings. Positives must be more similar to the anchor than the negative, and the pipeline picks the median candidate to avoid trivially easy positives.

#### Stage 5: Metrics

Each triplet is scored for difficulty using its similarity ratios:

- `positive_dist_ratio`: How similar the anchor is to the positive (0-100)
- `negative_dist_ratio`: How similar the anchor is to the negative (0-100)
- `difficulty`: The difference (`positive_dist_ratio - negative_dist_ratio`). Higher values mean the triplet is easier because the positive is clearly more similar than the negative.

#### Stage 6: Sort for Curriculum Learning

Triplets are sorted by difficulty in descending order (easiest first), implementing a curriculum learning strategy. The model sees clear-cut cases first and gradually encounters harder examples as training progresses. This ordering is preserved in the dataset and used directly during training.

### Supplementary Dataset: AffilGood Hard Cases

The [AffilGood contrastive dataset](https://huggingface.co/datasets/SIRIS-Lab/affilgood-contrastive-dataset) from SIRIS-Lab provides additional triplets focused on institution disambiguation. We don't use this dataset wholesale, but instead, mine it for cases where the model is weakest.

#### Scoring

After the initial model is trained on the primary triple dataset, we use it to score every triplet in AffilGood. For each triplet, the model scores the (anchor, positive) and (anchor, negative) pairs, and we compute the margin, meaning the difference between the positive score and the negative score. Special tags in the AffilGood data (like `[MENTION]`, `[CITY]`, `[COUNTRY]`) are stripped before scoring so the model sees clean text.

The scoring ideally produces a distribution analysis showing what fraction of triplets fall into different margin buckets, along with the model's overall accuracy on the dataset.

#### Filtering

Triplets where the model's margin is low (for which we set a default threshold of < 0.05) represent cases where the model can barely distinguish the positive from the negative, or just gets things wrong entirely. These are hopefully the cases where additional training signal will be most valuable.

## Training Procedure

### Mixed Dataset Training

Training uses a single-phase mixed approach. The base `jina-reranker-v2-base-multilingual` model is fine-tuned on a combined dataset:

- We use the primary triplets (~8K), the curated curriculum-ordered dataset, as the dominant portion
- Then the AffilGood hard cases as a small supplement (defaulting to 10% of the primary dataset size) drawn from the filtered AffilGood cases where the model struggles most

The triplets are converted to pairwise format for the cross-encoder, so each (anchor, positive, negative) triplet becomes two pairs: (anchor, positive) with label 1 and (anchor, negative) with label 0. The combined pairs are then shuffled before training.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Loss function | Binary cross-entropy |
| Epochs | 2 |
| Batch size | 32 |
| Learning rate | 2e-5 |
| Warmup ratio | 10% |
| Precision | bf16 |
| Evaluation metric | NDCG@10 on validation set |
| Checkpoint strategy | Save every 500 steps, keep best 2 |
| Best model selection | Load best checkpoint at end based on validation NDCG@10 |
| Random seed | 42 |

### Validation Strategy

The validation set consists of the hardest 5% of the primary dataset (the tail of the curriculum-ordered data). Because the dataset is sorted by difficulty with easy examples first, slicing the last 5% gives us the most challenging cases for validation. This means the validation set is intentionally harder than the training distribution, providing a conservative estimate of model quality.

Validation uses a reranking evaluator: for each validation triplet, the model must rank the positive above the negative, measured by NDCG@10.

### Iterative Refinement

The training pipeline supports iteration:

1. Train the base model on the primary dataset
2. Score AffilGood with the trained model to find its weak spots
3. Retrain from the base model, mixing primary data with the hard AffilGood cases
4. Repeat steps 2-3 to progressively target the model's remaining failure modes from an evaluation dataset or to identify where we should incorporate new data

Each iteration starts from the base model (not the previous fine-tuned version) to avoid compounding any drift, but with an enriched training mix that addresses previously identified weaknesses.

## Evaluation

In addition to whatever evaluation dataset is used, we benchmark base versus fine-tuned models across 300+ synthetic test cases organized into 10 categories of increasing difficulty:

| Category | Description | Example |
|----------|-------------|---------|
| Exact Match | Identical or near-identical strings, word reorders, articles | "University of Tokyo" -> "The University of Tokyo" |
| OCR/Noise | Character errors, missing spaces, merged text, punctuation artifacts, footnote markers | "Stan ford University" -> "Stanford University" |
| Abbreviations | Acronyms, informal names, lab abbreviations | "Massachusetts Institute of Technology" -> "MIT" |
| Hierarchical | Departments, schools, labs, research centers within institutions | "Dept. of CS, MIT" -> "Massachusetts Institute of Technology" |
| Medical | Teaching hospitals, medical schools, affiliated clinical centers | "Massachusetts General Hospital" -> "Harvard University" |
| Research Labs | National labs, corporate research divisions, government institutes | "SLAC National Accelerator Laboratory" -> "Stanford University" |
| Multilingual | Native scripts, romanizations, diacritics, full-width characters, mixed-script text | "北京大学" -> "Peking University", "ETH Zurich" -> "ETH Zürich" |
| Disambiguation | Confusable institution names, shared abbreviations | "University of Washington" vs. "Washington University in St. Louis" |
| Negative Controls | Non-affiliation strings that should not match anything | "Acknowledgements", "References", "Supplementary Materials" |
| Combined | Multiple challenges simultaneously | "dept. phys., harv ard univ., cambridge ma" -> "Harvard University" |

For each test case, the model scores the anchor against the positive match and all negative candidates. The evaluation measures:

- Accuracy
- Mean Reciprocal Rank (MRR)
- Score gap (difference between the positive's score and the best negative's score)
- Tier-level breakdowns (accuracy and MRR per category to identify strengths and weaknesses of the fine-tune)
