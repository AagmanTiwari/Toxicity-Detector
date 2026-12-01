# Dataset record and label mapping

## Current data

The bundle contains five authored CSV examples used for interface demonstration. They are not a training or evaluation dataset. No Twitter/Jigsaw/HateXplain/HASOC content is redistributed. The ML integration smoke creates synthetic rows in a temporary directory and deletes them afterward.

## Canonical CSV

Required columns: `text,class_label,toxicity,insult,threat,identity_attack,obscene,sexual_explicit`.

`class_label` is `hate`, `offensive`, `neutral` or blank. Each multi-label field is `0`, `1` or blank. Optional `author_id`, `thread_id`, `source`, subgroup annotations and rationale fields must have documented provenance. Missing annotations remain blank until the training loader maps them to -1.

| Source | Supported adapter | Mapping | Unknowns / caveats |
|---|---|---|---|
| Davidson | CSV | class 0→hate, 1→offensive, 2→neutral | All six binary labels stay unknown; do not infer them from class |
| Jigsaw Toxic Comment | CSV | toxic→toxicity, insult→insult, threat→threat, identity_hate→identity_attack, obscene→obscene | No three-class ground truth, no sexual_explicit; identity_hate is only a provisional mapping |
| Jigsaw Unintended Bias | Not automated | Requires source-specific mapping of fractional annotations | Thresholding fractions loses disagreement; define policy first |
| HateXplain | Not automated | Requires class/rationale adjudication | Token alignment and annotator aggregation must be documented |
| HASOC / Hinglish sets | Not automated | Convert manually to canonical schema after license review | Hindi, transliterated Hindi and code mixing require separate evaluation |

The user-proposed category “BNSN” is usually called **BNSP** (background negative, subgroup positive). The metric implementation uses `bnsp_auc` consistently. Undefined subgroup AUCs are null, never an invented zero or perfect score.

## Before importing any real dataset, record

Dataset title and URL; version/date; license/terms; redistribution rights; intended research/commercial use; collection context; language coverage; label definitions; annotator instructions; disagreement handling; privacy constraints; source IDs; permitted retention; exact conversion command and checksum.

## Audit checklist

- Review at least a documented sample of hate/offensive disagreements with two annotators if possible.
- Include benign identity statements, counterspeech, news quotations, reclaimed terms and dialect variation.
- Track label prevalence and unknown-label counts by source and split.
- Use real author/thread grouping when available. Missing grouping is a limitation, not proof of no leakage.
- Review near-duplicates, translated duplicates and repeated templates across source datasets.
- Keep a frozen test manifest and prevent feedback rows from entering it.
- Do not infer sensitive user attributes from posts. Fairness slices should use consented dataset annotations or synthetic templates, not user profiling.

## DVC workflow (after initializing your own Git repository)

```bash
git init
dvc init
dvc add data/private/canonical.csv
dvc add data/private/splits
git add .gitignore .dvc data/private/*.dvc
```

Configure an authorized private DVC remote yourself. Never commit raw social posts or credentials. DVC commands are provided; no remote or dataset version was created during delivery.
