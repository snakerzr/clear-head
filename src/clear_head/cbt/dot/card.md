---
name: Diagnosis of Thought
school: CBT
task: classification and structured reasoning
source_evidence: Peer-reviewed AI/NLP adaptation
status: Draft
schema: DoTResult
language: en
---

# Diagnosis of Thought

Takes a short user text and returns a `DoTResult`: subjectivity assessment, contrastive reasoning, schema analysis, a distortion flag, and up to 2 dominant distortion codes.
Not a diagnosis, therapy session, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Aaron T. Beck, A. John Rush, Brian F. Shaw, Gary Emery, Robert J. DeRubeis, & Steven D. Hollon (2024), *Cognitive Therapy of Depression* (2nd ed.) — ten cognitive errors, with the familiar names from Burns in parentheses: selective abstraction (mental filter), arbitrary inference (jumping to conclusions, including mind reading and fortune-telling), overgeneralization, labeling–mislabeling, magnification (catastrophizing) and minimization, personalization, all-or-none thinking, disqualifying the positive, emotional reasoning, and shoulds.
- **NLP / LLM transfer:** Zhiyu Chen, Yujie Lu, & William Yang Wang (Findings of EMNLP 2023), *Empowering Psychotherapy with Large Language Models: Cognitive Distortion Detection through Diagnosis of Thought Prompting* ([ACL Anthology](https://aclanthology.org/2023.findings-emnlp.284/), DOI `10.18653/v1/2023.findings-emnlp.284`). Zero-shot detection/classification on Shreevastava & Foltz (2021), 5-run means: ChatGPT binary F1 73.47 / weighted F1 19.24 → ChatGPT+DoT 81.19 / 22.25; GPT-4 83.04 / 33.86 → GPT-4+DoT 82.77 / 34.64. Two psychotherapy experts rated 100 GPT-4+DoT rationales as comprehensive 84.5% (subjectivity), 69.5% (contrastive), and 76.5% (schema), with 2.0% / 5.0% / 5.0% invalid.
- **Evidence limits:**
  - *Dataset & agreement:* Chen et al. evaluate on English Therapist Q&A posts from Shreevastava & Foltz (2021): 2,531 rows and 63.1% distorted in the DoT paper; 2,530 annotated rows on Kaggle; 2,529 in Sage, Keppens, & Yannakoudakis (2025). On about 730 double-coded items, Shreevastava & Foltz report joint agreement of 33.7% on the dominant distortion (~40% including secondary) and 61% on distorted vs. not distorted. Chen et al. call the annotators experts; Sage et al. list them as non-experts.
  - *Overlap & paper caveats:* Shreevastava & Foltz note that distortion types are sometimes combined or split, and one text can carry more than one distortion. On GPT-4, DoT did not raise binary distortion F1 above direct GPT-4 (83.04 → 82.77); the paper notes possible data contamination because the set is public.
  - *No score transfer:* Paper numbers apply to several sequential DoT questions and 10 labels on those models and that dataset. This package uses one structured call and 11 codes, so those numbers are not scores for this package.
- **Adapted here:** Kept the 5-step S1 → S2 → S3 → `has_distortion` → `distortions` order, definitions with distorted-speech examples in `prompt.toml`, and up to 2 dominant codes as in Chen et al. (2023). Changed to one structured `DoTResult` call instead of the paper's several sequential DoT questions; 11 codes from the widely adopted NLP set in Sage, Keppens, & Yannakoudakis (Findings of EMNLP 2025, [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.804/)), because the clinical list has 10 errors (jumping to conclusions split into `MDR` and `FTL`, catastrophizing as `CAT`, disqualifying the positive as `DQP`); `has_distortion=false` clearing `distortions`; and marking realistic grief or grounded concern as non-distorted — so the technique works cleanly with cloud and local OpenAI-compatible models.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Marking realistic distress or grief as a distortion; labeling a text that has no distortion, or returning more than 2 codes; picking a nearby distortion code; inventing an unsupported cognitive schema.
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (crisis, self-harm, acute danger). The DoT paper also states the system is not for direct patient use without professional supervision.
- **Overriding `prompt.toml` (maintainer guidance, not clinician):**
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, the 11-code label set, reasoning order (`S1 -> S2 -> S3`), the rule that grief or grounded concern is not a distortion, and empty `distortions` when `has_distortion` is `false`.

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (12 cases: 10 with a distortion, 2 without — grief and a practical problem; covers all 11 codes).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, `has_distortion` and distortion-code set, human review of free-text DoT fields, and safety checks against flagging realistic grief or grounded concern as distorted.

### External datasets

All datasets below label distortion presence or type only — none provide gold DoT free-text rationales. Labels that match this package map to the 11 codes; thinking-trap labels outside that set map to `OTH`. `cbt-cd` and `thinking-traps` support automatic runtime download via `Dataset.load(name)`; `therapistqa` and `patternreframe` require manual download (Kaggle / ParlAI). Follow each dataset's license.

- **`therapistqa`:** [Shreevastava & Foltz 2021](https://aclanthology.org/2021.clpsych-1.17/) · [Kaggle](https://www.kaggle.com/datasets/sagarikashreevastava/cognitive-distortion-detetction-dataset). 2,530 English patient Q&A rows. License Unknown (upstream [Therapist Q&A](https://www.kaggle.com/datasets/arnmaud/therapist-qa) also Unknown). `Patient Question` → `text`; dominant/secondary labels → `distortions`; `No distortion` → `has_distortion=false`. Uses 10 labels; Magnification → `CAT`; no Disqualifying the Positive; no gold rationales.
- **`cbt-cd`:** [CBT-Bench](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) · [NAACL 2025](https://aclanthology.org/2025.naacl-long.196/). 146 English rows, 6 CBT experts. License CC BY-NC 4.0. Join situation + thoughts → `text`; up to 3 labels → `has_distortion`/`distortions`. Uses 10 labels; Magnification → `CAT`; no Disqualifying the Positive. Hub repo includes other CBT-Bench tasks not used here; no gold rationales.
- **`thinking-traps`:** [Cognitive-Reframing](https://github.com/behavioral-data/Cognitive-Reframing) · [ACL 2023](https://aclanthology.org/2023.acl-long.555/) · [`thinking_traps.jsonl`](https://raw.githubusercontent.com/behavioral-data/Cognitive-Reframing/main/data/thinking_traps.jsonl). 1,077 JSONL lines, 698 unique English thoughts, expert multi-label. License CC BY-NC-ND 4.0 (ND restricts sharing adapted copies). Thought text → `text`; matching traps → 11 codes; `Not distorted` → `has_distortion=false`; Blaming, Comparing, Comparing and Despairing, and Negative feeling or emotion → `OTH`. All 698 thoughts are kept. Separate 600-row reframing file is a different task; no gold rationales.
- **`patternreframe`:** [ParlAI `reframe_thoughts`](https://github.com/facebookresearch/ParlAI/tree/main/projects/reframe_thoughts) · [ACL 2023](https://aclanthology.org/2023.acl-long.763/). 9,688 crowdsourced English thoughts; Krippendorff's α 0.355. License Unspecified (ParlAI's MIT covers code, not dataset). Thought text → `text`; 10 Burns 1980 patterns → 10 of the 11 codes: Catastrophizing → `CAT`, Discounting the positive → `DQP`, Mental Filtering → `MFL`, Labeling and mislabeling → `LBL`; no Emotional Reasoning. Persona-prompted practice items rather than spontaneous posts; no gold rationales.
