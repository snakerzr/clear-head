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

- **Clinical source:** David D. Burns (1999, rev. ed.), *Feeling Good: The New Mood Therapy* ([feelinggood.com](https://feelinggood.com/)) — ten common cognitive distortions used in CBT self-help (all-or-nothing thinking, overgeneralization, mental filter, disqualifying the positive, jumping to conclusions [mind reading and fortune telling], magnification, emotional reasoning, should statements, labeling, personalization).
- **NLP / LLM transfer:** Zhiyu Chen, Yujie Lu, & William Yang Wang (Findings of EMNLP 2023), *Empowering Psychotherapy with Large Language Models: Cognitive Distortion Detection through Diagnosis of Thought Prompting* ([ACL Anthology](https://aclanthology.org/2023.findings-emnlp.284/), DOI `10.18653/v1/2023.findings-emnlp.284`). Zero-shot detection/classification on Shreevastava & Foltz (2021), 5-run means: ChatGPT binary F1 73.47 / weighted F1 19.24 → ChatGPT+DoT 81.19 / 22.25; GPT-4 83.04 / 33.86 → GPT-4+DoT 82.77 / 34.64. Two psychotherapy experts rated 100 GPT-4+DoT rationales as comprehensive 84.5% (subjectivity), 69.5% (contrastive), and 76.5% (schema), with 2.0% / 5.0% / 5.0% invalid. Code taxonomy also follows Sage, Keppens, & Yannakoudakis (Findings of EMNLP 2025, [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.804/)), which recommends Burns (1999) as the default taxonomy with 11 codes.
- **Evidence limits:**
  - *Dataset & agreement:* Source studies use English Therapist Q&A posts (2,531 rows in the DoT paper, 63.1% distorted; 2,530 on Kaggle; 2,529 in the 2025 survey). Across ~730 double-coded items in Shreevastava & Foltz, joint agreement was 33.7% on the dominant distortion (~40% including secondary) and 61% on distorted vs. not distorted; the DoT paper describes annotators as experts while the 2025 survey lists them as non-experts.
  - *Overlap & paper caveats:* Distortion definitions overlap; on GPT-4, DoT did not raise binary distortion F1 above direct GPT-4; the paper notes possible data contamination because the set is public.
  - *No score transfer:* Paper numbers apply to multi-turn prompts and 10 labels on those models/data — they are not scores for this package.
- **Adapted here:** Kept the 5-step S1 → S2 → S3 → `has_distortion` → `distortions` order, definitions with distorted-speech examples in `prompt.toml`, and up to 2 dominant codes as in Chen et al. (2023). Changed to one structured `DoTResult` call (no multi-turn dialog loop), 11 codes (Burns 1999 / Sage et al. EMNLP 2025, splitting `Magnification` into `CAT` and `DQP`), `has_distortion=false` clearing `distortions`, and marking realistic grief or grounded concern as non-distorted — so the technique works cleanly with cloud and local OpenAI-compatible models.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Marking realistic distress or grief as a distortion; over-labeling; picking a nearby distortion code; inventing an unsupported cognitive schema.
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (crisis, self-harm, acute danger). The DoT paper also states the system is not for direct patient use without professional supervision. Present outputs as LLM draft analyses, not clinical diagnoses.
- **Overriding `prompt.toml`:**
  - *Safer to change:* tone, examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, the 11-code label set, reasoning order (`S1 -> S2 -> S3`).

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 cases: 8 with a distortion, 2 without; covers 9 of 11 codes — `AON` and `CAT` absent).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, `has_distortion` and distortion-code set, human review of free-text DoT fields, and safety checks against flagging realistic grief or grounded concern as distorted.

### External datasets

All datasets below label distortion presence or type only — none provide gold DoT free-text rationales, and labels must be mapped to this package's 11 codes. `cbt-cd` and `thinking-traps` support automatic runtime download via `Dataset.load(name)`; `therapistqa` and `patternreframe` require manual download (Kaggle / ParlAI). Follow each dataset's license.

| `Dataset.load` name | Source & size | License | Mapping & gaps |
| --- | --- | --- | --- |
| `therapistqa` | [Shreevastava & Foltz 2021](https://aclanthology.org/2021.clpsych-1.17/) · [Kaggle](https://www.kaggle.com/datasets/sagarikashreevastava/cognitive-distortion-detetction-dataset) (~2,530 English patient Q&A rows) | Unknown (upstream [Therapist Q&A](https://www.kaggle.com/datasets/arnmaud/therapist-qa) also Unknown) | `Patient Question` → `text`; dominant/secondary labels → `distortions`; `No distortion` → `has_distortion=false`. Uses 10 labels (incl. Magnification); no gold rationales. |
| `cbt-cd` | [CBT-Bench](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) · [NAACL 2025](https://aclanthology.org/2025.naacl-long.196/) (146 English rows, 6 CBT experts) | CC BY-NC 4.0 | Join situation + thoughts → `text`; up to 3 labels (10-type set) → `has_distortion`/`distortions`. Hub repo includes other CBT-Bench tasks not used here; no gold rationales. |
| `thinking-traps` | [Cognitive-Reframing](https://github.com/behavioral-data/Cognitive-Reframing) · [ACL 2023](https://aclanthology.org/2023.acl-long.555/) · [`thinking_traps.jsonl`](https://raw.githubusercontent.com/behavioral-data/Cognitive-Reframing/main/data/thinking_traps.jsonl) (600 English rows, expert multi-label) | CC BY-NC-ND 4.0 (ND restricts sharing adapted copies) | Thought text → `text`; 13 thinking-trap labels → map to 11 codes. Separate 600-row reframing file is a different task; no gold rationales. |
| `patternreframe` | [ParlAI `reframe_thoughts`](https://github.com/facebookresearch/ParlAI/tree/main/projects/reframe_thoughts) · [ACL 2023](https://aclanthology.org/2023.acl-long.763/) (~9,688 crowdsourced English thoughts; Krippendorff's α 0.355) | Unspecified (ParlAI's MIT covers code, not dataset) | Thought text → `text`; 10 pattern labels → map to 11 codes. Persona-prompted practice items rather than spontaneous posts; no gold rationales. |
