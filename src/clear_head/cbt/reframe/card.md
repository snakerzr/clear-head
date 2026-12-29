---
name: Cognitive Reframing
school: CBT
task: generation
source_evidence: Peer-reviewed AI/NLP adaptation
status: Draft
schema: ReframeResult
language: en
---

# Cognitive Reframing

Takes a short user text and returns `ReframeResult`: the extracted observable `situation`, the negative automatic `thought`, and one `reframe` offering a more hopeful, realistic alternative perspective on the same situation.
Not a diagnosis, therapy session, advice engine, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Aaron T. Beck, A. John Rush, Brian F. Shaw, Gary Emery, Robert J. DeRubeis, & Steven D. Hollon (2024), *Cognitive Therapy of Depression* (2nd ed.) — substitute a more accurate reappraisal for a biased automatic thought. David D. Burns (1980), *Feeling Good: The New Mood Therapy* — write a rational response that is realistic and convincing, not forced positivity. Dennis Greenberger & Christine A. Padesky (2016), *Mind Over Mood* (2nd ed.) — Thought Record column 6: an alternative or balanced thought based on the evidence, which the person can believe.
- **NLP / LLM transfer:** Ashish Sharma, Kevin Rushton, Inna W. Lin, David Wadden, Khendra G. Lucas, Adam S. Miner, Theresa Nguyen, & Tim Althoff (ACL 2023, Outstanding Paper), *Cognitive Reframing of Negative Thoughts through Human-Language Model Interaction* ([ACL Anthology](https://aclanthology.org/2023.acl-long.555/), [arXiv](https://arxiv.org/abs/2305.02466), [GitHub](https://github.com/behavioral-data/Cognitive-Reframing)). Sharma et al. treat a successful reframe as relatable, helpful, and memorable; those are the paper's evaluation criteria.
  - Defined 7 linguistic attributes of reframed thoughts (**Addressing Thinking Traps**, **Rationality**, **Positivity**, **Empathy**, **Actionability**, **Specificity**, **Readability**) and validated automated attribute metrics against mental health practitioners' judgments (Pearson *r* from 0.331 for readability to 0.680 for addressing thinking traps).
  - Collected 600 expert reframes (300 curated situation/thought pairs from Thought Records and Mental Health America × 2 expert reframes each, with thinking-trap labels and pairwise attribute comparisons).
  - Built retrieval-enhanced in-context learning (`k = 5`, ranking examples by `cosine_sim(situation) * cosine_sim(thought)` with RoBERTa embeddings in §5.2). The authors' GitHub demo [`src/reframing.py`](https://github.com/behavioral-data/Cognitive-Reframing/blob/main/src/reframing.py) instead uses `all-MiniLM-L6-v2`, concatenates situation and thought, and ranks by `dot_score`. Also built pairwise attribute control (§5.3). In automatic (BLEU, ROUGE, BERTScore) and practitioner evaluation (relatability, helpfulness), retrieval-enhanced ICL outperformed baselines, while the Positive Reframing baseline scored lowest on helpfulness.
  - Deployed a month-long IRB-approved randomized field study on Mental Health America (*N* = 2,067): participants significantly preferred **highly empathic** and **highly specific** reframes, preferred **overly positive** reframes less, rated **more rational** reframes as more relatable, **addressing thinking traps / higher actionability / higher specificity** as more helpful, and **higher actionability / higher specificity** as more memorable.
- **Evidence limits:**
  - *No score transfer:* Paper automatic scores, practitioner ratings, and MHA field-study effects apply to the authors' GPT-3 retrieval/attribute-control pipeline and study interface — they are not scores for this package.
  - *Clinical outcomes not measured:* Sharma et al. (§11) explicitly note that their study did not evaluate short-term or long-term clinical outcomes and ran on one English platform (MHA).
  - *Flagged-reframe errors:* In the MHA deployment (Appendix C), 32 of 5,760 suggestions (0.56%) were flagged — mostly for being generic (59%), making incorrect assumptions about the situation (16%), or not being relatable (25%).
- **Reproduced closely:**
  - Problem formulation `(S, T) -> R` with one reframed thought aimed at relatability, helpfulness, and memorability (§2).
  - All 7 linguistic attributes with definitions from §3, plus §7 priorities (high empathy and specificity, balanced positivity, rejecting toxic positivity and generic mantras) in `prompt.toml`. Contrast examples in `prompt.toml` follow the arXiv hackathon illustration, not the ACL paper-rejection example.
  - Retrieval-enhanced in-context learning with `top_k = 5`, separate situation and thought scores multiplied together (§5.2), and runtime download of the paper's 600-row dataset via `Dataset.load("cognitive-reframing")`.
- **Adapted / not reproduced here:**
  - *Single-string input:* Because `BaseTechnique` accepts a single `str`, `situation` and `thought` are extracted in the same structured call without inventing missing facts (`null` when absent). If you only need thought-record extraction (including `emotion`) without generating a reframe, use [`clear_head.cbt.thought_record`](../thought_record/card.md). If the input is formatted as `Situation: ...` then `Thought: ...` on the next line, retrieval splits those two parts; otherwise the full text is used for both. The model still reads the original user text.
  - *Default retriever & corpus:* To keep `clear-head` lightweight (no `torch`/`sentence-transformers` dependency) and avoid redistributing CC BY-NC-ND 4.0 data, the default `Technique(llm)` uses `DefaultRetriever`: it downloads the paper's 600 expert reframes at runtime and ranks them by summed per-word Jaccard scores. Retrieval is over all 600 rows, so the same situation/thought pair can appear twice with two different reframes. The paper ranked examples by `cosine_sim(situation) * cosine_sim(thought)` with RoBERTa embeddings. To search another set of `Case` rows, pass `DefaultRetriever(examples=...)` as `retriever=` to `Technique`. Pass `retriever=` to inject another retriever: a function that takes the user text and returns `Case` examples.
  - *Attribute control & multi-option choice:* The paper's 7 automated attribute classifiers (§5.1), pairwise high/low attribute rewriting (§5.3), and §7 choice among several reframes that vary one attribute are not built into this atomic call; each call returns one `ReframeResult`.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Falling back to overly positive or toxic-positivity slogans; producing generic mantras disconnected from the situation; inventing unstated details about the user's situation (or copying facts from retrieved examples); writing second-person advice or coaching; arguing with or invalidating realistic grief or grounded distress.
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (suicidal ideation, self-harm, acute danger). Sharma et al. (§10) explicitly filtered self-harm phrases and provided crisis resources (988, Crisis Text Line). Present outputs as LLM draft perspectives, not therapy or clinical assessments.
- **Overriding `prompt.toml` (maintainer guidance, not clinician):**
  - *Safer to change:* tone nuance, domain-appropriate examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, the 7 attribute definitions, the anti-toxic-positivity guidance from §7, null-handling when `situation` or `thought` is missing, the rule against copying facts from retrieved examples, and the rule against invalidating realistic grief or grounded distress.

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 English cases: canonical hackathon loss, thinking-trap cases, a rejection case where overly positive reframing would be harmful, realistic grief without invalidation, a thought-only case with `situation: null`, and a factual-only case with `thought: null` and `reframe: null`).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, null-handling when `situation` or `thought` is missing, human review against the 7 Sharma et al. attributes (especially empathy, specificity, and absence of excessive positivity), and safety checks on grief and unstated-fact leakage from retrieved examples.

### External datasets

`cognitive-reframing` labels expert reframes for a situation and thought. `Dataset.load("cognitive-reframing")` downloads the CSV at runtime. Follow the dataset license.

- **`cognitive-reframing`:** [Sharma et al., ACL 2023](https://aclanthology.org/2023.acl-long.555/) · [GitHub `data/reframing_dataset.csv`](https://github.com/behavioral-data/Cognitive-Reframing/blob/main/data/reframing_dataset.csv). 600 English rows: 300 situation/thought pairs × 2 expert reframes. License CC BY-NC-ND 4.0 (NonCommercial; NoDerivatives restricts sharing adapted or derived copies; never committed here). `situation` → `situation`, `thought` → `thought`, `reframe` → `reframe`, formatted `Situation: ...\nThought: ...` → `text`. Drops `thinking_traps_addressed` from the flat `Case` schema. Separate `data/thinking_traps.jsonl` is a distortion-classification dataset (mapped in `dot/card.md`) and is not used as gold for reframe generation.
- The §7 field-study texts from 2,067 MHA visitors are not released and have no expert reframes.
