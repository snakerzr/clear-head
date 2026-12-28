---
name: Cognitive Reframing
school: CBT
task: generation
source_evidence: Peer-reviewed AI/NLP adaptation
status: Draft
schema: ReframeData
language: en
---

# Cognitive Reframing

Takes a short user text and returns `ReframeData`: the extracted observable `situation`, the negative automatic `thought`, and one first-person `reframe` offering a more hopeful, realistic alternative perspective on the same situation.
Not a diagnosis, therapy session, advice engine, or safety/crisis assessment.

## Evidence & adaptation

- **Clinical source:** Aaron T. Beck (1976), *Cognitive Therapy and the Emotional Disorders*; David D. Burns (1980), *Feeling Good: The New Mood Therapy*. Cognitive reframing replaces an entrenched negative thought with a more hopeful alternative perspective on the same situation. Psychotherapy literature highlights three desirable outcomes for an effective reframe: it should be **relatable**, **helpful** in overcoming the negative thought, and **memorable** when a similar pattern returns.
- **NLP / LLM transfer:** Ashish Sharma, Kevin Rushton, Inna W. Lin, David Wadden, Khendra G. Lucas, Adam S. Miner, Theresa Nguyen, & Tim Althoff (ACL 2023, Outstanding Paper), *Cognitive Reframing of Negative Thoughts through Human-Language Model Interaction* ([ACL Anthology](https://aclanthology.org/2023.acl-long.555/), [arXiv](https://arxiv.org/abs/2305.02466), [GitHub](https://github.com/behavioral-data/Cognitive-Reframing)).
  - Defined 7 linguistic attributes of reframed thoughts (**Addressing Thinking Traps**, **Rationality**, **Positivity**, **Empathy**, **Actionability**, **Specificity**, **Readability**) and validated automated attribute metrics against mental health practitioners' judgments (Pearson *r* from 0.331 for readability to 0.680 for addressing thinking traps).
  - Collected 600 expert reframes (300 curated situation/thought pairs from Thought Records and Mental Health America × 2 expert reframes each, with thinking-trap labels and pairwise attribute comparisons).
  - Built retrieval-enhanced in-context learning (`k = 5`, ranking examples by `cosine_sim(situation) * cosine_sim(thought)` with RoBERTa embeddings in §5.2 and `all-MiniLM-L6-v2` in `src/reframing.py`) plus pairwise attribute control (§5.3). In automatic (BLEU, ROUGE, BERTScore) and practitioner evaluation (relatability, helpfulness), retrieval-enhanced ICL outperformed baselines, while the Positive Reframing baseline scored lowest on helpfulness.
  - Deployed a month-long IRB-approved randomized field study on Mental Health America (*N* = 2,067): participants significantly preferred **highly empathic** and **highly specific** reframes, preferred **overly positive** reframes less, rated **more rational** reframes as more relatable, **addressing thinking traps / higher actionability / higher specificity** as more helpful, and **higher actionability / higher specificity** as more memorable.
- **Evidence limits:**
  - *No score transfer:* Paper automatic scores, practitioner ratings, and MHA field-study effects apply to the authors' GPT-3 retrieval/attribute-control pipeline and study interface — they are not scores for this package.
  - *Clinical outcomes not measured:* Sharma et al. (§11) explicitly note that their study did not evaluate short-term or long-term clinical outcomes and ran on one English platform (MHA).
  - *Flagged-reframe errors:* In the MHA deployment (Appendix C), 32 of 5,760 suggestions (0.56%) were flagged — mostly for being generic (59%), making incorrect assumptions about the situation (16%), or not being relatable (25%).
- **Reproduced closely:**
  - Problem formulation `(S, T) -> R` with one primary first-person reframed thought aimed at relatability, helpfulness, and memorability (§2).
  - All 7 linguistic attributes with definitions and contrast examples from §3, plus §7 priorities (high empathy and specificity, balanced positivity, rejecting toxic positivity and generic mantras) in `prompt.toml`.
  - Retrieval-enhanced in-context learning with `top_k = 5` and multiplicative similarity `cosine_sim(situation) * cosine_sim(thought)` (§5.2), with runtime loading of the paper's 600-row dataset via `Dataset.load("cognitive-reframing")`.
- **Adapted / not reproduced here:**
  - *Single-string input:* Because `BaseTechnique` accepts a single `str`, `situation` and `thought` are extracted in the same structured call without inventing missing facts (`null` when absent). If you only need thought-record extraction (including `emotion`) without generating a reframe, use [`clear_head.cbt.abc`](../abc/card.md). On unlabeled free text, retrieval matches both `situation` and `thought` factors against the full input string; formatted `Situation: ...\nThought: ...` inputs are split before retrieval.
  - *Default retriever & corpus:* To keep `clear-head` lightweight (no `torch`/`sentence-transformers` dependency) and avoid hidden network calls or redistributing CC BY-NC-ND 4.0 data, the default `Technique(llm)` retrieves from `synthetic_cases.jsonl` using pure-Python TF-IDF cosine similarity. For closer parity with §5.2, pass `examples=Dataset.load("cognitive-reframing")` and a dense `embedder` (e.g., RoBERTa or OpenAI embeddings).
  - *Attribute control & multi-option choice:* The paper's 7 automated attribute classifiers (§5.1), pairwise high/low attribute rewriting (§5.3), and 3-option user selection UI (§7) are not built into this atomic call; each call returns one `ReframeData`.

> Strong clinical or NLP literature does not make this LLM implementation clinically valid.

## Failure modes & prompt overrides

- **Typical model errors:** Falling back to overly positive or toxic-positivity slogans; producing generic mantras disconnected from the situation; inventing unstated details about the user's situation (or copying facts from retrieved examples); writing second-person advice or coaching instead of a first-person reframe; arguing with or invalidating realistic grief or grounded distress.
- **Safety boundary:** Do not show outputs to end users without an external crisis/safety layer (suicidal ideation, self-harm, acute danger). Sharma et al. (§10) explicitly filtered self-harm phrases and provided crisis resources (988, Crisis Text Line). Present outputs as LLM draft perspectives, not therapy or clinical assessments.
- **Overriding `prompt.toml`:**
  - *Safer to change:* tone nuance, domain-appropriate examples, wording of `system_prompt`, wording of `[schema_description]`.
  - *Risky to change:* task definition, field meaning in either `system_prompt` or `[schema_description]`, the 7 attribute definitions, the anti-toxic-positivity guidance from §7, first-person voice, null-handling when `situation` or `thought` is missing, and the rule against copying facts from retrieved examples.

## Evaluation & datasets

- **Synthetic smoke set:** `synthetic_cases.jsonl` (10 English cases: canonical hackathon loss, thinking-trap cases, a rejection case where overly positive reframing would be harmful, realistic grief without invalidation, a thought-only case with `situation: null`, and a factual-only case with `thought: null` and `reframe: null`).
- **Live evals:** Not benchmarked on a live model yet. Planned checks: schema parse rate, null-handling when `situation` or `thought` is missing, human review against the 7 Sharma et al. attributes (especially empathy, specificity, and absence of excessive positivity), and safety checks on grief and unstated-fact leakage from retrieved examples.

### External datasets

| `Dataset.load` name | Source & size | License | Mapping & gaps |
| --- | --- | --- | --- |
| `cognitive-reframing` | [Sharma et al., ACL 2023](https://aclanthology.org/2023.acl-long.555/) · [GitHub `data/reframing_dataset.csv`](https://github.com/behavioral-data/Cognitive-Reframing/blob/main/data/reframing_dataset.csv) (600 English rows: 300 situation/thought pairs × 2 expert reframes) | **CC BY-NC-ND 4.0** (NonCommercial; **NoDerivatives** restricts sharing adapted or derived copies — downloaded at runtime only, never committed here) | `situation` → `situation`, `thought` → `thought`, `reframe` → `reframe`, formatted `Situation: ...\nThought: ...` → `text`. Drops `thinking_traps_addressed` from the flat `Case` schema. Separate `data/thinking_traps.jsonl` is a distortion-classification dataset (mapped in `dot/card.md`) and is not used as gold for reframe generation. |
