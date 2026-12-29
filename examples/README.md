# Examples

These notebooks demonstrate the public API. They call live models and keep draft outputs, not clinical assessments.

1. [`01_basics.ipynb`](01_basics.ipynb) — call the four techniques, batch input, and missing fields.
2. [`02_adapt_thought_record.ipynb`](02_adapt_thought_record.ipynb) — adapt Thought Record to engineers' work notes, then compare invented and dropped fields before and after.
3. [`03_build_an_app_flow.ipynb`](03_build_an_app_flow.ipynb) — safety gate before the model, an application pipeline, and LLM errors on a stub client.

Set `OPENAI_API_KEY`. The model name in the notebooks is an example. Other providers are in [`docs/integrating.md`](https://github.com/snakerzr/clear-head/blob/main/docs/integrating.md).


Clear Head is not a medical device. Add your own crisis and safety screening before showing outputs to end users.
