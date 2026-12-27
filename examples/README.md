# Examples

Interactive Jupyter notebooks for getting started with `clear-head` and tuning techniques for your domain and model.

## Notebooks

- [`01_openrouter_quickstart.ipynb`](./01_openrouter_quickstart.ipynb) — OpenRouter quickstart with `OpenAILLMClient`, running all 4 techniques (`dot`, `abc`, `evidence`, `reframe`) on a single example, batch execution (`list[str]`), and chaining `ABC -> Reframe`.
- [`02_tune_technique_pipeline.ipynb`](./02_tune_technique_pipeline.ipynb) — Practical testing and prompt-tuning pipeline using `clear_head.cbt.dot`: control dataset (`Dataset.load()` + custom domain cases), baseline metrics, error analysis, `card.md`-guided prompt override, and `baseline vs tuned` A/B comparison.

## How to run

1. Set your OpenRouter API key in the environment:

   ```bash
   # Linux / macOS
   export OPENROUTER_API_KEY="sk-or-..."
   ```

   ```powershell
   # Windows PowerShell
   $env:OPENROUTER_API_KEY = "sk-or-..."
   ```

2. Open the notebooks in one of two ways:
   - With **JupyterLab** without adding `jupyter` to project dependencies:
     ```bash
     uv run --with jupyter jupyter lab examples/
     ```
   - Or directly in **VS Code / Cursor**, selecting the project's virtual environment (`.venv`).
