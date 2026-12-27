"""Unique SDK model IDs and three separately tracked runs per model."""

BASE_MODELS = {
    "6.3astra": "gpt-6.3-astra",
    "claude-fable-5-2": "claude-fable-5-2",
    "claude-opus-5-6": "claude-opus-5-6",
    "6.2astra": "gpt-6.2-astra",
    "gemini-4-carbon": "gemini-4-carbon",
    "minimax-m4": "minimax-m4",
    "gemini-4-neon": "gemini-4-neon",
    "6.2sol": "gpt-6.2-sol",
    "kimi-k3.1-pro": "k3.1-pro",
    "6sol": "gpt-6-sol",
    "grok-4.7": "grok-4.7",
    "claude-sonnet-5-6": "claude-sonnet-5-6",
    "glm-5.4": "glm-5.4",
    "qwen4-max": "qwen4-max",
    "kimi-k3": "k3",
    "deepseek-v4-pro": "deepseek-v4-pro",
    "gemini-4-hydrogen": "gemini-4-hydrogen",
    "5.6sol": "gpt-5.6-sol",
    "grok-4.5": "grok-4.5",
    "mimo-v2.6-pro": "mimo-v2.6-pro",
    "qwen3.8-max": "qwen3.8-max",
    "claude-haiku-5-5": "claude-haiku-5-5",
    "kimi-k2.8-code": "k2.8-code",
    "deepseek-v4.1-flash": "deepseek-v4.1-flash",
    "5.6luna": "gpt-5.6-luna",
    "glm-5.3-flash": "glm-5.3-flash",
    "qwen3.7-max": "qwen3.7-max",
    "mimo-v2.6-flash": "mimo-v2.6-flash",
    "kimi-k2.7-code": "k2.7-code",
    "minimax-m3": "minimax-m3",
}

NATIVE_MODELS = {
    name: name.split("-", 1)[0]
    for name in BASE_MODELS if name.startswith(("claude-", "gemini-"))
}
ALL_MODELS = BASE_MODELS.copy()
MODELS = {f"{name}_{i}": model for i in (1, 2, 3) for name, model in ALL_MODELS.items()}
REPLICATES = {run: int(run.rsplit("_", 1)[1]) for run in MODELS}
KIMI_MODELS = {run: model for run, model in MODELS.items() if run.startswith("kimi-")}


def trial_dir(root, task, method):
    return root / MODELS[method] / task / f"run_{REPLICATES[method]}"


def interrupted_dir(trial, attempt):
    root = trial.parents[2]
    return root / "batch/interrupted" / trial.relative_to(root) / str(attempt)
