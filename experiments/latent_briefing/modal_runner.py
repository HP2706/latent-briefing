"""Modal entrypoint for smoke and full LongBench runs."""

from datetime import datetime
from pathlib import Path
import json
import os
import re
import urllib.request

import modal

from latent_briefing.config import ExperimentConfig
from latent_briefing.demo import run_speed_benchmark, run_synthetic

APP_NAME = "latent-briefing"
VOLUME_NAME = "latent-briefing-results"
MOUNT_PATH = Path("/vol/latent-briefing")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch",
        "transformers>=4.44,<5",
        "datasets>=2.18,<5",
        "pandas",
        "numpy",
        "tqdm",
        "wandb",
        "chz",
        "accelerate",
    )
    .env({"PYTHONPATH": "/root/latent-briefing/src:/root/latent-briefing"})
    .add_local_dir("src", remote_path="/root/latent-briefing/src")
    .add_local_dir("experiments", remote_path="/root/latent-briefing/experiments")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
secrets = [modal.Secret.from_dotenv()]
app = modal.App(APP_NAME)


@app.function(image=image, volumes={str(MOUNT_PATH): volume}, secrets=secrets, timeout=60 * 60, gpu="A10G")
def smoke(threshold: float = 0.0) -> dict[str, float | str]:
    run_name = "smoke-" + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir = MOUNT_PATH / "results" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = run_synthetic(threshold=threshold)
    metrics.update(run_speed_benchmark(repeats=3))
    payload: dict[str, float | str] = {"run_name": run_name}
    payload.update(metrics)
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    volume.commit()
    return payload


@app.function(image=image, volumes={str(MOUNT_PATH): volume}, secrets=secrets, timeout=60 * 60 * 12, gpu="A100")
def longbench(config_payload: dict[str, object] | None = None) -> str:
    """Placeholder for the full RLM/LongBench run.

    The function writes a resolved config and fails early if required external
    secrets are absent. The heavy worker/orchestrator loop should be implemented
    on top of this entrypoint once credentials and a selected LongBench mirror are
    available.
    """
    config = ExperimentConfig()
    run_name = config.output.run_name + "-" + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir = MOUNT_PATH / "results" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    config.write_json(output_dir / "config.json")

    missing: list[str] = []
    if "OPENROUTER_API_KEY" not in os.environ:
        missing.append("OPENROUTER_API_KEY")
    if "WANDB_API_KEY" not in os.environ:
        missing.append("WANDB_API_KEY")
    if missing:
        (output_dir / "status.json").write_text(json.dumps({"status": "missing_secrets", "missing": missing}) + "\n")
        volume.commit()
        raise RuntimeError("missing required secrets: " + ", ".join(missing))

    (output_dir / "status.json").write_text(
        json.dumps({"status": "ready_for_full_runner", "config_payload": config_payload}, sort_keys=True) + "\n"
    )
    volume.commit()
    return str(output_dir)


def _choice_from_text(text: str) -> str:
    match = re.search(r"\b([ABCD])\b", text.upper())
    if match is not None:
        return match.group(1)
    return ""


def _longbench_prompt(row: dict[str, object], context: str) -> str:
    return (
        "Answer the multiple-choice question using only one letter: A, B, C, or D.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {row['question']}\n"
        f"A. {row['choice_A']}\n"
        f"B. {row['choice_B']}\n"
        f"C. {row['choice_C']}\n"
        f"D. {row['choice_D']}\n"
        "Answer:"
    )


def _openrouter_briefing(row: dict[str, object], context: str, model: str) -> str:
    api_key = os.environ["OPENROUTER_API_KEY"]
    prompt = (
        "You are the orchestrator in a recursive reading-comprehension system. "
        "Create a concise worker briefing for the worker model. Do not reveal chain-of-thought. "
        "Do not output a final answer line. Include only task-relevant facts, likely evidence locations, "
        "and what the worker should verify.\n\n"
        f"Question: {row['question']}\n"
        f"A. {row['choice_A']}\n"
        f"B. {row['choice_B']}\n"
        f"C. {row['choice_C']}\n"
        f"D. {row['choice_D']}\n\n"
        f"Document:\n{context}"
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 512,
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://latent-briefing.local",
            "X-Title": "latent-briefing-reproduction",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return str(payload["choices"][0]["message"]["content"]).strip()


@app.function(image=image, volumes={str(MOUNT_PATH): volume}, secrets=secrets, timeout=60 * 60, gpu="A10G")
def longbench_worker_smoke(max_context_chars: int = 12_000) -> dict[str, object]:
    from datasets import load_dataset
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from experiments.latent_briefing.longbench_runner import select_ramp_length_conditions

    config = ExperimentConfig()
    run_name = "worker-smoke-" + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir = MOUNT_PATH / "results" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(config.data.dataset_name, split="train")
    row = select_ramp_length_conditions([dict(item) for item in dataset], n_per_condition=1)[0]
    context = str(row["context"])[:max_context_chars]
    prompt = _longbench_prompt(row, context)

    token = os.environ.get("HF_WRITE_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(config.model.smoke_model, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        config.model.smoke_model,
        token=token,
        dtype=torch.bfloat16,
    ).to("cuda")
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to("cuda")
    input_tokens = int(inputs["input_ids"].shape[1])
    started = datetime.now()
    output_ids = model.generate(
        **inputs,
        max_new_tokens=8,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    elapsed = (datetime.now() - started).total_seconds()
    decoded = tokenizer.decode(output_ids[0, input_tokens:], skip_special_tokens=True).strip()
    prediction = _choice_from_text(decoded)
    answer = str(row["answer"]).strip().upper()
    result: dict[str, object] = {
        "run_name": run_name,
        "question_id": row["_id"],
        "condition": row["condition"],
        "model": config.model.smoke_model,
        "input_tokens": input_tokens,
        "generated_text": decoded,
        "prediction": prediction,
        "answer": answer,
        "correct": prediction == answer,
        "wall_time_seconds": elapsed,
    }
    (output_dir / "worker_smoke.jsonl").write_text(json.dumps(result, sort_keys=True) + "\n")
    volume.commit()
    return result


@app.function(
    image=image,
    volumes={str(MOUNT_PATH): volume},
    secrets=secrets,
    timeout=60 * 60 * 12,
    gpu="A100-80GB",
)
def longbench_worker_eval(
    max_questions: int = 126,
    max_input_tokens: int = 32_768,
    model_name: str = "Qwen/Qwen3-14B",
    run_name: str = "",
) -> dict[str, object]:
    from datasets import load_dataset
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from experiments.latent_briefing.longbench_runner import select_ramp_length_conditions

    resolved_run_name = run_name if run_name else "worker-eval-" + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir = MOUNT_PATH / "results" / resolved_run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "worker_eval.jsonl"
    status_path = output_dir / "status.json"

    completed_ids: set[str] = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                completed_ids.add(str(json.loads(line)["question_id"]))

    config = ExperimentConfig()
    config.write_json(output_dir / "config.json")
    dataset = load_dataset(config.data.dataset_name, split="train")
    selected = select_ramp_length_conditions([dict(item) for item in dataset], n_per_condition=42)[:max_questions]

    token = os.environ.get("HF_WRITE_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=token,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    correct = 0
    total = 0
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                payload = json.loads(line)
                total += 1
                correct += int(bool(payload["correct"]))

    with results_path.open("a") as handle:
        for index, row in enumerate(selected):
            question_id = str(row["_id"])
            if question_id in completed_ids:
                continue

            context = str(row["context"])
            prompt = _longbench_prompt(row, context)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens).to(model.device)
            input_tokens = int(inputs["input_ids"].shape[1])
            started = datetime.now()
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            elapsed = (datetime.now() - started).total_seconds()
            decoded = tokenizer.decode(output_ids[0, input_tokens:], skip_special_tokens=True).strip()
            prediction = _choice_from_text(decoded)
            answer = str(row["answer"]).strip().upper()
            is_correct = prediction == answer
            result: dict[str, object] = {
                "index": index,
                "question_id": question_id,
                "condition": row["condition"],
                "difficulty": row["difficulty"],
                "length": row["length"],
                "model": model_name,
                "max_input_tokens": max_input_tokens,
                "input_tokens": input_tokens,
                "generated_text": decoded,
                "prediction": prediction,
                "answer": answer,
                "correct": is_correct,
                "wall_time_seconds": elapsed,
            }
            handle.write(json.dumps(result, sort_keys=True) + "\n")
            handle.flush()
            total += 1
            correct += int(is_correct)
            status = {
                "run_name": resolved_run_name,
                "status": "running",
                "completed": total,
                "target": len(selected),
                "accuracy": correct / total,
            }
            status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
            if total % 5 == 0:
                volume.commit()

    final_status: dict[str, object] = {
        "run_name": resolved_run_name,
        "status": "complete",
        "completed": total,
        "target": len(selected),
        "accuracy": correct / total if total else 0.0,
        "results_path": str(results_path),
    }
    status_path.write_text(json.dumps(final_status, indent=2, sort_keys=True) + "\n")
    volume.commit()
    return final_status


def _slice_past_key_values(past_key_values: object, positions: object) -> object:
    import torch
    from transformers.cache_utils import DynamicCache

    position_tensor = positions
    if isinstance(past_key_values, tuple):
        sliced_layers = []
        for key_states, value_states in past_key_values:
            sliced_layers.append(
                (
                    key_states.index_select(2, position_tensor).contiguous(),
                    value_states.index_select(2, position_tensor).contiguous(),
                )
            )
        return tuple(sliced_layers)

    if not hasattr(past_key_values, "key_cache") or not hasattr(past_key_values, "value_cache"):
        if hasattr(past_key_values, "layers"):
            compact = DynamicCache()
            for layer_index, layer in enumerate(past_key_values.layers):
                compact.update(
                    layer.keys.index_select(2, position_tensor).contiguous(),
                    layer.values.index_select(2, position_tensor).contiguous(),
                    layer_index,
                )
            return compact
        raise TypeError(f"unsupported cache type: {type(past_key_values)}")

    compact = DynamicCache()
    key_cache = past_key_values.key_cache
    value_cache = past_key_values.value_cache
    for layer_index, key_states in enumerate(key_cache):
        value_states = value_cache[layer_index]
        compact.update(
            key_states.index_select(2, position_tensor).contiguous(),
            value_states.index_select(2, position_tensor).contiguous(),
            layer_index,
        )
    return compact


def _mad_positions(scores: object, threshold: float, min_keep: int) -> object:
    import torch

    score_tensor = scores.float()
    median = torch.median(score_tensor)
    mad = torch.median(torch.abs(score_tensor - median))
    mask = score_tensor > median + threshold * mad
    if int(mask.sum().item()) < min_keep:
        keep = min(min_keep, int(score_tensor.shape[0]))
        top_indices = torch.topk(score_tensor, k=keep).indices
        mask = torch.zeros_like(score_tensor, dtype=torch.bool)
        mask[top_indices] = True
    return torch.nonzero(mask, as_tuple=False).flatten().sort().values


def _task_query_prompt(row: dict[str, object]) -> str:
    return (
        f"Question: {row['question']}\n"
        f"A. {row['choice_A']}\n"
        f"B. {row['choice_B']}\n"
        f"C. {row['choice_C']}\n"
        f"D. {row['choice_D']}\n"
        "Answer:"
    )


def _score_trajectory_positions(model: object, tokenizer: object, trajectory_text: str, task_text: str) -> object:
    import torch

    device = model.device
    captured: dict[str, object] = {}

    def save_query(_module: object, _inputs: tuple[object, ...], output: object) -> None:
        captured["query"] = output.detach()

    def save_key(_module: object, _inputs: tuple[object, ...], output: object) -> None:
        captured["key"] = output.detach()

    attention = model.model.layers[-1].self_attn
    query_handle = attention.q_proj.register_forward_hook(save_query)
    key_handle = attention.k_proj.register_forward_hook(save_key)

    trajectory_inputs = tokenizer(trajectory_text, return_tensors="pt", add_special_tokens=False).to(device)
    task_inputs = tokenizer(task_text, return_tensors="pt", add_special_tokens=False).to(device)
    combined_input_ids = torch.cat([trajectory_inputs["input_ids"], task_inputs["input_ids"]], dim=1)
    combined_attention_mask = torch.ones_like(combined_input_ids, device=device)
    with torch.inference_mode():
        model(input_ids=combined_input_ids, attention_mask=combined_attention_mask, use_cache=False)

    query_handle.remove()
    key_handle.remove()

    query_projection = captured["query"].float()
    key_projection = captured["key"].float()
    trajectory_tokens = int(trajectory_inputs["input_ids"].shape[1])
    task_tokens = int(task_inputs["input_ids"].shape[1])
    num_query_heads = int(model.config.num_attention_heads)
    num_key_value_heads = int(model.config.num_key_value_heads)
    head_dim = int(query_projection.shape[-1] // num_query_heads)
    group_size = num_query_heads // num_key_value_heads

    query = query_projection.reshape(1, trajectory_tokens + task_tokens, num_query_heads, head_dim)
    query = query[:, trajectory_tokens:, :, :].reshape(1, task_tokens, num_key_value_heads, group_size, head_dim)
    query = query.mean(dim=3)[0].transpose(0, 1)
    key = key_projection.reshape(1, trajectory_tokens + task_tokens, num_key_value_heads, head_dim)
    key = key[:, :trajectory_tokens, :, :][0].transpose(0, 1)
    logits = torch.einsum("hqd,hkd->hqk", query, key) / (head_dim**0.5)
    attention_scores = torch.softmax(logits, dim=-1)
    return torch.sqrt(torch.mean(attention_scores.square(), dim=1)).mean(dim=0)


@app.function(
    image=image,
    volumes={str(MOUNT_PATH): volume},
    secrets=secrets,
    timeout=60 * 60 * 12,
    gpu="A100-80GB",
)
def latent_briefing_eval(
    max_questions: int = 25,
    max_input_tokens: int = 32_768,
    max_orchestrator_chars: int = 80_000,
    threshold: float = 0.0,
    model_name: str = "Qwen/Qwen3-14B",
    orchestrator_model: str = "anthropic/claude-sonnet-4.5",
    run_name: str = "",
) -> dict[str, object]:
    from datasets import load_dataset
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from experiments.latent_briefing.longbench_runner import select_ramp_length_conditions

    resolved_run_name = run_name if run_name else "latent-briefing-" + datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir = MOUNT_PATH / "results" / resolved_run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "latent_briefing_eval.jsonl"
    status_path = output_dir / "status.json"

    completed_ids: set[str] = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                completed_ids.add(str(json.loads(line)["question_id"]))

    config = ExperimentConfig()
    config.write_json(output_dir / "config.json")
    dataset = load_dataset(config.data.dataset_name, split="train")
    selected = select_ramp_length_conditions([dict(item) for item in dataset], n_per_condition=42)[:max_questions]

    token = os.environ.get("HF_WRITE_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=token,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    correct = 0
    total = 0
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                payload = json.loads(line)
                total += 1
                correct += int(bool(payload["correct"]))

    with results_path.open("a") as handle:
        for index, row in enumerate(selected):
            question_id = str(row["_id"])
            if question_id in completed_ids:
                continue

            context = str(row["context"])
            orchestrator_context = context[:max_orchestrator_chars]
            briefing_started = datetime.now()
            briefing = _openrouter_briefing(row, orchestrator_context, model=orchestrator_model)
            orchestrator_seconds = (datetime.now() - briefing_started).total_seconds()

            task_prompt = _longbench_prompt(row, context)
            trajectory_text = "Orchestrator briefing for the worker:\n" + briefing
            trajectory_inputs = tokenizer(
                trajectory_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens // 4,
            ).to(model.device)
            task_inputs = tokenizer(
                task_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            ).to(model.device)

            attention_started = datetime.now()
            trajectory_tokens = int(trajectory_inputs["input_ids"].shape[1])
            global_scores = _score_trajectory_positions(model, tokenizer, trajectory_text, _task_query_prompt(row))
            keep_positions = _mad_positions(global_scores, threshold=threshold, min_keep=8).to(model.device)
            attention_seconds = (datetime.now() - attention_started).total_seconds()

            cache_started = datetime.now()
            with torch.inference_mode():
                trajectory_outputs = model(**trajectory_inputs, use_cache=True)
            compact_cache = _slice_past_key_values(trajectory_outputs.past_key_values, keep_positions)
            kept_tokens = int(keep_positions.shape[0])
            cache_seconds = (datetime.now() - cache_started).total_seconds()

            generation_started = datetime.now()
            combined_mask = torch.ones(
                (1, kept_tokens + int(task_inputs["input_ids"].shape[1])),
                dtype=task_inputs["attention_mask"].dtype,
                device=model.device,
            )
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids=task_inputs["input_ids"],
                    attention_mask=combined_mask,
                    past_key_values=compact_cache,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generation_seconds = (datetime.now() - generation_started).total_seconds()
            prompt_tokens = int(task_inputs["input_ids"].shape[1])
            decoded = tokenizer.decode(output_ids[0, prompt_tokens:], skip_special_tokens=True).strip()
            prediction = _choice_from_text(decoded)
            answer = str(row["answer"]).strip().upper()
            is_correct = prediction == answer
            result: dict[str, object] = {
                "index": index,
                "question_id": question_id,
                "condition": row["condition"],
                "difficulty": row["difficulty"],
                "length": row["length"],
                "model": model_name,
                "orchestrator_model": orchestrator_model,
                "threshold": threshold,
                "task_input_tokens": prompt_tokens,
                "trajectory_tokens": trajectory_tokens,
                "kept_trajectory_tokens": kept_tokens,
                "trajectory_compaction_ratio": kept_tokens / trajectory_tokens,
                "generated_text": decoded,
                "prediction": prediction,
                "answer": answer,
                "correct": is_correct,
                "orchestrator_seconds": orchestrator_seconds,
                "attention_scoring_seconds": attention_seconds,
                "cache_prefill_seconds": cache_seconds,
                "generation_seconds": generation_seconds,
            }
            handle.write(json.dumps(result, sort_keys=True) + "\n")
            handle.flush()
            total += 1
            correct += int(is_correct)
            status = {
                "run_name": resolved_run_name,
                "status": "running",
                "completed": total,
                "target": len(selected),
                "accuracy": correct / total,
                "mean_compaction_ratio": None,
            }
            status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
            volume.commit()

    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    final_status: dict[str, object] = {
        "run_name": resolved_run_name,
        "status": "complete",
        "completed": len(rows),
        "target": len(selected),
        "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows) if rows else 0.0,
        "mean_compaction_ratio": (
            sum(float(row["trajectory_compaction_ratio"]) for row in rows) / len(rows) if rows else 0.0
        ),
        "results_path": str(results_path),
    }
    status_path.write_text(json.dumps(final_status, indent=2, sort_keys=True) + "\n")
    volume.commit()
    return final_status


@app.local_entrypoint()
def main(
    threshold: float = 0.0,
    mode: str = "smoke",
    max_questions: int = 126,
    max_input_tokens: int = 32_768,
    model_name: str = "Qwen/Qwen3-14B",
    run_name: str = "",
    orchestrator_model: str = "anthropic/claude-sonnet-4.5",
) -> None:
    if mode == "smoke":
        print(json.dumps(smoke.remote(threshold), indent=2, sort_keys=True))
        return
    if mode == "longbench":
        print(longbench.remote())
        return
    if mode == "worker-smoke":
        print(json.dumps(longbench_worker_smoke.remote(), indent=2, sort_keys=True))
        return
    if mode == "worker-eval":
        result = longbench_worker_eval.remote(
            max_questions=max_questions,
            max_input_tokens=max_input_tokens,
            model_name=model_name,
            run_name=run_name,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if mode == "latent-briefing":
        result = latent_briefing_eval.remote(
            max_questions=max_questions,
            max_input_tokens=max_input_tokens,
            threshold=threshold,
            model_name=model_name,
            orchestrator_model=orchestrator_model,
            run_name=run_name,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    raise ValueError(f"unknown mode: {mode}")
