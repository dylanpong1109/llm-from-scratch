#!/usr/bin/env python3
"""
Score fine-tuned model responses using an LLM judge via vLLM API (OpenAI-compatible).
"""
import argparse
import json
import time
from pathlib import Path

from fine_tune_instruction_dataset.dataset import format_input
from openai import OpenAI

DEFAULT_BASE_URL = "http://127.0.0.1:12434/v1"
DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B"
DEFAULT_INPUT = (
    Path(__file__).resolve().parent
    / "fine_tune_instruction_dataset"
    / "instruction-data-with-response.json"
)


def run_evaluation(
    entry: dict,
    client: OpenAI,
    model: str,
    max_tokens: int = 4096,
) -> tuple[str, float, int, float]:
    """Score a single model response and return raw judge text + timing/token metrics."""
    prompt = (
        f"Given the input `{format_input(entry)}` and correct output `{entry['output']}`, "
        f"score the model response `{entry['model_response']}` on a scale from 0 to 100, "
        f"where 100 is the best score. Respond with the integer number only."
    )
    try:
        start_time = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.1,
            top_p=0.95,
            extra_body={
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        elapsed_seconds = time.perf_counter() - start_time
        if not response.choices:
            return "", elapsed_seconds, 0, 0.0

        usage = getattr(response, "usage", None)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        tokens_per_second = (
            completion_tokens / elapsed_seconds if elapsed_seconds > 0 else 0.0
        )
        content = response.choices[0].message.content or ""
        return content.strip(), elapsed_seconds, completion_tokens, tokens_per_second
    except Exception as e:
        print(f"Error scoring entry: {e}")
        return "", 0.0, 0, 0.0


def average_score(scores: list[int]) -> float:
    return sum(scores) / len(scores) if scores else 0.0


def parse_score(judge_response: str) -> int | None:
    """Extract integer score from judge response."""
    if not judge_response:
        return None
    try:
        return int(judge_response.strip())
    except ValueError:
        digits = "".join(c for c in judge_response if c.isdigit())
        if digits:
            return int(digits)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Score instruction-tuned model responses via vLLM API."
    )
    parser.add_argument(
        "-i",
        "--input",
        default=str(DEFAULT_INPUT),
        help="Input JSON with output and model_response fields",
    )
    parser.add_argument("-o", "--output", default="output", help="Output directory")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="vLLM API base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID for vLLM")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(input_path, encoding="utf-8") as f:
        entries = json.load(f)

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    print(f"Model: {args.model} @ {args.base_url}")
    print(f"Scoring {len(entries)} entries from {input_path}")

    all_results = []
    scores = []
    total_inference_seconds = 0.0
    total_completion_tokens = 0

    for idx, entry in enumerate(entries):
        if not entry.get("model_response"):
            score = 0
            judge_response = ""
            elapsed_seconds = 0.0
            completion_tokens = 0
            tokens_per_second = 0.0
        else:
            judge_response, elapsed_seconds, completion_tokens, tokens_per_second = (
                run_evaluation(entry, client, args.model, max_tokens=args.max_tokens)
            )
            parsed = parse_score(judge_response)
            score = parsed if parsed is not None else 0
            if parsed is None and judge_response:
                print(f"Entry {idx}: could not parse score from: {judge_response!r}")

        total_inference_seconds += elapsed_seconds
        total_completion_tokens += completion_tokens
        scores.append(score)

        print(
            f"Entry {idx} metrics: "
            f"score={score}, "
            f"inference_time={elapsed_seconds:.2f}s, "
            f"completion_tokens={completion_tokens}, "
            f"tokens_per_second={tokens_per_second:.2f}"
        )

        entry_output = output_path / f"entry_{idx}"
        entry_output.mkdir(parents=True, exist_ok=True)
        (entry_output / "result.txt").write_text(
            f"instruction: {entry.get('instruction', '')}\n"
            f"input: {entry.get('input', '')}\n"
            f"expected_output: {entry.get('output', '')}\n"
            f"model_response: {entry.get('model_response', '')}\n"
            f"judge_response: {judge_response}\n",
            encoding="utf-8",
        )
        (entry_output / "score.txt").write_text(str(score), encoding="utf-8")

        all_results.append({
            **entry,
            "score": score,
            "judge_response": judge_response,
        })

    results_json_path = output_path / f"{input_path.stem}_evaluation.json"
    results_json_path.write_text(
        json.dumps(all_results, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    summary_path = output_path / "summary.txt"
    avg_score = average_score(scores)
    avg_tokens_per_second = (
        total_completion_tokens / total_inference_seconds
        if total_inference_seconds > 0
        else 0.0
    )
    summary_text = (
        f"entries={len(entries)}\n"
        f"scores={scores}\n"
        f"average_score={avg_score:.2f}\n"
        f"total_inference_time={total_inference_seconds:.2f}s\n"
        f"total_completion_tokens={total_completion_tokens}\n"
        f"avg_tokens_per_second={avg_tokens_per_second:.2f}\n"
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    full_results_path = output_path / f"{input_path.stem}_full_results.txt"
    full_results_path.write_text(
        "\n\n".join(
            f"--- Entry {i} (score={s}) ---\n"
            f"model_response: {r.get('model_response', '')}\n"
            f"judge_response: {r.get('judge_response', '')}\n"
            for i, (s, r) in enumerate(zip(scores, all_results))
        ),
        encoding="utf-8",
    )

    print(f"Done. Saved per-entry results to {output_path}/entry_*")
    print(f"Saved evaluation JSON to {results_json_path}")
    print(f"Saved summary to {summary_path}")
    print(f"\nAverage score: {avg_score:.2f} ({len(scores)} entries)")
    print(
        "Overall metrics: "
        f"inference_time={total_inference_seconds:.2f}s, "
        f"completion_tokens={total_completion_tokens}, "
        f"avg_tokens_per_second={avg_tokens_per_second:.2f}"
    )
