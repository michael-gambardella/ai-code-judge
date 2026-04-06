"""LLM client: structured prompt generation and Python code extraction."""

from __future__ import annotations

import re
from typing import Any

import anthropic


class LLMClient:
    """Wraps the Anthropic API; builds prompts and extracts Python solutions."""

    def __init__(
        self,
        model: str = "claude-opus-4-6",
        api_key: str | None = None,
    ) -> None:
        self._model = model
        self._client = anthropic.Anthropic(api_key=api_key)

    @property
    def model(self) -> str:
        return self._model

    def solve(self, prompt: str) -> tuple[str, str]:
        """
        Send *prompt* to the LLM and return ``(raw_response, extracted_code)``.

        Raises
        ------
        ValueError
            If the response contains no parseable Python code block.
        """
        message = self._client.messages.create(
            model=self._model,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        raw: str = message.content[0].text
        code = self._extract_code(raw)
        return raw, code

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    @staticmethod
    def build_prompt(
        title: str,
        difficulty: str,
        description: str,
        function_name: str,
        parameters: list[dict[str, str]],
        return_type: str,
        constraints: list[str],
        examples: list[dict[str, Any]],
    ) -> str:
        param_str = ", ".join(f"{p['name']}: {p['type']}" for p in parameters)
        signature = f"def {function_name}({param_str}) -> {return_type}:"

        constraints_block = (
            "\n".join(f"- {c}" for c in constraints) if constraints else "None listed."
        )

        examples_block = ""
        for i, ex in enumerate(examples, 1):
            examples_block += f"\n**Example {i}**\n"
            examples_block += f"  Input:  {ex.get('input', '')}\n"
            examples_block += f"  Output: {ex.get('output', '')}\n"
            if "explanation" in ex:
                examples_block += f"  Explanation: {ex['explanation']}\n"

        return f"""You are an expert Python programmer solving a coding challenge.

## Problem: {title}
**Difficulty:** {difficulty}

### Description
{description}
{examples_block}
### Constraints
{constraints_block}

### Instructions
Implement the Python function below. Your response must contain **exactly one** Python \
code block with the complete implementation — no helper classes, no module-level imports \
outside the function body, no extra prose after the block.

```python
{signature}
    # your implementation here
```"""

    # ------------------------------------------------------------------
    # Code extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_code(response: str) -> str:
        """Extract the first Python code block from an LLM response."""
        # Prefer ```python ... ```
        match = re.search(r"```python\s*\n(.*?)```", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Fall back to plain ``` ... ```
        match = re.search(r"```\s*\n(.*?)```", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Last resort: grab everything from the first def statement onward
        match = re.search(r"(def \w+\(.*)", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        raise ValueError(
            "No Python code block found in LLM response. "
            "Raw response snippet: " + response[:200]
        )
