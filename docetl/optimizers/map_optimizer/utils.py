import json
import random
from typing import Any

import jinja2
from rich.console import Console

from docetl.optimizers.utils import LLMClient


def select_evaluation_samples(
    input_data: list[dict[str, Any]], num_samples: int
) -> list[dict[str, Any]]:
    if len(input_data) <= num_samples:
        return input_data
    return random.sample(input_data, num_samples)


def generate_and_validate_prompt(
    llm_client: LLMClient,
    base_prompt: str,
    system_prompt: str,
    parameters: dict[str, Any],
    console: Console,
    inclusion_strings: list | None = None,
) -> dict[str, Any]:
    inclusion_strings = inclusion_strings or []
    max_retries = 3
    attempt = 0
    chat_history = [
        {"role": "user", "content": base_prompt},
    ]

    while attempt < max_retries:
        try:
            response = llm_client.generate_rewrite(
                chat_history,
                system_prompt,
                parameters,
            )
            content = response.choices[0].message.content
            result = json.loads(content)
            for inclusion_string in inclusion_strings:
                assert inclusion_string in str(result)

            chat_history += [
                {"role": "assistant", "content": content},
            ]

            for key, value in result.items():
                if key.endswith("prompt"):
                    jinja2.Template(value)

            # If we reach here, the prompt is valid
            return result

        except jinja2.exceptions.TemplateError as e:
            error_message = f"Invalid Jinja2 template: {str(e)}"
        except AssertionError:
            error_message = f"Generated prompt does not include all required strings: {inclusion_strings}"
        except json.JSONDecodeError as e:
            error_message = f"The response is not valid JSON: {str(e)}"

        # Print the error message to the console
        console.log(f"[bold red]Error:[/bold red] {error_message}")

        chat_history.append(
            {
                "role": "user",
                "content": f"The previous attempt failed. Error: {error_message}\n\nPlease try again, ensuring the prompt is a valid Jinja2 template and meets all requirements.",
            }
        )
        attempt += 1

    raise Exception(f"Failed to generate a valid prompt after {max_retries} attempts.")
