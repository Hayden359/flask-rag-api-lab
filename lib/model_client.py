import requests

DEFAULT_MODEL_NAME = "llama3.2"
DEFAULT_BASE_URL = "http://localhost:11434"


class ModelClientError(Exception):
    """Raised when the local model service cannot return a usable answer."""


def generate_answer(prompt, model_name=DEFAULT_MODEL_NAME, base_url=DEFAULT_BASE_URL):
    """Send the prompt to a local Ollama model and return the generated answer."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ModelClientError("Prompt must be a non-empty string.")

    try:
        response = requests.post(
            f"{base_url}/api/generate",
            json={"model": model_name, "prompt": prompt, "stream": False},
            timeout=60,
        )
        status_code = getattr(response, "status_code", 200)
        if status_code != 200:
            raise ModelClientError(f"Error generating answer: {status_code}")
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        raise ModelClientError(f"Error generating answer: {error}") from error
    except ValueError as error:
        raise ModelClientError(f"Error parsing JSON response: {error}") from error

    if not isinstance(data, dict) or "response" not in data:
        raise ModelClientError("Missing 'response' in API response")

    answer = data["response"]
    if not isinstance(answer, str) or not answer.strip():
        raise ModelClientError("Model returned an unusable response")
    return answer.strip()