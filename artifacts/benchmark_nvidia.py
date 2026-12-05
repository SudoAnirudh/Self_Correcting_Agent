import os
import sys
import time
import requests


def get_nvidia_api_key() -> str:
    """Load NVIDIA_API_KEY from the environment and fail fast if missing."""
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "NVIDIA_API_KEY environment variable is not set. "
            "Export NVIDIA_API_KEY before running this benchmark."
        )
    return api_key


def test_nvidia(model: str, api_key: str) -> None:
    url = "https://integrate.api.nvidia.com/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Write a one-sentence greeting."}
        ],
        "temperature": 0.0,
        "max_tokens": 50,
    }

    print(f"Calling NVIDIA model '{model}'...")
    start = time.time()
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=40)
        print(f"Status code: {response.status_code}")
        response.raise_for_status()
        data = response.json()
        print(f"Response: {data['choices'][0]['message']['content']}")
    except Exception as e:
        print(f"Request failed ({type(e).__name__})")
    finally:
        print(f"Duration: {time.time() - start:.2f} seconds")


def main() -> int:
    try:
        api_key = get_nvidia_api_key()
    except RuntimeError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 1

    print("--- Testing 8B model ---")
    test_nvidia("meta/llama-3.1-8b-instruct", api_key)

    print("\n--- Testing 70B model ---")
    test_nvidia("meta/llama-3.1-70b-instruct", api_key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
