"""Check Gemini connectivity using model metadata only."""
import argparse
import sys
from collections.abc import Mapping

import httpx2 as httpx
from google import genai
from google.genai import errors, types

from .config import gemini_api_key


def can_generate(model):
    return any(
        "".join(char for char in str(action).lower() if char.isalpha()) == "generatecontent"
        for action in (model.supported_actions or [])
    )


def api_error_message(error):
    code = error.code
    payload = error.details
    details = payload.get("error", payload) if isinstance(payload, Mapping) else {}
    reasons = {
        detail.get("reason") for detail in (details.get("details") or [])
        if isinstance(detail, Mapping)
    } if isinstance(details, Mapping) else set()
    message = (error.message or "").lower()
    invalid_key = any(marker in message for marker in ("api key not valid", "invalid api key"))
    if code == 401 or "API_KEY_INVALID" in reasons or (code == 400 and invalid_key):
        return "Gemini rejected the API key. Replace GEMINI_API_KEY with an active key."
    if code == 403:
        return "Gemini denied access. Check the key's project and Gemini API restrictions."
    if code == 404:
        return "The requested model was not found. Run the check without --model to list available models."
    if code == 429:
        return "Gemini rate limit or quota reached. Check the project's limits and retry later."
    if code in (408, 504):
        return "The Gemini request timed out. Retry after checking network connectivity."
    if code and code >= 500:
        return f"Gemini is temporarily unavailable (HTTP {code}). Retry later."
    return f"Gemini rejected the metadata request (HTTP {code}). Check the key and model settings."


def check_models(api_key, requested_model):
    # The check lists or looks up metadata. It sends no prompts or dataset rows.
    options = types.HttpOptions(timeout=10_000, retry_options=types.HttpRetryOptions(attempts=1))
    with genai.Client(api_key=api_key, vertexai=False, http_options=options) as client:
        if requested_model:
            model = client.models.get(model=requested_model)
            if not can_generate(model):
                print("Model is visible but does not advertise generateContent.", file=sys.stderr)
                return 1
            print(f"Model metadata is accessible and advertises generateContent: {model.name}")
            return 0

        names = sorted({model.name for model in client.models.list()
                        if model.name and can_generate(model)})
        if not names:
            print("Gemini responded but listed no models that advertise generateContent.", file=sys.stderr)
            return 1
        print(f"Gemini connection succeeded. {len(names)} models advertise generateContent:")
        for name in names:
            print(f"  {name}")
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Check one model ID from the default model list.")
    args = parser.parse_args(argv)
    key = gemini_api_key()
    if not key:
        print("GEMINI_API_KEY is missing. Set it in the workspace .env file and try again.", file=sys.stderr)
        return 2
    try:
        return check_models(key, args.model)
    except errors.APIError as error:
        print(api_error_message(error), file=sys.stderr)
    except (httpx.TimeoutException, TimeoutError):
        print("The Gemini connection timed out. Check the network and retry.", file=sys.stderr)
    except (httpx.TransportError, OSError):
        print("Could not connect to Gemini. Check the network, proxy or TLS configuration.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
