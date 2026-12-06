"""Discover models and optionally run tiny synthetic capability probes."""
import argparse
import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

from google.genai import types
from PIL import Image, ImageDraw

from .model_router import ModelRouter, RouterError


def sample_image():
    image = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(image).rectangle((24, 24, 103, 103), fill="red")
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


def run_probe(results, name, invoke, verify):
    try:
        answer = invoke()
        passed = verify(answer)
        results[name] = {"status": "passed" if passed else "failed", "output": answer}
        return passed
    except RouterError as error:
        results[name] = {"status": "failed", "reason": str(error)}
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Make small generation and optional transcription calls.")
    parser.add_argument("--audio", type=Path, help="Path to a harmless synthetic WAV reading 'The sky is blue'.")
    parser.add_argument("--report", type=Path, help="Save the diagnostic JSON to this path.")
    args = parser.parse_args()
    router = ModelRouter()
    checks = {}
    discovery = {}
    for provider in ("gemini", "groq"):
        if run_probe(checks, f"{provider}_discovery", lambda: router.discover(provider), bool):
            discovery[provider] = checks[f"{provider}_discovery"]["output"]
    selected = None
    usage = router.usage
    if args.probe:
        declaration = types.FunctionDeclaration(
            name="record_color", description="Return the requested color without taking any action.",
            parameters=types.Schema(type="OBJECT", properties={"color": types.Schema(type="STRING")},
                                    required=["color"]))
        # Only try installed Flash-Lite alternatives if the preferred model fails.
        candidates = [router.gemini_model, "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
        for model in dict.fromkeys(candidates):
            if model not in discovery.get("gemini", []):
                continue
            candidate = ModelRouter(gemini_model=model)
            text = run_probe(checks, f"{model}_text",
                             lambda: candidate.route("text", "Return only the uppercase word READY."),
                             lambda answer: answer.strip().rstrip(".") == "READY")
            if text:
                image = run_probe(checks, f"{model}_image",
                                  lambda: candidate.route("image", "What color is the square? One word.",
                                                          media=sample_image(), mime_type="image/png"),
                                  lambda answer: answer.strip().lower().rstrip(".") == "red")
                function = run_probe(checks, f"{model}_function",
                                     lambda: candidate.route("text", "Call record_color with color blue.",
                                                             function=declaration),
                                     lambda calls: any(call["name"] == "record_color"
                                                       and (call["arguments"] or {}).get("color") == "blue"
                                                       for call in calls))
                if image and function:
                    selected = model
            usage.extend(candidate.usage)
            if selected:
                break
        if not selected:
            checks["gemini_primary"] = {"status": "untested" if not discovery.get("gemini") else "failed",
                                        "reason": "No candidate passed all three probes."}
        if router.fallback_model in discovery.get("groq", []):
            run_probe(checks, "groq_text_fallback",
                      lambda: router.route("text", "Return only the uppercase word READY.", use_text_fallback=True),
                      lambda answer: answer.strip().rstrip(".") == "READY")
        else:
            checks["groq_text_fallback"] = {"status": "untested", "reason": "Model absent from discovery."}
        if args.audio and args.audio.is_file() and router.audio_model in discovery.get("groq", []):
            run_probe(checks, "groq_audio",
                      lambda: router.route("audio", media=args.audio.read_bytes(),
                                           mime_type="audio/wav", filename="synthetic.wav"),
                      lambda answer: "the sky is blue" in answer.lower())
        else:
            checks["groq_audio"] = {"status": "untested", "reason": "Model or synthetic WAV unavailable."}
    report = {"selected_gemini_model": selected, "configured_audio_model": router.audio_model,
              "configured_text_fallback": router.fallback_model, "checks": checks,
              "request_count": len(usage), "usage": [asdict(event) for event in usage]}
    output = json.dumps(report, indent=2, ensure_ascii=True)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)
    return int(any(check["status"] == "failed" for check in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
