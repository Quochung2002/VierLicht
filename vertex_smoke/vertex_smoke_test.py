"""Minimal Vertex AI connectivity smoke test — always via CAMEL.

Proves CouncilAgent's wiring: ADC/gcloud token -> CAMEL OPENAI_COMPATIBLE -> Vertex.

    cd vertex_smoke
    pip install -r requirements.txt
    gcloud auth application-default login

    # Gemini via openapi
    python vertex_smoke_test.py

    # Dedicated Model Garden endpoint (CAMEL -> /chat/completions on dedicated host)
    python vertex_smoke_test.py --endpoint mg-endpoint-d05fca5c-d880-4fba-88db-79e433ba84a2
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request

os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "mlss-hackathon-500202")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")

VERTEX_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
VERTEX_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
VERTEX_PROJECT_NUMBER = os.getenv("VERTEX_PROJECT_NUMBER", "582353393629")
DEFAULT_MODEL = "google/gemini-2.5-flash"
DEFAULT_ENDPOINT = "mg-endpoint-d05fca5c-d880-4fba-88db-79e433ba84a2"
PROMPT = "Reply with exactly: VERTEX OK"


def _gcloud_bin():
    return (shutil.which("gcloud")
            or shutil.which("gcloud", path="/opt/homebrew/bin:/usr/local/bin")
            or os.path.expanduser("~/google-cloud-sdk/bin/gcloud"))


def get_access_token():
    """ADC first; fall back to gcloud user creds."""
    try:
        from google.auth import default
        import google.auth.transport.requests
        creds, _ = default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google.auth.transport.requests.Request())
        return creds.token
    except Exception:
        pass
    gcloud = _gcloud_bin()
    if gcloud:
        try:
            return subprocess.check_output(
                [gcloud, "auth", "print-access-token"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    sys.exit(
        "ERROR: no credentials. Run:\n"
        "  gcloud auth application-default login"
    )


def get_dedicated_dns(endpoint_id):
    """Resolve dedicated host via Vertex REST API (no gcloud CLI needed)."""
    if host := os.getenv("VERTEX_DEDICATED_HOST"):
        return host.removeprefix("https://").removeprefix("http://")

    api_url = (
        f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
        f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/endpoints/{endpoint_id}"
    )
    token = get_access_token()
    req = urllib.request.Request(
        api_url, headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())

    dns = data.get("dedicatedEndpointDns")
    if not dns:
        sys.exit(
            f"ERROR: no dedicatedEndpointDns on {endpoint_id}. "
            "Set VERTEX_DEDICATED_HOST env var manually."
        )
    return dns.removeprefix("https://").removeprefix("http://")


def openapi_url():
    return (f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
            f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/endpoints/openapi")


def dedicated_chat_url(endpoint_id):
    """OpenAI-compat base URL on dedicated host (CAMEL appends /chat/completions)."""
    host = get_dedicated_dns(endpoint_id)
    return (f"https://{host}/v1/projects/{VERTEX_PROJECT_NUMBER}"
            f"/locations/{VERTEX_LOCATION}/endpoints/{endpoint_id}")


def smoke_camel(base_url, model_id, mode_label):
    from camel.agents import ChatAgent
    from camel.models import ModelFactory
    from camel.types import ModelPlatformType

    print(f"mode     = {mode_label}")
    print(f"url      = {base_url}")

    print("\n[1/3] fetching access token ...")
    token = get_access_token()
    print(f"      ok, token starts {token[:12]}... (len {len(token)})")

    print("[2/3] building CAMEL OPENAI_COMPATIBLE backend ...")
    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        model_type=model_id,
        api_key=token,
        url=base_url,
        model_config_dict={"temperature": 0.0, "max_tokens": 4096},
    )

    print("[3/3] CAMEL ChatAgent.step ...")
    agent = ChatAgent(system_message="You are a terse assistant.", model=model)
    return agent.step(PROMPT).msgs[0].content.strip()


def main():
    parser = argparse.ArgumentParser(description="Vertex AI smoke test via CAMEL")
    parser.add_argument(
        "--endpoint",
        nargs="?",
        const=DEFAULT_ENDPOINT,
        default=None,
        help=f"Dedicated endpoint id (default: {DEFAULT_ENDPOINT})",
    )
    parser.add_argument("--model", default=None, help="Model id (openapi mode only)")
    args = parser.parse_args()

    if not VERTEX_PROJECT:
        sys.exit("ERROR: GOOGLE_CLOUD_PROJECT not set.")

    print(f"project  = {VERTEX_PROJECT}")
    print(f"location = {VERTEX_LOCATION}")

    if args.endpoint:
        reply = smoke_camel(
            dedicated_chat_url(args.endpoint),
            model_id="",
            mode_label=f"CAMEL -> dedicated endpoint / {args.endpoint}",
        )
    else:
        model_id = args.model or DEFAULT_MODEL
        reply = smoke_camel(
            openapi_url(),
            model_id=model_id,
            mode_label=f"CAMEL -> openapi / {model_id}",
        )

    print("\n----- model reply -----")
    print(reply)
    print("-----------------------")
    if "VERTEX OK" in reply:
        print("\nSUCCESS: CAMEL reached Vertex and got a response.")
    else:
        print("\nGOT A REPLY (CAMEL + Vertex connectivity works), text differs from expected.")


if __name__ == "__main__":
    main()
