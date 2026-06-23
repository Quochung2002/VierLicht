#!/usr/bin/env python3
"""Call a dedicated Vertex AI endpoint via SDK (:predict debug).

    cd vertex_smoke
    pip install -r requirements.txt
    gcloud auth application-default login
    python call_endpoint.py
"""

from google.cloud import aiplatform

PROJECT = "mlss-hackathon-500202"
REGION = "us-central1"
ENDPOINT_ID = "mg-endpoint-d05fca5c-d880-4fba-88db-79e433ba84a2"

aiplatform.init(project=PROJECT, location=REGION)

endpoint = aiplatform.Endpoint(
    endpoint_name=f"projects/{PROJECT}/locations/{REGION}/endpoints/{ENDPOINT_ID}"
)

instances = [{"prompt": "Reply with exactly: VERTEX OK"}]
parameters = {"max_tokens": 32, "temperature": 0.0}

print(f"Calling {ENDPOINT_ID} (dedicated endpoint=True) ...")
response = endpoint.predict(
    instances=instances,
    parameters=parameters,
    use_dedicated_endpoint=True,
)
print(response)
