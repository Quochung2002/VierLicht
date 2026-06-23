#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

ENDPOINT_ID="mg-endpoint-d05fca5c-d880-4fba-88db-79e433ba84a2"
PROJECT_ID="mlss-hackathon-500202"
PROJECT_NUMBER="582353393629"
REGION="us-central1"
INPUT_DATA_FILE="${SCRIPT_DIR}/input.json"

echo "Fetching dedicated DNS from GCP ..."
DEDICATED_DNS=$(gcloud ai endpoints describe "${ENDPOINT_ID}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format='value(dedicatedEndpointDns)')

if [[ -z "${DEDICATED_DNS}" ]]; then
  echo "ERROR: no dedicatedEndpointDns on endpoint. Is dedicated endpoint enabled?"
  exit 1
fi

HOST="${DEDICATED_DNS#https://}"
HOST="${HOST#http://}"

echo "Dedicated host: ${HOST}"
echo "Checking DNS ..."
if ! nslookup "${HOST}" >/dev/null 2>&1; then
  echo "WARNING: DNS not resolving yet for ${HOST}"
  echo "Dedicated endpoints can take up to 30 min after deploy. Try again later."
  exit 1
fi

URL="https://${HOST}/v1/projects/${PROJECT_NUMBER}/locations/${REGION}/endpoints/${ENDPOINT_ID}:predict"
echo "POST ${URL}"

curl -sS -X POST \
  -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  -H "Content-Type: application/json" \
  "${URL}" \
  -d "@${INPUT_DATA_FILE}"

echo
