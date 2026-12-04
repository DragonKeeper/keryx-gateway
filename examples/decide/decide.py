import json
import os
import sys
import urllib.request
import uuid

base = os.environ.get("KERYX_GATEWAY_URL", "http://127.0.0.1:8788/v1")
decision = {
    "type": "choice",
    "state": " ".join(sys.argv[1:]) or "BTC fell 4% in an hour.",
    "instructions": "Pick the action.",
    "options": [{"key": "hold"}, {"key": "sell", "description": "Close the position"}],
}
request = urllib.request.Request(
    base + "/decide",
    data=json.dumps(decision).encode(),
    headers={
        "Authorization": "Bearer " + os.environ["KERYX_GATEWAY_API_KEY"],
        "Content-Type": "application/json",
        # Reuse the same key to retry without paying twice.
        "Idempotency-Key": os.environ.get("KERYX_REQUEST_KEY", str(uuid.uuid4())),
    },
)
with urllib.request.urlopen(request, timeout=180) as response:
    answer = json.load(response)
selected = answer["selected"]
print(f"{selected['key']} ({selected['probability']:.0%})", answer["keryx"]["request_transaction_id"])
