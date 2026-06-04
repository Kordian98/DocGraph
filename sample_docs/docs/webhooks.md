# PayPulse Webhooks Guide

PayPulse delivers asynchronous event notifications to merchant endpoints over HTTPS. Every webhook event is signed, idempotent, and backed by an exponential-backoff retry schedule.

## Signature Verification

Every outbound webhook request includes the `X-PayPulse-Signature` header formatted as `t=<unix_timestamp>,v1=<hex_hmac_sha256>`.

To prevent replay attacks, reject any payload whose timestamp `t` is older than **300 seconds** (5 minutes).

```python
import hashlib
import hmac
import time


def verify_webhook_signature(
    raw_body: bytes,
    signature_header: str,
    signing_secret: str,
    tolerance_seconds: int = 300,
) -> bool:
    parts = dict(item.split("=", 1) for item in signature_header.split(","))
    timestamp = int(parts["t"])
    if abs(time.time() - timestamp) > tolerance_seconds:
        return False
    signed_payload = f"{timestamp}.".encode("utf-8") + raw_body
    expected = hmac.new(
        signing_secret.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, parts["v1"])
```

## Retry Policy & Delivery Timeouts

Merchant endpoints must return a `2xx` HTTP status code within **5 seconds** (`5000ms`). Non-`2xx` responses or TCP timeouts trigger up to **8 retry attempts** over **24 hours** using exponential backoff with ±15% jitter.

| Attempt | Delay After Previous Failure | Cumulative Elapsed |
| :--- | :--- | :--- |
| 1 | Immediate | 0s |
| 2 | 30 seconds | 30s |
| 3 | 2 minutes | 2m 30s |
| 4 | 10 minutes | 12m 30s |
| 5 | 30 minutes | 42m 30s |
| 6 | 2 hours | 2h 42m |
| 7 | 6 hours | 8h 42m |
| 8 | 15 hours | 23h 42m |

If all 8 attempts fail, the event transitions to `DEAD_LETTERED` and raises error code `ERR_4092` (`WEBHOOK_ENDPOINT_QUARANTINED`) once an endpoint suffers **50 consecutive failures** within a 15-minute sliding window.

## Webhook Error Codes

| Error Code | HTTP Equivalent | Meaning | Recommended Action |
| :--- | :--- | :--- | :--- |
| `ERR_4091` | 409 | Duplicate webhook endpoint URL registered for the same environment | Update the existing endpoint via `PATCH /v2/webhooks/{webhook_id}` |
| `ERR_4092` | 423 | `WEBHOOK_ENDPOINT_QUARANTINED` after 50 consecutive delivery failures | Fix the receiver, then run `paypulse webhooks unquarantine --id <wh_id> --replay-dlq` |
| `ERR_4095` | 400 | Webhook endpoint URL does not use TLS 1.2+ (`https://`) | Switch endpoint URL to HTTPS with a valid CA-signed certificate |

## Local Testing via PayPulse CLI

Use the PayPulse CLI to forward live sandbox events to localhost and inspect delivery attempts:

```bash
paypulse webhooks listen \
  --forward-to http://localhost:3000/webhooks \
  --events payout.settled,payout.failed \
  --skip-tls-verify=false
```

To replay dead-lettered events after resolving an `ERR_4092` quarantine, pass `--replay-dlq` and `--max-batch 100`:

```bash
paypulse webhooks unquarantine \
  --id wh_01J9X7K2M4 \
  --replay-dlq \
  --max-batch 100
```
