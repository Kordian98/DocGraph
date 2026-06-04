# ADR-001: Mandatory Idempotency Keys for State-Changing Endpoints

- **Status:** Accepted
- **Date:** 2025-02-14
- **Owners:** Core Payments Architecture Team

## Context

Network timeouts between merchant backends and PayPulse frequently cause automatic HTTP client retries. Without server-side idempotency, retrying `POST /v2/payouts` or `POST /v2/webhooks` risks duplicate financial disbursements or duplicate webhook registrations.

## Decision

All state-changing `POST` endpoints under `/v2/` MUST require an `Idempotency-Key` header formatted as a **UUIDv4**.

1. **Storage Backend:** Idempotency records are stored in PostgreSQL inside the same ACID transaction as the ledger mutation (not Redis), eliminating dual-write race conditions.
2. **Retention TTL:** Idempotency keys are retained for **24 hours** before asynchronous cleanup by the nightly vacuum job.
3. **Payload Fingerprint Check:** Each record stores the SHA-256 hash of the canonical JSON request body. If the same `Idempotency-Key` is reused with a **different** request payload within 24 hours, the API rejects the call with HTTP `409` and error code `ERR_4099` (`IDEMPOTENCY_PAYLOAD_MISMATCH`).
4. **Concurrent In-Flight Requests:** If a second request arrives while the first request with the same key is still executing, the API returns HTTP `409` with `ERR_4098` (`IDEMPOTENCY_IN_PROGRESS`) and `Retry-After: 2`.

## Consequences

- **Positive:** Strictly guarantees at-most-once payout execution even across API pod crashes and PostgreSQL primary failovers.
- **Trade-off:** Adds ~3ms p99 write overhead per `POST` request due to the unique index lookup on `(merchant_id, idempotency_key)`.
