# PayPulse Authentication & Rate Limiting

All PayPulse v2 REST endpoints require authentication via either scoped OAuth 2.0 Bearer tokens or secret API keys.

## Authentication Methods

1. **API Keys (`Authorization: Bearer pp_live_...`):** Intended for server-to-server backend services. Keys are prefixed with `pp_live_` in production and `pp_test_` in sandbox.
2. **OAuth 2.0 Client Credentials (`POST /v2/oauth/token`):** Required for multi-tenant platform partners acting on behalf of connected merchants. Access tokens expire after **3600 seconds** (1 hour).

### Required Scopes

| Endpoint | Scope Required |
| :--- | :--- |
| `POST /v2/webhooks` | `webhooks:write` |
| `GET /v2/events/{event_id}` | `events:read` |
| `POST /v2/payouts` | `payouts:write` |

## Key Rotation Procedure

PayPulse supports zero-downtime dual-key rotation:

1. Generate a secondary key in the dashboard or via `paypulse keys rotate --grace-period 24h`.
2. During the grace window (minimum **1 hour**, maximum **72 hours**), both the primary and secondary keys are accepted.
3. Attempting to use a revoked or expired key returns HTTP `401` with error code `ERR_4011` (`TOKEN_EXPIRED_OR_REVOKED`).

## Rate Limits

Rate limits are enforced per merchant account using a token-bucket algorithm backed by Redis Cluster:

| Tier | Sustained Limit | Burst Capacity | Error Code on Exceed |
| :--- | :--- | :--- | :--- |
| Standard | 100 req/sec | 250 requests | `ERR_4290` (`RATE_LIMIT_EXCEEDED`) |
| Enterprise | 1,000 req/sec | 2,500 requests | `ERR_4290` (`RATE_LIMIT_EXCEEDED`) |

When `ERR_4290` is returned, inspect the `Retry-After` response header (in integer seconds) and `X-RateLimit-Reset` (Unix epoch timestamp) before retrying.
