# Runbook: PostgreSQL Primary Failover (Payments Ledger)

- **Alert Name:** `PostgresPrimaryUnreachable`
- **Severity:** SEV-1
- **RTO Target:** 60 seconds
- **RPO Target:** 0 seconds (synchronous replication via Patroni)

## Automated Failover Verification

PayPulse runs PostgreSQL 16 managed by **Patroni** across 3 availability zones with `synchronous_mode: true`. When the primary fails health checks for **15 seconds**, Patroni automatically promotes the synchronous standby.

Verify cluster topology immediately:

```bash
patronictl -c /etc/patroni/patroni.yml list
```

Expected healthy state: exactly one `Leader` with `Sync Standby` showing `Lag in MB = 0`.

## Post-Failover Checklist

1. **Verify PgBouncer Pool Reconnection:** Confirm `pgbouncer_pools_cl_waiting` returns to `0` within 30 seconds. If connections remain stale, reload PgBouncer:
   ```bash
   kubectl -n payments exec deploy/pgbouncer -- pgbouncer -R /etc/pgbouncer/pgbouncer.ini
   ```
2. **Verify Idempotency Table Integrity:** Because idempotency keys are persisted inside the same PostgreSQL ACID transaction as ledger mutations (per `ADR-001`), confirm zero replication lag before re-enabling external traffic if manual intervention was performed.
3. **Inspect API Error Rates:** Temporary `503 Service Unavailable` spikes during the 15-second election window are expected. Merchants retrying with the same `Idempotency-Key` UUIDv4 header will receive deduplicated responses without double payouts.
4. **Do NOT run `pg_rewind` manually** while Patroni auto-rejoin is active; wait 5 minutes for the former primary to rejoin as an async replica before intervening.
