# Runbook: Webhook Delivery Lag & Kafka Consumer Stall

- **Alert Name:** `WebhookDispatcherConsumerLagHigh`
- **Severity:** SEV-2 (Pages on-call SRE if lag exceeds **10,000 messages** for 5 consecutive minutes)
- **Service:** `webhook-dispatcher`

## Symptoms

- Prometheus metric `kafka_consumergroup_lag{group="webhook-dispatcher-v2"}` rises above `10,000`.
- End-to-end webhook p95 delivery latency exceeds **15 seconds**.
- Spike in `ERR_4092` (`WEBHOOK_ENDPOINT_QUARANTINED`) if a large merchant endpoint starts timing out and saturating worker goroutines.

## Triage Steps

### 1. Inspect Consumer Group Lag

```bash
kafka-consumer-groups.sh \
  --bootstrap-server kafka.internal:9092 \
  --describe \
  --group webhook-dispatcher-v2
```

Check whether lag is concentrated on a **single partition** (indicating one slow merchant acting as a noisy neighbor) or spread across all 24 partitions (indicating an internal outage).

### 2. Mitigate Noisy-Neighbor Merchant

If a single merchant endpoint is consistently hitting the 5-second delivery timeout and blocking a partition:

1. Verify the merchant's failure count in Grafana dashboard `PayPulse / Webhook Dispatcher`.
2. Manually quarantine the misbehaving endpoint if automatic quarantine (50 consecutive failures in 15 minutes) has not triggered yet:

```bash
paypulse-admin webhooks quarantine --id <wh_id> --reason "INC-noisy-neighbor"
```

3. Scale `webhook-dispatcher` replicas up to match the partition count (maximum **24 replicas**):

```bash
kubectl -n payments scale deployment/webhook-dispatcher --replicas=24
```

### 3. Replay Dead-Lettered Messages After Recovery

Once the merchant confirms their endpoint is healthy, coordinate replay from `webhooks.dlq.v2`:

```bash
paypulse webhooks unquarantine --id <wh_id> --replay-dlq --max-batch 100
```

## Escalation

If consumer lag remains above `10,000` for more than 20 minutes after scaling to 24 replicas, escalate to the **Platform Infrastructure On-Call** (`#inc-platform-infra`) and check PostgreSQL connection saturation.
