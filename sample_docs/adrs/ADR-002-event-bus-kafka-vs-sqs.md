# ADR-002: Event Bus Selection (Apache Kafka over Amazon SQS)

- **Status:** Accepted
- **Date:** 2025-05-08
- **Owners:** Platform Infrastructure Team

## Context

PayPulse emits domain events (`payout.created`, `payout.settled`, `payout.failed`, `account.updated`) consumed simultaneously by the Webhook Dispatcher, Fraud Scoring Engine, and Analytics Warehouse sink.

## Decision

We selected **Apache Kafka** (3-AZ MSK cluster, replication factor 3, `min.insync.replicas = 2`) over Amazon SQS + SNS fan-out as our primary internal event bus.

### Key Rationale

1. **Deterministic Ordering per Merchant:** Partitioning topics by `merchant_id` ensures webhook events for a given merchant are processed in causal order without paying SQS FIFO throughput limits (300 TPS/group).
2. **Replayability:** Keeping a **7-day** compacted+time-retained log allows replaying missed events into new consumer groups or recovering from downstream outages.
3. **Dead-Letter Isolation:** Failed webhook deliveries after 8 attempts are routed to the dedicated Kafka topic `webhooks.dlq.v2` (retained for **30 days**), which powers the `paypulse webhooks unquarantine --replay-dlq` workflow.

## Consequences

- **Positive:** Supports >50,000 events/sec sustained throughput with sub-20ms p99 publish latency.
- **Trade-off:** Requires dedicated SRE operational runbooks for consumer lag monitoring and partition rebalancing (see `runbooks/webhook-delivery-lag.md`).
