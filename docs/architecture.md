# Production architecture on AWS (reference design)

The laptop build proves the pattern. This is how I would run it for a carrier or
MGA: multi-AZ, private networking, managed services, no long-lived keys.

```mermaid
flowchart LR
  subgraph Edge
    B[Broker email] --> SES[Amazon SES inbound]
    U[Underwriter UI] --> CF[CloudFront + WAF]
  end
  SES --> S3raw[(S3 raw submissions, KMS)]
  S3raw --> SQS[SQS intake queue + DLQ]
  CF --> ALB[Application Load Balancer]

  subgraph VPC["VPC, private subnets across 2 AZs"]
    ALB --> API1[ECS Fargate: triage API, AZ a]
    ALB --> API2[ECS Fargate: triage API, AZ b]
    SQS --> W[ECS Fargate: triage workers, autoscaled on queue depth]
    API1 & API2 & W --> RULES[Rules engine, in process]
    API1 & API2 & W --> EXT[SageMaker endpoint: Llama 3.2 3B + LoRA, autoscaling]
    API1 & API2 & W --> LLM[Amazon Bedrock via PrivateLink: note writer]
    API1 & API2 & W --> VDB[(OpenSearch Serverless vector index)]
    API1 & API2 & W --> DDB[(DynamoDB: decisions + full trace, audit)]
  end

  S3g[(S3 guidelines, versioned)] --> ING[Lambda: chunk + embed on upload] --> VDB
  EXT & LLM & API1 & W --> CW[CloudWatch metrics, logs, X-Ray traces]
  SM[Secrets Manager + IAM task roles] -.-> API1 & W
```

## Tier by tier

| Tier | Service | Notes |
|---|---|---|
| Intake | SES inbound to S3, SQS with dead letter queue | Async: bursts of submissions queue up instead of timing out |
| API | ALB + ECS Fargate across two AZs | Stateless; scale on CPU and queue depth |
| Extraction model | SageMaker real-time endpoint (or Bedrock Custom Model Import of the fused Llama weights) | Small model, high volume: cheap per call, autoscaled |
| Note writer | Bedrock (Llama or Claude) through a VPC endpoint | Managed, no GPUs to run; swap models without redeploying |
| Retrieval | OpenSearch Serverless vector search; metadata filter by line of business | Guidelines re-indexed automatically when a new version lands in S3 |
| Decisions | Rules engine in code, versioned with the guidelines | Deterministic and testable; the LLM never binds |
| Audit | DynamoDB stores input hash, extracted JSON, rule outcome, retrieved clauses, note, model versions | Every decision is reproducible for a regulator |
| Security | IAM task roles (no API keys in code), Secrets Manager for any third party keys, KMS on S3 and DynamoDB, PrivateLink to Bedrock | Data never leaves the VPC over the public internet |
| Observability | CloudWatch dashboards: extraction schema failure rate, NEEDS_HUMAN rate, invented citation rate, p95 latency, cost per submission | Alarms on drift, not just errors |

## Evaluation in production

* Golden set of labelled submissions runs in CI on every prompt, adapter or
  guideline change; deploy blocked if field accuracy or citation checks regress.
* Underwriter overrides are captured as new labelled data for the next adapter.
* Shadow mode first: the copilot drafts, humans decide, agreement is measured.

## Cost and scaling levers

* Extraction on a 3B fine-tune costs a fraction of a large general model call.
* Batch overnight runs for renewals; real-time only for new business.
* Cache retrieval results per guideline version.
