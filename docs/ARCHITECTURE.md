# DataMind AI — System Architecture

## Execution DAG

```
USER UPLOADS DATASET
  └─> Stage 1: Data Profiler Agent
        └─> Stage 2: Data Cleaning Agent (non-destructive proposal)
              └─> Stage 3 (Parallel):
                    ├── Anomaly Detection Agent
                    ├── Statistical Intelligence Agent
                    └── Predictive Intelligence Agent
                          └─> Stage 4: Root Cause Analysis Agent
                                └─> Stage 5: Decision Intelligence Agent
                                      └─> Stage 6: Evidence Verification Agent
                                            └─> Stage 7: Report Generation Agent
```

## Security & Privacy Guarantees
- Extension & size validation on all uploads; no uploaded code execution.
- Original datasets remain immutable; approved cleaning produces a versioned copy (`v2`, `v3`, ...).
- Formula injection sanitization on all exported Excel cells.
- Deterministic analytical engine works completely offline without any API keys.
- External LLM providers (`OpenAI`, `Gemini`) never receive dataset summaries unless `allow_external_llm_data` is explicitly enabled.
