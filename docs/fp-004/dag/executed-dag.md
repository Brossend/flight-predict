# Фактический DAG запроса Spark

Зависимости стадий и RDD извлечены из Spark event log после действия над Silver.

```mermaid
flowchart LR
  S257["Stage 257 · 2 tasks"]
  S258["Stage 258 · 2 tasks"]
  S259["Stage 259 · 1 tasks"]
  S258 --> S259
  R624["RDD 624 · Stage 258"]
  R623 --> R624
  R622["RDD 622 · Stage 258"]
  R621 --> R622
  R623["RDD 623 · Stage 258"]
  R622 --> R623
  R621["RDD 621 · Stage 258"]
  R627["RDD 627 · Stage 259"]
  R626 --> R627
  R625["RDD 625 · Stage 259"]
  R624 --> R625
  R626["RDD 626 · Stage 259"]
  R625 --> R626
```
