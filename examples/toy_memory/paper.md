# Toy retrieval memory: synthetic engineering fixture

This document is authored for ResearchCheck integration tests. It is NOT a
published paper, and its metrics are NOT evidence about any research method.

## Method
The baseline retrieves one passage with lexical token overlap. The candidate
keeps two passages. This demonstrates a retrieval budget difference, not a
semantic memory architecture or vector retrieval improvement.

## Experimental conditions
top_k: 2
model: lexical-overlap-v1
dataset: synthetic-memory-v1
split: dev
metric: recall_at_k
seed: 0

## Limitation
No LLM or embedding API is used. No claims of scientific reproduction are made.
