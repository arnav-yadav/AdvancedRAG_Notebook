# Retrieval eval: "Attention Is All You Need" (52 chunks, 1000/200)

Questions were **authored by an AI (Claude) and are not human-reviewed**. 25 answerable, 10 unanswerable. A retrieved chunk counts as a hit if it contains the verbatim evidence string.

| Config | Recall@5 | MRR (full list, depth) | Recall@depth |
|---|---|---|---|
| (a) Dense only (Gemini embeddings, cosine) | 0.96 (24/25) | 0.87 (20) | 1.00 |
| (b) BM25 only | 0.96 (24/25) | 0.87 (20) | 1.00 |
| (c) Hybrid dense+BM25, RRF k=60 (20-deep lists) | 1.00 (25/25) | 0.91 (20) | 1.00 |
| (c') Hybrid RRF, 5-deep lists (as shipped w/o rerank) | 1.00 (25/25) | 0.88 (5) | 1.00 |
| (d) (c) pool of 20 -> cross-encoder -> top 5 | 0.96 (24/25) | 0.91 (20) | 1.00 |
| (e) translation + HyDE + hybrid + rerank | 0.96 (24/25) | 0.91 (20) | 1.00 |
| (e-pre) (e) fused pool, before rerank | 1.00 (25/25) | 0.82 (20) | 1.00 |

## Judge gate (openai/gpt-oss-120b relevance judge, repo prompt, over top-5; the original Llama ids 404 on Groq, so the app now ships these gpt-oss ids; "refuse" = no chunk judged relevant)

| Config | Refusal rate, unanswerable (n=10) | False-refusal rate, answerable (n=25) | Answerable w/ gold in top5 | ...gold kept by judge |
|---|---|---|---|---|
| c_hybrid | 1.00 (10/10) | 0.08 (2/25) | 25 | 21 |
| d_hybrid_rerank | 1.00 (10/10) | 0.08 (2/25) | 24 | 21 |
| e_translation_hyde | 1.00 (10/10) | 0.04 (1/25) | 24 | 21 |

Judge calls that failed after all retries (silently treated as "all relevant" by the repo's judge): 0 (this run's live calls only).

## Median latency per stage (ms)

| Stage | Median ms |
|---|---|
| embed_query_gemini | 432 |
| dense_search_inmem | 0 |
| bm25_index_and_search | 5 |
| rrf | 0 |
| rerank_pool20 | 740 |
| judge | 1347 |
| query_translation | 684 |
| hyde | 651 |

Stage latencies are those measured live when each response was first fetched (stored in cache). Dense search is in-memory here, NOT Qdrant, so it is not representative of shipped dense latency. Judge/translation/HyDE are Groq round-trips (pacing sleeps excluded).


## Interpretation (read with the caveats)

On these 25 questions hybrid RRF reached recall@5 = 1.00 versus 0.96 for dense-only and BM25-only, and MRR 0.91 versus 0.87; that is a one-question difference in recall@5 (1/25) and is well within noise, so it is at best weak evidence that hybrid helps, and the cross-encoder rerank (recall@5 0.96, MRR 0.91) did not improve on plain hybrid here; query translation + HyDE added about 220 LLM/embedding calls per 35 questions for no measurable gain (0.96, 0.91). The judge gate refused all 10 unanswerable questions but also falsely refused 1-2 of 25 answerable ones (8% / 4%), and it discarded the gold chunk in 3-4 cases where retrieval had found it, so the gate trades some recall for refusal; with n=10 and n=25 the confidence intervals are wide (e.g. 10/10 only supports a refusal rate above ~70% at 95%).
Caveats: the 52-chunk corpus is tiny (top-5 is ~10% of it), the questions were written by an AI that had read the chunks and are largely lexically close to the evidence (which favours BM25 and inflates every number), the unanswerable questions are far off-topic (easy to refuse), results are single-run and the judge/translation/HyDE LLMs are not the shipped ones (shipped Groq model ids return 404, substituted with openai/gpt-oss-120b / -20b), so these numbers should not be used to claim a general benefit of any technique.
