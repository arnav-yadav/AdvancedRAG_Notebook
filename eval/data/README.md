# Eval data

`attention/chunks.json` is the 52-chunk output of the repo's chunker (1000/200) on the paper.
`run_eval.ts` also needs the PDF itself, which is not committed (public, 2 MB):

    mkdir -p eval/data/attention && curl -L https://arxiv.org/pdf/1706.03762 -o eval/data/attention/attention.pdf

Then run `npx tsx eval/run_eval.ts` (needs GOOGLE_API_KEY and GROQ_API_KEY in `.env`; about 370 live calls, results cached in `eval/data/cache.json`, which is git-ignored).
