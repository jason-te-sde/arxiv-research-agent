# Hosted agents on the test set: protocol

This protocol was written and committed before either run it describes
started; results are added below it in later commits, and nothing above the
results section changes after the first run starts. It extends
[docs/evaluation.md](evaluation.md), whose method it keeps.

## Question

How do the answers change when the agent is a large hosted open-weight model
instead of the 4B model on a laptop, with the questions, the retrieval, the
agent code and the judge held fixed?

## Held fixed

Everything except the agent model is the same as in the reported run
`20261029T133547Z-answers-test`.

| | |
| --- | --- |
| Questions | `eval/questions/test.jsonl`, the 30 frozen test questions, sha256 `cf756655…b637d`, unchanged since it was committed |
| Corpus and index | `corpus/agent-papers.toml` (sha256 `47b39e26…a9e4`) and the same Chroma index on disk. Before this protocol was committed, `eval check-dataset --set test` reported 0 problems and `eval retrieval --set test` (run `20261208T094402Z-retrieval-test`) reproduced run `20261029T041634Z-retrieval-test` exactly, question by question |
| Retrieval | `all-MiniLM-L6-v2` embedder, `ms-marco-MiniLM-L-6-v2` reranker, 512/64 chunks, 20 candidates reranked to 5 |
| Agent code | prompts, tools, the grounding rule, and the budget of 3 model calls plus one fallback call, with fetching disabled. Since `e1d76e0` the source has changed only where evaluation never reaches it (the messages of `fetch_paper`, which is disabled; the MCP server) and in this branch's additions: the `openai` provider and the per-question token count. The prompts were written with `qwen3` and chosen on the dev set; they are not adapted to the new models |
| Judge | `llama3.1:8b` on Ollama 0.23.4, digest `46e0c10c039e`, the same build that judged every earlier run; temperature 0, seed 0, output capped at 2,048 tokens; RAGAS 0.4.3 with the same four metrics; citation markers removed before judging; unscored values counted and left out of means |
| Intervals | percentile bootstrap over questions, 10,000 resamples, seed 0; differences against `20261029T133547Z-answers-test` are paired over the questions both runs scored |

## Changed: the agent

| | run 1 | run 2 |
| --- | --- | --- |
| Model | DeepSeek V4 Pro 0813 (`deepseek-v4-pro-0813`) | Kimi K3.1 Pro (`kimi-k3.1-pro`) |
| Endpoint | DigitalOcean serverless inference, `https://inference.do-ai.run/v1/`, OpenAI-compatible | same |
| Sampling | temperature 1.0, top-p 0.95 | temperature 1.0, top-p 0.95 |
| List price per million tokens, input / output | $1.32 / $3.96 | $2.00 / $10.00 |

- **Why these values.** The local agent samples with the values its
  publisher gives; the hosted agents do the same. DeepSeek's model card
  recommends temperature 1.0 with top-p 0.95 for agentic use; Kimi's model
  card reports its results with temperature 1.0 and top-p 0.95. Neither is
  greedy.
- **Seed.** Seed 0 is sent, but the endpoint does not honor it: in the
  probe before this protocol, two identical requests returned different text
  on both models. A rerun would give different answers.
- **Reasoning.** Both models reason before they answer. The endpoint
  returns the reasoning in a separate field, which the client drops: it is
  billed and counted in the output tokens, but it is not part of the answer
  the judge reads, and it is not sent back in later turns (the probe
  confirmed the endpoint accepts a tool-call turn without it). The reasoning
  effort is the endpoint's default.
- **Output cap.** 8,192 tokens per call, reasoning included, instead of the
  local agent's 2,048: reasoning shares the cap, and a cap sized for a model
  that does not reason could cut answers short.
- **Retries.** Rate limits, timeouts and server errors are retried up to six
  times with the client's capped backoff. Authentication and billing errors
  are not retried.

The probe that checked tool calls, sampling parameters, the seed and
streamed token usage sent twelve requests, six per model, none of them
with this project's questions. One dev question was then asked through the
agent with run 1's model, to check the client end to end. Neither model saw
a test question before its run.

## Order and stop rules

1. Run 1 answers all 30 questions. After the first three, its cost is
   projected from their token counts; the run continues only if the
   projection for both runs stays within the budget of $15.
2. Run 2 answers all 30 questions, under the same check.
3. Each run is judged afterwards, one at a time. No answers run overlaps a
   judge pass, so the judge's load on the laptop is not in any latency.

- An authentication or billing error stops a run; it is not resumed until
  the cause is known.
- A question whose model calls still fail after the retries is not
  recorded; the run stops and is resumed with `--resume`, which asks only
  the unrecorded questions. Every interruption is reported with the run.
- Each model runs once. No run is repeated or discarded to get another
  number.
- Nothing in the code, prompts or settings changes because of these runs'
  answers. A defect found by reading them is reported, not fixed and rerun.

## Reported

For each run, next to the local agent's rows, never in place of them:

- the four RAGAS means with 95% intervals and scored counts;
- paired differences against `20261029T133547Z-answers-test`;
- operations: fallbacks, iterations, cited answers, unverified citations,
  answers with a think tag;
- latency per question, median and 95th percentile;
- tokens per question (input, of which cache reads; output, of which
  reasoning), and cost per question: tokens times the list price above,
  every input token at the full input price, since no cache discount is
  assumed. The endpoint bills per thousand tokens, so its charge can differ
  slightly from this arithmetic.

## What these runs cannot show

- **A model, not a size.** The hosted models differ from `qwen3:4b` in
  more than parameter count: training, reasoning and context length all
  differ. A difference is a difference between these agents.
- **One run each, 30 questions.** As in the evaluation it extends, one
  question moves a mean by up to 0.033, and no run was repeated.
- **An 8B judge grading far larger models.** The judge was kept so the rows
  compare with each other; it is also the ceiling on what they can show. A
  small judge may not separate good answers from better ones, and no human
  grading calibrates it.
- **A test set already read.** The test set was run twice before, and the
  agent code was fixed after reading the first run's answers. These runs
  use that code, so they compare agents on the same code, not a held-out
  system.
- **Latency.** Hosted latency includes the network and the provider's
  queue; retrieval and reranking still run on the laptop's CPU. It does not
  compare with the local agent's latency as a property of the design.
