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

## Results

Runs `20261208T094537Z-answers-test` (DeepSeek V4 Pro, commit `61afbc8`)
and `20261208T095719Z-answers-test` (Kimi K3.1 Pro, commit `9c37f9f`), both
judged by `llama3.1:8b` (digest `46e0c10c039e`), one after the other, after
both answers runs had ended. The local agent's row is run
`20261029T133547Z-answers-test`, unchanged. Both runs went as the protocol
says: every question was recorded in one pass, with no interruption and no
retry in either log, and the cost check after three questions projected
well under the budget. One departure from an idle laptop: the project's
test suite ran for about two minutes during the Kimi run, while retrieval
and reranking for its questions ran on the same CPU, so a few of its
latencies may include that load.

### Retrieval during the run, model-free

Whether the passages an agent retrieved while answering hold the answer,
by the same rule as the retrieval metrics: a passage from the right paper
holding at least 60% of an evidence quote (ADR 4). No judge is involved.

| agent | a passage from a right paper | a passage holding an evidence quote | every evidence quote retrieved | searches per question | passages per question |
| --- | --- | --- | --- | --- | --- |
| `qwen3:4b`, local | 29 of 30 | 18 of 30 | 17 of 30 | 1.13 | 5.5 |
| DeepSeek V4 Pro | **30 of 30** | 25 of 30 | 24 of 30 | 1.77 | 7.7 |
| Kimi K3.1 Pro | **30 of 30** | **28 of 30** | **27 of 30** | 1.93 | 8.5 |

Question by question against the local agent, retrieving an evidence
passage rises by 0.233 for DeepSeek (95% interval +0.100 to +0.400) and
0.333 for Kimi (+0.167 to +0.500), paired bootstrap over the 30 questions.
This is the clearest difference in these runs. The retriever is the same,
so it comes from how the agents search: DeepSeek ran more than one search
on 18 of the 30 questions and Kimi on 12, most of them (13 and 9) issued
together in the first call, where the local agent searched once on 26.
Kimi also read one paper whole with `summarize_paper` (C08), a tool the
other two never called.

### Answers (RAGAS)

Means over the questions the judge scored, with 95% intervals; a count
follows when fewer than 30 were scored.

| agent | context precision | context recall | faithfulness | answer relevancy |
| --- | --- | --- | --- | --- |
| `qwen3:4b`, local | 0.914 (0.850 to 0.967) | 0.809 (0.702 to 0.904), 29 | 0.775 (0.674 to 0.872), 29 | 0.693 (0.565 to 0.807) |
| DeepSeek V4 Pro | 0.926 (0.881 to 0.964) | 0.902 (0.815 to 0.976), 28 | 0.794 (0.696 to 0.878) | 0.680 (0.588 to 0.765), 29 |
| Kimi K3.1 Pro | 0.940 (0.906 to 0.969) | 0.824 (0.712 to 0.920), 29 | 0.844 (0.762 to 0.917) | 0.565 (0.480 to 0.642) |

Change against the local agent, question by question over the questions
both runs scored (the count follows each interval):

| metric | DeepSeek V4 Pro | Kimi K3.1 Pro |
| --- | --- | --- |
| context precision | +0.012 (−0.038 to +0.063), 30 | +0.026 (−0.025 to +0.086), 30 |
| context recall | +0.072 (−0.028 to +0.171), 28 | +0.014 (−0.118 to +0.135), 29 |
| faithfulness | +0.011 (−0.118 to +0.134), 29 | +0.063 (−0.070 to +0.194), 29 |
| answer relevancy | −0.037 (−0.134 to +0.067), 29 | **−0.128 (−0.246 to −0.006), 30** |

Seven of the eight judged differences cannot be told apart from zero. The
model-free measure and the judge disagree about retrieval: the hosted
agents retrieve an evidence passage on 7 and 10 more questions, yet the
judge's context recall and precision rise by less than their intervals.
The judge was already found to credit passages that cannot hold the answer
([known defects](evaluation.md#the-judge-credits-passages-that-cannot-hold-the-answer-open)),
which would hide a gain of this kind; these runs do not test that
explanation.

The eighth is a drop: Kimi's answer relevancy is 0.128 below the local
agent's, with an interval that ends just below zero. Its answers score
more than 0.2 lower on 13 questions and more than 0.2 higher on 4. Read
per question, a drop need not mean a worse answer. On the four largest
(D06, A04, C04, A08), Kimi's answer states what the reference answer says
and cites the right paper; on A04 both answers name self-consistency and
the same hypothesis and cite the same passage, and Kimi's scores 0.40
against 0.92. The dev set showed the
same metric falling on an answer that restated the reference answer
([dev answers](evaluation.md#answers-dev-set)). Kimi's answers are also
formatted differently: 29 of 30 use bold text and 16 use lists, against 3
and 4 for the local agent. Answer relevancy scores an answer by how
closely the questions the judge generates from it match the question asked;
whether the formatting or the length moves that is not something these
runs test. With eight comparisons, one interval excluding zero by chance
alone would not be unusual. The drop is reported as measured, and only
human grading could say whether Kimi's answers address the questions less
well.

Both hosted agents score zero on answer relevancy once (A05, where the
answer says the passages do not hold it), against five times for the local
agent, but their other answers score lower on average (0.704 for DeepSeek,
0.584 for Kimi, 0.832 for the local agent).

The judge timed out on context recall for A10 in all three runs, and for
C10 in the DeepSeek run, and returned output it could not parse for
DeepSeek's answer relevancy on B10; all are left out of the means.

| agent | fell back | model calls per question | answers with a verified citation | unverified citations | think tags | answer length | longest prompt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3:4b`, local | 0 | 2.93 | 28 of 30 | 0 | 0 | about 730 characters | 7,037 tokens |
| DeepSeek V4 Pro | 2 | 2.17 | 29 of 30 | 0 | 0 | about 680 | 11,778 |
| Kimi K3.1 Pro | 1 | 2.10 | 29 of 30 | 0 | 0 | about 770 | 17,537 |

Every fallback reached the three-call budget while the agent was still
searching: DeepSeek on A05 and A08, Kimi on A05. A08's fallback answer
cites its passages. On A05 all three agents end by saying the passages do
not hold the answer and cite nothing, the hosted ones after four and eight
searches.

### Cost and latency per question

| agent | input tokens | of which cache reads | output tokens | of which reasoning | cost per question | median latency | 95th percentile |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3:4b`, local | — | — | — | — | no per-token charge | 33 s | 61 s |
| DeepSeek V4 Pro | 9,818 | 4,386 | 581 | 278 | **$0.0153** | **5.8 s** | 12.2 s |
| Kimi K3.1 Pro | 9,288 | 2,688 | 1,003 | 628 | $0.0286 | 17.5 s | 37.1 s |

Tokens are means per question over every model call the question caused.
Cost is those tokens at the endpoint's list price, every input token at the
full price; the 30 questions came to $0.46 for DeepSeek and $0.86 for Kimi.
The most expensive question cost $0.038 and $0.080. The local run recorded
no token counts, since this branch added them. The local agent ran on an
M2 laptop; the hosted latencies include the network and the provider's
queue, so they compare agents as run here, not designs.

### In short

- With the same code, retriever and budget, both hosted agents retrieved
  the evidence more often than the local agent (25 and 28 of 30 questions
  against 18), answered in a median of 5.8 s and 17.5 s against 33 s, and
  cost $0.015 and $0.029 per question at list price.
- The judge does not separate their answers from the local agent's on
  context precision, context recall or faithfulness, and scores Kimi's
  lower on answer relevancy, although on its four largest drops the
  answer says what the reference answer says.
- One run each on 30 questions, judged by an 8B model
  ([what these runs cannot show](#what-these-runs-cannot-show)).
