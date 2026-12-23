# The LangGraph agent on the test set: protocol

This protocol was committed before either run it describes started; the
results are added below it in a later commit, and nothing above the results
section changes after the first run starts. It extends
[docs/evaluation.md](evaluation.md), whose method it keeps.

## Question

Does moving the agent from the hand-written loop to a LangGraph state graph
([ADR 7](adr/0007-langgraph-state-graph.md)) change its answers, with the
model, the prompts, the retrieval and the judge held fixed?

## Held fixed

| | |
| --- | --- |
| Questions | `eval/questions/test.jsonl`, the 30 frozen test questions, sha256 `cf756655…b637d` |
| Corpus and index | `corpus/agent-papers.toml` (sha256 `47b39e26…a9e4`) and the same Chroma index on disk |
| Retrieval | `all-MiniLM-L6-v2` embedder, `ms-marco-MiniLM-L-6-v2` reranker, 512/64 chunks, 20 candidates reranked to 5 |
| Agent model | `qwen3:4b-instruct-2507-q4_K_M` on Ollama 0.23.4, digest `0edcdef34593`, the model and build of the reported run `20261029T133547Z-answers-test`; temperature 0.7, top-p 0.8, top-k 20, seed 0, output capped at 2,048 tokens, context 16,384 |
| Prompts, tools, budget | unchanged: three agent calls plus one fallback call, fetching disabled |
| Judge | `llama3.1:8b` on the same Ollama build, digest `46e0c10c039e`; temperature 0, seed 0; RAGAS 0.4.3 with the same four metrics |
| Intervals | percentile bootstrap over questions, 10,000 resamples, seed 0, paired over the questions both runs scored |

## Changed: the orchestration

| | run A | run B |
| --- | --- | --- |
| Agent code | the loop, commit `63c8753` (main before this change) | the state graph, the commit that adds this protocol |

## Order and stop rules

1. Run A answers all 30 questions, then run B, on the same laptop, with
   nothing else heavy running.
2. Each run is judged afterwards, A first; no answers run overlaps a judge
   pass.
3. Each run happens once. No run is repeated or discarded to get another
   number, and nothing in the code, prompts or settings changes because of
   these runs' answers.

## Reported

- the four RAGAS means for A and B with 95% intervals, and the paired
  differences B − A;
- the model-free retrieval measure of the [hosted-agent
  protocol](evaluation-hosted-agents.md#retrieval-during-the-run-model-free);
- operations: fallbacks and their reasons, iterations, cited answers,
  unverified citations;
- how many of the 30 answers are identical between A and B.

Run A against the reported run `20261029T133547Z-answers-test` is the same
loop on another day, so their difference is a floor for run-to-run
variation; B − A is read against it.

## What these runs cannot show

- **One run each, 30 questions.** One question moves a mean by up to 0.033.
- **Sampling.** The agent samples (temperature 0.7). Ollama honours the
  seed, so identical prompts on the same build should give identical
  answers, but nothing here proves that; a difference between A and B can
  come from sampling as well as from the orchestration.
- **Latency.** Both runs share a fanless laptop whose speed depends on its
  temperature; latency is reported, not compared.

## Results

Runs `20261222T204248Z-answers-test` (A, the loop, commit `63c8753`) and
`20261222T210149Z-answers-test` (B, the graph, commit `24fb88c`), on
2026-12-22, one after the other. Each recorded every question in one pass,
with no interruption or retry.

### Answers

The two runs are identical. On all 30 questions, run B's answer, retrieved
passages, citations, tool calls and their arguments, iterations, fallbacks,
prompt sizes and token counts equal run A's, character for character.

Run A in turn equals the reported run `20261029T133547Z-answers-test` on
every field that run recorded (it predates the per-question token count).
The floor for run-to-run variation that B − A was to be read against is
therefore zero on this build: Ollama samples deterministically from seed 0,
and the graph sends the model the same messages in the same order as the
loop did.

| run | fallbacks | mean iterations | cited answers | unverified citations | largest prompt | median latency |
| --- | --- | --- | --- | --- | --- | --- |
| A, loop | 0 | 2.93 | 28 of 30 | 0 | 7,037 tokens | 32.0 s |
| B, graph | 0 | 2.93 | 28 of 30 | 0 | 7,037 tokens | 35.5 s |

### Retrieval during the run

The passages are the same in all three runs, so the model-free measure is
the local agent's row in the [hosted-agent
results](evaluation-hosted-agents.md#retrieval-during-the-run-model-free):
a passage from a right paper on 29 of 30 questions, a passage holding an
evidence quote on 18, every evidence quote on 17.

### Judged scores

Judged one after the other on 2026-12-22 and 2026-12-23 (A in 2 h 21 min,
B in 2 h 20 min). The judge gave the two runs the same score on every
question and metric, and left the same two values unscored in each (context
recall on A10, faithfulness on C10, both after the 15-minute job timeout).
Means with 95% intervals; a count follows when fewer than 30 were scored:

| run | context precision | context recall | faithfulness | answer relevancy |
| --- | --- | --- | --- | --- |
| A, loop | 0.914 (0.850 to 0.967) | 0.809 (0.702 to 0.904), 29 | 0.775 (0.674 to 0.872), 29 | 0.693 (0.565 to 0.807) |
| B, graph | 0.914 (0.850 to 0.967) | 0.809 (0.702 to 0.904), 29 | 0.775 (0.674 to 0.872), 29 | 0.693 (0.565 to 0.807) |

The paired difference B − A is 0.000 on all four metrics, with intervals
of 0.000 to 0.000. Both rows equal the local agent's reported row, question
by question: the judge, too, is deterministic on this build.

### Departures

The project's tests (about 30 seconds each) and package installs ran
several times during both answers runs, on the same CPU as retrieval and
the agent model. This moves latency only; the answers are identical.
