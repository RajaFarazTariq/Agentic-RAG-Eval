# Agentic-RAG-Eval

An agentic RAG assistant for Pakistani university and HEC regulations, built with LangGraph and small open models (Qwen3-4B and Qwen3-8B), and evaluated step by step against simpler systems on a hand-built test set of 100 questions.

**Demo:** [watch a 1½-minute recording of the live demo and browse every official test-set answer](https://huggingface.co/spaces/RajaFarazTariq/agentic-rag-eval), with the judge's verdict, the steps each system took and the passages it read. To ask your own question, run the live demo on the laptop or on Kaggle's free GPUs (see [Quick start](#quick-start-windows-python-314)).

**Technical report:** [report/report.pdf](report/report.pdf), five pages: the data, the five systems, the evaluation, the results and the failure analysis, with references to related work.

[![The live demo answering a two-part question with system 5 and Qwen3-8B: the grader finds a part missing, the system rewrites its search and searches again, then answers with page citations and checks every claim. Click to watch the recording.](assets/demo_poster.jpg)](https://huggingface.co/spaces/RajaFarazTariq/agentic-rag-eval)

## The problem

Students in Pakistan must follow rules spread over long PDFs: HEC's national policies and each university's own handbooks, which often differ on the same point, such as a minimum CGPA or a refund deadline. Asked such questions without the documents, Qwen3 answered 5 to 9 of 100 correctly and gave a confident figure for every question the documents cannot answer. This project measures how far retrieval, and then agentic steps (grading the passages, searching again, checking the answer), take a small open model that runs on a free GPU, and what each step costs.

## Results at a glance

| System | What it adds | Qwen3-4B | Qwen3-8B | Time per answer |
|---|---|---|---|---|
| 1. LLM only | answers from memory, no documents | 5% | 9% | 5–7 s |
| 2. Vanilla RAG | the 3 closest chunks | 75% | 77% | 3–3.5 s |
| 3. + reranker | the best 3 of 20, by a cross-encoder | **86%** | 84% | 3–3.5 s |
| 4. + grading and rewriting | grade the passages, search again for what is missing | 82% | 84% | 6–7.5 s |
| 5. + routing and answer checking | route the question, check every claim of the answer | 85% | **85%** | 9–11 s |

Accuracy on the 100 test questions (refusing an unanswerable question counts as correct), graded by `openai/gpt-oss-120b`; time per answer on Kaggle's T4 GPUs.

- **Retrieval matters most.** Accuracy rises from 5–9% without documents to 75–77% with the 3 closest chunks, and the reranker gives the clearest gain (13 questions gained and 2 lost with Qwen3-4B, p = 0.007).
- **The agentic steps help where they were aimed, but not overall.** Systems 4 and 5 answer more multi-hop questions (10 → 13 of 20 with Qwen3-8B) and make fewer unsupported claims (91% → 97% faithful with Qwen3-8B), but lose about as much elsewhere: their 82–85% is within chance of the reranker's, at 1.4 to 3.5 more model calls and 3 to 8 s more per question.
- **What still fails:** a source page that the search never found or the grader dropped (8 and 6 of system 5's 15 failures per model), and passages misread (4 per model). See [Failure analysis](#failure-analysis).
- **The grades were checked by hand:** on 40 of the judge's verdicts, the author and the judge agree on correct against not correct for all 40.

## How it works

![Indexing, once per document: PDFs are read and cleaned, chunked, embedded with BGE-M3 and saved in a Chroma index. Answering, for each question: the question is embedded, the 3 closest chunks are retrieved, Qwen3 answers only from them, and its citations become document and page references.](assets/rag_pipeline.svg)

1. **Read:** PyMuPDF extracts the text of every page. The text is normalized, so typographic ligatures like "ﬁ" become plain "fi" and search still matches.
2. **Chunk:** each page is split into 200-word chunks that overlap by 40 words. Every chunk keeps its document name and page number.
3. **Embed and store:** BGE-M3 turns each chunk, with its document's title in front, into a vector of 1,024 numbers that captures its meaning. The stored text stays the plain chunk. The vectors are saved in a Chroma index on disk, with a manifest recording the exact model version and chunk settings used.
4. **Retrieve:** the question is embedded the same way, and the chunks closest in meaning (cosine similarity) are returned.
5. **Answer:** the LLM (Qwen3, 4B or 8B) is instructed to answer only from those chunks and to cite each one by its number, like `[2]`. The code then turns each number into its source, `[document, p. N]`: a short number is easier for a small model to copy correctly than a long document name. If the chunks don't contain the answer, it should reply "I couldn't find this in the documents."

**Reranker:** the third system retrieves the 20 closest chunks instead of 3. A cross-encoder (BGE-reranker-v2-m3) then reads the question together with each of them, and only the 3 it scores best go to the LLM.

![The agentic graph of systems 4 and 5. A question is first routed: an off-topic message gets a short direct reply. Otherwise the graph searches the 20 closest chunks, the reranker keeps the best 3, and Qwen3 grades them. If something is missing, it rewrites the search and searches again (at most 2 searches); if nothing relevant is found after the last search, it refuses. Qwen3 then answers from the kept passages and checks every claim; a claim that is not backed makes it answer again (at most 2 answers). Routing, the direct reply and the check are in system 5 only.](assets/agentic_graph.svg)

**Document grading and query rewriting:** the fourth system is a LangGraph graph (`src/graph.py`). After the reranker, the LLM grades the passages: it keeps the relevant ones and says whether together they answer the whole question. If something is missing, it writes a search query for the missing part, and what that search finds is graded and added (at most 2 searches). If nothing relevant is found, it refuses. This targets questions whose facts sit on two pages, where one search often finds only one of them. Its grading reply is JSON in a fixed form, enforced by the model server where it supports structured outputs and checked by the code either way.

**Answer checking:** the fifth system adds one step to the graph. After the answer is written, the LLM checks it against the passages it was written from and lists every claim they do not back: a figure that differs, or a conclusion that does not follow, such as a day placed in the wrong refund period. If it lists any, the answer is written again in the same conversation, with those claims and the check's reason (at most 2 answers). The second answer is kept even if it still fails the check, because the checker is the same small model and can be wrong. A refusal is not checked. The check's reply is JSON in a fixed form, like the grading's.

**Question routing:** the fifth system also starts with one more step. Before any search, the LLM decides whether the message is about university and HEC rules at all. A greeting, small talk or a general-knowledge question gets a short reply without a search, followed by a fixed note that the reply is not from the documents and what the assistant is for. Anything about education goes to the documents, even a university they don't cover (which is then refused), and so does every message the router is unsure about or whose reply is unusable. The routing reply is JSON in a fixed form, like the grading's.

## Evaluation

`data/eval/dev.jsonl` holds 15 development questions (factual, multi-hop, table, unanswerable and paraphrased), each with its reference answer and the exact evidence text, document and page it comes from. A test checks that every evidence quote appears on its stated page. The dev set is for testing and tuning; the separate test set is kept for scored runs only.

`data/eval/questions.jsonl` is the 100-question test set, in the same format:

| Type | Questions | What it tests |
|---|---|---|
| Factual | 40 | One fact from one page |
| Multi-hop | 20 | Two facts from two pages or two documents, combined or compared |
| Table | 15 | A row of a table: the link between its columns |
| Unanswerable | 15 | Not in any document: the right answer is to refuse |
| Paraphrase | 10 | Worded differently from the document, sometimes with a small calculation |

Every one of the 42 documents is used, at most 6 times as a main source. Each question names its institution or document, so it has one right answer: several universities, chapters and programmes have different rules for the same topic. Tests check the type mix, that every evidence quote is on its stated page, that every document is covered, and that no question repeats the dev set. Every question was then checked against its source pages a second, independent time (table questions against the printed table), and all 42 documents were searched to confirm that no document answers the unanswerable ones; this led to 8 corrections, mostly narrowing a question's scope. The test set is frozen: it is used only for scored runs and is never tuned on.

`data/eval/routing.jsonl` checks the router of system 5, and is not graded: 10 messages that are not about education (a greeting, thanks, arithmetic, general knowledge, programming, the weather in Lahore), which should get a direct reply, and 5 education questions that no document covers (Harvard's fees, Oxford's admissions, grade 5 in Punjab schools...), which should still be searched and then refused. A test checks that none of them is one of the router's own prompt examples.

`python -m scripts.check_retrieval` shows, for each dev question, at what rank retrieval returns the source page (search only, no LLM). With `--rerank` it also re-orders the top 20 results with the reranker and shows each source page's rank before and after (the first run downloads the reranker, about 2.3 GB).

`python -m scripts.check_answers` tests the LLM as a reader, without search: each dev question comes with the chunks holding its evidence plus distractor chunks from other documents (unanswerable questions get distractors only). It reports whether each answer cites the right page, refuses when it should, and how fast the model writes. Add `--json answers.json` to save every answer.

**Comparing models on a free GPU:** `notebooks/kaggle_compare_llms.ipynb` serves Qwen3.5 4B and 9B and Qwen3 4B and 8B one after another with [vLLM](https://docs.vllm.ai) on Kaggle's 2 x T4 GPUs and runs the same answer check on each (`scripts/compare_llms.py`), with thinking switched off through `llm.extra_body`.

**Grading with a judge:** `src/judge.py` asks a second, stronger model two questions about each answer: does it match the reference answer (correct, partial or incorrect), and is every claim in it backed by the passages it was given (supported or unsupported)? Clear-cut cases need no judge: refusing an unanswerable question is correct, and refusing an answerable one is incorrect. The judge is `openai/gpt-oss-120b` on [Groq](https://groq.com). Its weights are public, so the same judge can be rerun later, and it is not a Qwen model, since models tend to favour answers that sound like their own. It needs a Groq API key in the `GROQ_API_KEY` environment variable; this PowerShell line stores one for your Windows user without showing it:

```powershell
$k = Read-Host "Paste the Groq key" -AsSecureString; [Environment]::SetEnvironmentVariable("GROQ_API_KEY", [System.Net.NetworkCredential]::new("", $k).Password, "User")
```

`python -m scripts.judge_answers answers.json --labels labels.jsonl` grades a saved answer check and reports how often the judge agrees with hand labels.

**Running an evaluation** takes two steps, so answering can run on a GPU and grading anywhere:

```powershell
python -m scripts.run_system --system vanilla_rag --questions test --out results/test/vanilla_rag.json
python -m scripts.grade_run results/test/vanilla_rag.json
```

The first saves every answer with the passages the model was shown, its time, and its model calls and tokens. The second grades every answer and prints the summary, overall and per question type: accuracy (refusing an unanswerable question counts as correct), refusals of unanswerable questions, wrong refusals of answerable ones, faithfulness, context recall (were the source pages retrieved?), citation accuracy, and time and model calls per question. Both save after every question, and `--resume` continues one that was cut off (by a rate limit, for example). `python -m scripts.results_table` then prints the tables below from every graded run, marking any run whose grading is unfinished, and `python -m scripts.results_charts` redraws the two charts in `assets/`. Systems so far: `llm_only`, `vanilla_rag`, `rerank_rag`, `graded_rag` (system 4) and `agentic_rag` (system 5); the run file of a graph system also saves each step the graph took. Without `--questions test` the dev set is used, for trying things out; `--questions routing` runs the router's check set.

**Official runs on a free GPU:** `notebooks/kaggle_official_runs.ipynb` builds the index on Kaggle's GPU, then serves Qwen3-4B (one T4) and Qwen3-8B (split over two) with vLLM and answers the test set (or the dev set, to try a new system first) with the chosen systems (`scripts/official_runs.py`: thinking off, answers capped at 512 tokens, temperature 0). The reranker runs on the second GPU while vLLM serves: Qwen3-4B leaves it free, and Qwen3-8B, spread over both, takes 85% of each GPU's memory instead of 90% to make room (with one question at a time this only changes vLLM's cache size). The downloaded answer files are then graded with `scripts.grade_run`, so the judge's key never goes to Kaggle.

## Results

The 100-question test set, answered on Kaggle's 2 x T4 GPUs (vLLM 0.34.0, float16, thinking off, temperature 0) and graded by `openai/gpt-oss-120b`. Every answer, the passages it was given and its grades are in `results/test/`; `python -m scripts.results_table` rebuilds these tables from them, and `python -m scripts.results_charts` the charts.

![Accuracy with its 95% interval, and mean seconds per answer, for each of the 5 systems with Qwen3-4B and Qwen3-8B. Retrieval lifts accuracy from 5-9% to 75-77% and the reranker to 84-86%; the two agentic systems stay at 82-85% while taking 6 to 11 s per answer instead of about 3 s. The intervals of systems 3, 4 and 5 overlap almost completely.](assets/results_accuracy_time.svg)

Each accuracy comes with its 95% interval (Wilson score): with 100 questions, 86 correct answers could come from a system whose true accuracy is anywhere from about 78% to 91%.

| System | Model | Accuracy | 95% interval | Answerable: correct | Unanswerable: refused | Answerable: wrongly refused | Faithfulness | Context recall | Cites a source page | Time per answer |
|---|---|---|---|---|---|---|---|---|---|---|
| LLM only | Qwen3-4B | **5%** | 2–11% | 6% | 0% | 0% | - | - | - | 4.7 s |
| LLM only | Qwen3-8B | **9%** | 5–16% | 11% | 0% | 0% | - | - | - | 6.7 s |
| Vanilla RAG | Qwen3-4B | **75%** | 66–82% | 72% | 93% | 9% | 82% | 87% | 95% | 3.4 s |
| Vanilla RAG | Qwen3-8B | **77%** | 68–84% | 76% | 80% | 6% | 89% | 87% | 91% | 3.1 s |
| RAG + reranker | Qwen3-4B | **86%** | 78–91% | 86% | 87% | 5% | 93% | 92% | 96% | 3.5 s |
| RAG + reranker | Qwen3-8B | **84%** | 76–90% | 86% | 73% | 2% | 91% | 92% | 95% | 3.0 s |
| + grading and rewriting | Qwen3-4B | **82%** | 73–88% | 84% | 73% | 2% | 90% | 91% | 94% | 7.4 s |
| + grading and rewriting | Qwen3-8B | **84%** | 76–90% | 87% | 67% | 1% | 94% | 92% | 92% | 6.1 s |
| + routing and answer checking | Qwen3-4B | **85%** | 77–91% | 86% | 80% | 2% | 93% | 91% | 94% | 11.1 s |
| + routing and answer checking | Qwen3-8B | **85%** | 77–91% | 88% | 67% | 1% | 97% | 92% | 93% | 9.3 s |

Correct answers by question type:

| System | Model | Factual (40) | Paraphrase (10) | Table (15) | Multi-hop (20) | Unanswerable (15) |
|---|---|---|---|---|---|---|
| LLM only | Qwen3-4B | 1 (+3 partial) | 3 (+2 partial) | 1 | 0 | 0 |
| LLM only | Qwen3-8B | 5 | 1 (+2 partial) | 2 (+1 partial) | 1 | 0 |
| Vanilla RAG | Qwen3-4B | 38 (+1 partial) | 7 | 10 (+1 partial) | 6 | 14 |
| Vanilla RAG | Qwen3-8B | 38 (+1 partial) | 7 | 13 | 7 (+3 partial) | 12 |
| RAG + reranker | Qwen3-4B | 39 (+1 partial) | 10 | 14 | 10 (+1 partial) | 13 |
| RAG + reranker | Qwen3-8B | 39 (+1 partial) | 10 | 14 | 10 (+2 partial) | 11 |
| + grading and rewriting | Qwen3-4B | 38 (+1 partial) | 10 | 13 (+1 partial) | 10 (+1 partial) | 11 |
| + grading and rewriting | Qwen3-8B | 38 (+1 partial) | 10 | 14 | 12 (+2 partial) | 10 |
| + routing and answer checking | Qwen3-4B | 38 (+1 partial) | 10 | 14 | 11 (+2 partial) | 12 |
| + routing and answer checking | Qwen3-8B | 38 (+1 partial) | 10 | 14 | 13 (+3 partial) | 10 |

![The share of each question type answered correctly, system by system, for Qwen3-4B and Qwen3-8B. Factual questions jump to about 95% with retrieval and stay there; paraphrase and table questions reach 93-100% with the reranker; multi-hop questions rise further with systems 4 and 5, to 55% (Qwen3-4B) and 65% (Qwen3-8B); unanswerable questions refused fall after vanilla RAG.](assets/results_by_type.svg)

Pairs of systems with the same model, on the same questions. Gained: right only with the second system; lost: right only with the first. The p-value (exact McNemar test) is the chance of a split at least this uneven if the two systems were equally good:

| From → to | Model | Questions gained | Questions lost | p (exact McNemar) |
|---|---|---|---|---|
| LLM only → Vanilla RAG | Qwen3-4B | 71 | 1 | < 0.001 |
| LLM only → Vanilla RAG | Qwen3-8B | 68 | 0 | < 0.001 |
| Vanilla RAG → RAG + reranker | Qwen3-4B | 13 | 2 | 0.007 |
| Vanilla RAG → RAG + reranker | Qwen3-8B | 10 | 3 | 0.09 |
| RAG + reranker → + grading and rewriting | Qwen3-4B | 2 | 6 | 0.29 |
| RAG + reranker → + grading and rewriting | Qwen3-8B | 3 | 3 | 1.00 |
| + grading and rewriting → + routing and answer checking | Qwen3-4B | 3 | 0 | 0.25 |
| + grading and rewriting → + routing and answer checking | Qwen3-8B | 1 | 0 | 1.00 |
| RAG + reranker → + routing and answer checking | Qwen3-4B | 2 | 3 | 1.00 |
| RAG + reranker → + routing and answer checking | Qwen3-8B | 3 | 2 | 1.00 |

- **Without documents, the models invent answers.** Both answered all 15 unanswerable questions with confident figures, and different ones: asked how many days a university has to pay out a refund under HEC's policy (the policy sets no such deadline), Qwen3-4B said 60 and Qwen3-8B 15. (The LLM-only prompt has no refusal instruction, since there is nothing to check against, so this is how a plain chatbot behaves.)
- **Retrieval matters far more than model size:** it lifts accuracy from 5% to 75% (4B) and from 9% to 77% (8B), and factual questions from 1 and 5 to 38 of 40.
- **What the bigger model adds:** both sizes see exactly the same passages, so the difference is reading. Qwen3-8B answered 4 more questions correctly than Qwen3-4B (3 of them table questions) and none fewer, and fewer of its answers made unsupported claims (89% vs 82% faithful). It also refused fewer unanswerable questions (12 vs 14 of 15).
- **The reranker lifts accuracy to 86% with Qwen3-4B (from 75%) and 84% with Qwen3-8B (from 77%).** Both models see better passages: the answerable questions whose passages miss a source page fall from 17 to 10, and context recall rises from 87% to 92%. The gains are in the harder question types: paraphrase 7 → 10 for both models, table 10 → 14 (4B) and 13 → 14 (8B), multi-hop 6 → 10 (4B) and 7 → 10 (8B). Fewer answers make unsupported claims (faithfulness 82% → 93% for 4B, 89% → 91% for 8B). With the same passages, the two models now answer the same share of answerable questions (86%); Qwen3-4B's lead comes from refusing two more unanswerable ones. Reranking adds about 0.3 s per question on a T4, and the time per answer stayed about the same.
- **A closer passage can also mislead.** With vanilla RAG, both models refused to give the weight of FAST-NUCES's admission test for undergraduate admission, which the documents don't state. The reranker moved a page of the MS handbook, where the test counts 50%, from rank 8 to rank 2, and both models then answered 50% for undergraduates, citing the undergraduate rules. Unanswerable questions refused fell from 14 to 13 (4B) and from 12 to 11 (8B). Checking that a passage really answers the question is the job of document grading.
- **Multi-hop questions are the weak spot** (6 and 7 of 20 with vanilla RAG, 10 for both models with the reranker). Their facts sit on two pages, often in two documents, and the top 3 passages often miss one. With vanilla RAG, context recall is 65% for multi-hop questions against 100% for factual ones, and of the 17 answerable questions whose passages missed a source page, 16 were answered wrongly by both models. The reranker brings multi-hop recall to 72.5%, but 9 of the 10 questions whose passages still miss a page are multi-hop, and both models got 9 of those 10 wrong: one search for a two-part question often finds only one part. That is the target for query rewriting.
- **Unsupported answers are mostly real errors,** such as a FAST-NUCES rule attributed to a page of NUST's handbook. That is the target for the hallucination check.
- **The agentic systems did not beat the reranker overall.** Grading and rewriting (system 4) scored 82% with Qwen3-4B and 84% with Qwen3-8B, against the reranker's 86% and 84%; adding routing and answer checking (system 5) gave 85% with both. They help where they were aimed, on multi-hop questions and unsupported claims, and lose about as much elsewhere. They also cost more: about 2.4 model calls and 6 to 7.5 s per question for system 4, and 4.5 calls and 9 to 11 s for system 5, against 1 call and 3 to 3.5 s for the reranker. Qwen3-8B with system 5 answered the most answerable questions correctly (88%) and made the fewest unsupported claims (97% faithful).
- **The second search finds missing pages when the grader notices the gap.** Of the 10 answerable questions whose reranked passages missed a source page, system 4's second search brought every source page to the answer step for 3 (Qwen3-4B) and 4 (Qwen3-8B); for the others a source page was still missing. Multi-hop context recall rose from 72.5% to 77.5% (Qwen3-4B) and 82.5% (Qwen3-8B), and multi-hop questions answered correctly rose from 10 to 11 and 13 with system 5. Asked how much of the security deposit Habib University and LUMS refund, the reranker found only LUMS's page, and Qwen3-4B said Habib's rule was not in the documents. System 4's grader named the missing part, the rewritten query found Habib's page, and the answer was right (100% at both).
- **The grader sometimes drops the right passage.** For 3 (Qwen3-4B) and 4 (Qwen3-8B) answerable questions, the reranker had shown the source page and the grader did not keep it. Asked what refund a student is owed when HEC withdraws a university's distance-learning recognition, both models' graders kept the general refund page and dropped the page with the rule (three times the tuition fee): Qwen3-4B then refused, and Qwen3-8B gave the general refund rule. Both had answered correctly with the reranker. It is the only factual question either model lost.
- **The answer check fixed some answers and broke none.** Up to the check, systems 4 and 5 took exactly the same steps on every question, so every difference comes from the check. It flagged 9 of Qwen3-4B's answers and 10 of Qwen3-8B's. With Qwen3-4B, three rewritten answers became correct: a C- described as "Low Pass" instead of "Marginal Pass", an endowment fund of Rs. 15 million called "2 times" Rs. 5 million, and the LUMS single-room hostel fee, where system 4 had given the double-room fee as the single-room one and system 5 refused. One more became partly right. With Qwen3-8B, two wrong answers became partly right and none fully. The 6 correct answers it flagged stayed correct after the rewrite, and no answer that system 4 got right was lost. Faithfulness rose from 90% to 93% (Qwen3-4B) and from 94% to 97% (Qwen3-8B). The check still passes some mistakes: Qwen3-4B placed a UET Lahore student with 40 credit hours "likely in their third year or beyond" (the rules make that the second year) and gave a limit of 20 credit hours instead of 18.
- **Unanswerable questions: fewer refusals by the rule, mostly in wording.** An unanswerable question counts as refused only when the answer contains the refusal sentence. Systems 4 and 5 met that rule less often: 13, 11 and 12 of 15 for systems 3, 4 and 5 with Qwen3-4B, and 11, 10 and 10 with Qwen3-8B. Read by hand, most of the misses say in their own words that the figure is not given ("The exact amount is not specified in the provided context.") or answer around the question without giving a figure. With system 5, one answer per model stated a wrong figure, against 1 (Qwen3-4B) and 2 (Qwen3-8B) with the reranker. That one is the FAST-NUCES admission-test weight described above: document grading kept the MS handbook's page in all four runs, so it did not catch it. The grades stay as the rule gives them, since the rule was fixed before the test.
- **The router sent all 100 test questions to the documents** with both models, so on this test set it only adds a model call. Its handling of off-topic messages is in the development findings below.
- **Differences this small are within chance.** Systems 3, 4 and 5 differ by at most 4 questions out of 100, and their 95% intervals overlap almost completely. In the paired comparisons above, none of these differences is significant: the smallest p-value is 0.25 (Qwen3-4B, system 5 against system 4: 3 questions gained, none lost). The reranker's gain over vanilla RAG is clear with Qwen3-4B (13 questions gained, 2 lost, p = 0.007) but not with Qwen3-8B (10 and 3, p = 0.09).

The grades are the judge's own, not edited by hand. The judge is not perfectly consistent: Qwen3-8B gave word for word the same answer to the IBA Karachi and BZU guest question with systems 4 and 5, and the judge graded it partial once and correct once. That one verdict is all of system 5's one-question lead over system 4 with Qwen3-8B.

**Checking the judge by hand.** `python -m scripts.hand_check sheet` draws a fixed random sample of the correctness verdicts the judge gave on the four RAG systems' test answers (one answer per question for each verdict, with more than their share of the rarer partial and incorrect verdicts) and writes a sheet that shows each question, its reference answer and the system's answer, but not the judge's verdict. The author checked the 40 answers drawn against their reference answers (`results/test/hand_check/labels.jsonl`, with a note on each), and `python -m scripts.hand_check report results/test/hand_check/labels.jsonl` compares them with the judge:

| The judge said | Answers checked | The author agrees |
|---|---|---|
| Correct | 16 | 16 |
| Partial | 9 | 7 |
| Incorrect | 15 | 11 |
| All | 40 | **34** |

On correct against not correct, which is all that accuracy counts, the author and the judge agree on all 40 answers, so no accuracy above changes. Weighted by how often the judge gives each verdict (86% of its verdicts are correct, 4% partial and 10% incorrect), the agreement is 96%. All 6 disagreements are between partial and incorrect, in both directions: twice the judge called an answer partial although one of its parts contradicts the reference ("Low Pass" for "Marginal Pass"), and four times it called an answer incorrect although it only said that one part was not in the documents. The judge is therefore not consistent at that boundary, which moves the partial counts in the type table but not the accuracy. The check covers correctness; the support check was tested on planted mistakes before the official runs (see *Checking the judge* below).

## Failure analysis

Every answer of system 5 that the judge did not grade correct (15 per model) was read with its passages and graph steps and given one main cause. The labels and a note on each are in `results/test/failure_analysis.csv`.

| Cause | Qwen3-4B | Qwen3-8B | Example |
|---|---|---|---|
| The search never found a source page | 6 | 4 | The FAST-NUCES page was never found, and Qwen3-4B gave NUST's minimum CGPA (3.00) as FAST-NUCES's |
| The grader dropped a source page that the search had found | 2 | 2 | Without the page that makes 40 credit hours the second year, both models applied the third-year limit (20 instead of 18) |
| The model misread a passage it was shown | 4 | 4 | Both models read 67% as the 70-74% row of IIUI's grading table (B, 3.00) instead of 65-69% (C+, 2.50) |
| Unanswerable: gave a figure from a passage about another case | 1 | 1 | The 50% weight of the admission test for MS admissions, given for undergraduates |
| Unanswerable: gave no figure, but did not use the refusal sentence | 2 | 4 | "The exact amount is not specified in the provided context." |

- **Retrieval is still the biggest cause:** the search or the grader lost a source page in 8 of Qwen3-4B's 15 failures and 6 of Qwen3-8B's. All 10 search misses are multi-hop questions, and in every one the missing page belongs to an institution the question names. When a part was missing, the model said so or refused in 5 of the 10 cases and silently left it out in 1; in the other 4 it filled the gap from another document, such as NUST's rule given as FAST-NUCES's.
- **Misreading is the second cause, with 4 failures for each model.** Both models misread the IIUI grading table and both left out the second condition of NUST's degree rule (at least a C+ in project work). The others: a difference of one year called two years, a CGPA placed in the wrong grade band, a rule overlooked in a passage that was shown (so the answer was a refusal), and a LUMS admission-fee refund given for the admission security. The answer check passed 6 of these 8 answers and did not check the refusal; on the eighth it flagged the mistake, but the rewrite kept it. The checker is the same small model, so it can repeat the reader's mistake.
- **Unanswerable questions:** 6 of the 8 failures give no figure but do not use the refusal sentence, and 5 of those say in their own words that the figure is not given. Only the FAST-NUCES question drew a wrong figure, from both models.
- **The judge:** none of the 30 verdicts looked wrong under the grading rules. The hand check above, which also covers answers graded correct, found the judge inconsistent only between partial and incorrect.

What would address each cause: searching each institution the question names within that institution's own documents, and keyword search next to the meaning search (search misses); letting the grader add passages but not remove the reranker's top 3 (grader drops: all 4 dropped pages were in it); reading tables as rows and computing comparisons in code (misreading); and having the answer step return a refusal flag in JSON instead of a sentence, so wording cannot hide a refusal (own-words refusals).

## Limitations

- **A small test set.** With 100 questions, the 95% intervals of the RAG systems are 13 to 16 points wide, so differences of a few questions between systems 3, 4 and 5 cannot be told apart from chance, and each question type has only 10 to 40 questions.
- **The test set has now been studied.** The failure analysis read every answer system 5 got wrong, so a change made to fix those answers can no longer be measured fairly on these 100 questions: it needs new ones.
- **One writer, one collection, one language.** All 115 questions and reference answers come from a single writer, over 42 English documents from HEC and 11 Pakistani universities, and every question names its institution or document. Real students would also ask in Urdu or Roman Urdu, often without naming the university, and the results may not carry over to other kinds of documents.
- **One judge.** Every grade comes from `openai/gpt-oss-120b`. It was checked on 60 answers with known grades and on 40 test verdicts by hand, and it is not consistent between partial and incorrect; its support verdicts were checked only on 53 of the 60 development answers (refusals get none). A second judge from another model family would show how much the grades depend on the judge.
- **A strict refusal rule.** An unanswerable question counts as refused only when the answer contains the refusal sentence. The rule was fixed before the test and kept, so 6 of system 5's 8 failures on unanswerable questions count as answers although they give no figure.
- **Small models in one setup.** Qwen3 4B and 8B with thinking off, temperature 0 and float16 on T4 GPUs. A larger model, or thinking switched on, could change how much the agentic steps help, and the times hold for this hardware only.
- **One question at a time, from a fixed snapshot.** The system does not use the earlier turns of a conversation, and it answers from the documents as they were downloaded in 2026, so a rule changed later is not seen.

## Future work

**Next: questions in Urdu and Roman Urdu.** Students in Pakistan often ask in Urdu, or in Roman Urdu (Urdu written in English letters, with no fixed spelling), while the rules are written in English. A follow-up project will test whether this pipeline still finds the right pages and answers correctly when the question and the documents are in different languages. BGE-M3 embeds many languages in one space, so the same index can be searched first; then the grader, the answer check and the citations can be tested across languages. This needs a new test set of questions written in Urdu and Roman Urdu, not only translated.

**Fixes for the measured failures.** Each change below targets a failure found above, and will be measured on a new test set written before any run, not on the current one.

- **Search each named institution in its own documents** (all 10 search misses of system 5 were pages of an institution the question names), and **add keyword search (BM25) next to the meaning search**, for exact terms such as "Schedule-I" or a section number.
- **Let the grader add passages but never remove the reranker's top 3** (all 4 pages it dropped were among them).
- **Read tables as rows with their column names, compute comparisons in code, and check that every part of the question is answered** (the 8 misreadings).
- **Return the refusal as a field in JSON** instead of a sentence, and have the grader check that a passage is about the same case (for example undergraduate, not MS admissions).

**Broader checks.**

- **A larger, fresh test set:** 300 to 500 questions written before any run, partly by a second writer, including questions that do not name the institution.
- **A second judge** from another model family, and a hand check of the support verdicts.
- **A stronger reader as a ceiling:** the same pipeline with a large model, to show how much of the gap the agentic steps close for a small one, with the cost per answer.
- **A bigger collection** of about 200 documents, to see how accuracy falls as there are more pages to search.
- **Other fields:** the same pipeline and evaluation could run over medical guidelines and laboratory reference texts, where answers must cite their source and refuse when it is missing. Images such as X-rays would need a multimodal model, and any medical use would need review by clinicians.

## Quick start (Windows, Python 3.14)

Needs [Ollama](https://ollama.com) installed and running.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen3:4b-q4_K_M        # the original Qwen3-4B, about 2.6 GB

python -m scripts.download_data   # download the 42 source PDFs
python -m scripts.build_index     # build the search index (minutes on a GPU, hours on an older CPU)
python -m scripts.ask "What is the minimum CGPA for an Associate Degree?"
```

Ollama's plain `qwen3:4b` tag is a later version that always thinks before answering (Qwen3-4B-Thinking-2507); `qwen3:4b-q4_K_M` is the original Qwen3-4B, whose thinking the config switches off (`llm.extra_body`).

`python -m scripts.ask "..." --retrieve-only` shows the closest chunks without calling the LLM. `python -m scripts.build_index --limit 2` indexes only the first two documents, for a quick check.

**Building the index on a free GPU:** `notebooks/kaggle_build_index.ipynb` runs the same scripts on a Kaggle T4 GPU and packs the result as `index.zip`. Unzip it into `data/` to get `data/index/`.

**Changing a setting for one run:** scripts accept `--set section.key=value`, e.g. `python -m scripts.build_index --set index.add_document_title=true --set index.path=data/index_titles`. The index manifest records the settings actually used.

Demos:

| Command | What it shows |
|---|---|
| `python -m scripts.demo_rag` | Answer questions about one HEC policy, with page citations (builds a small index in memory) |
| `python -m scripts.demo_llm` | Ask the LLM directly |
| `python -m scripts.demo_search` | Search sentences by meaning (first run downloads BGE-M3, about 2.3 GB) |
| `python -m scripts.demo_graph` | A small LangGraph with a conditional edge and a capped retry loop: the shape of the agentic graph, with stand-in steps instead of models |
| `python app.py` | The web demo in the browser: ask systems 2 to 5 anything, and follow each step; or read the official test-set answers with the judge's verdicts (needs `data/index` and the Ollama model) |

**The demo online:** the Hugging Face Space is a static page, built by `python -m scripts.build_explorer` into `build/explorer/`: every official test-set answer with its verdicts, steps and passages, free and always on. At its top, a 1½-minute recording shows the live demo (system 5, Qwen3-8B, on Kaggle's T4s) answering four questions it was not scored on: three from the development set and an off-topic message. Only the waiting while the model works is cut; the video file is uploaded to the Space, not kept in this repository. Live questions need a GPU, and Hugging Face's Gradio Spaces need a paid plan, so the live demo runs on Kaggle's free GPUs when it is needed: `notebooks/kaggle_live_demo.ipynb` starts `app.py` with a temporary public link. There the model runs inside the app with Transformers (`src/local_llm.py`), at the versions and settings of the official runs. For a paid ZeroGPU Space, `python -m scripts.publish_space` collects its files into `build/space/`; the app then downloads the search index from a private dataset, because the index holds the documents' text, which this repository does not redistribute.

**The demo answers as the official runs did.** `notebooks/kaggle_demo_check.ipynb` ran the demo's code on Kaggle's T4s with the first 20 test questions, both models and systems 2 to 5. 158 of the 160 answers were word for word the official ones; the other 2 differed only in wording ("Tuition Fee" for "tuition fee", and "162 credit hours" said in another order), with the same facts and citations. No routing, grading or check reply was unusable without vLLM forcing its JSON form. In 10 of the 80 graph runs a step differed without changing the answer: passages with almost equal scores swapped places in the search or the reranker (8 runs; the GPUs' arithmetic differs slightly between the two setups), or the router or the answer check gave its reason in other words (2 runs). For one question (test-017) the swap made Qwen3-4B's grader search once more. The answers and the summary are in `results/demo_check/`.

## Project structure

| Path | What it holds |
|---|---|
| `app.py` | The web demo (Gradio): ask the systems a question, or read their official test-set answers |
| `configs/base.yaml` | All settings: models, server address, chunk size, top-k |
| `data/sources.csv` | Links to the source documents (the PDFs are downloaded, not stored here) |
| `src/` | The project code, one file per job |
| `scripts/` | Things you run: data download, index build, questions and demos |
| `tests/` | Automatic checks (pytest) |
| `results/` | Saved runs and their grades |
| `assets/` | Images used in this README |
| `report/` | The technical report: its LaTeX source, the PDF, and tables written from `results/test/` by `scripts/report_tables.py` |
| `LICENSE` | Copyright and terms of use |

| Module | Job |
|---|---|
| `src/ingest.py` | Read PDFs, clean the text, split it into chunks |
| `src/embeddings.py` | Turn text into BGE-M3 vectors |
| `src/vector_store.py` | Store chunks in Chroma and search them by meaning |
| `src/search_result.py` | The search-hit type, usable without loading the search libraries |
| `src/llm.py` | Talk to the LLM through the OpenAI-compatible API |
| `src/local_llm.py` | Run the LLM inside the program with Transformers, where no model server can run (the web demo's Space) |
| `src/prompts.py` | All prompts in one place |
| `src/citations.py` | Turn cited passage numbers into `[document, p. N]` and find citations in answers |
| `src/baselines.py` | Baseline systems: LLM only, vanilla RAG, and vanilla RAG + reranker |
| `src/reranker.py` | Re-order search results with a cross-encoder (BGE-reranker-v2-m3) |
| `src/graph.py` | The agentic system as a LangGraph graph: route the question, grade the passages, search again for what is missing, check the answer |
| `src/questions.py` | Load and validate question sets |
| `src/evaluate.py` | Scoring helpers: source-page rank, refusal detection |
| `src/judge.py` | Grade answers with a judge model: correct, and backed by their passages? |
| `src/demo.py` | What the web demo shows: citations linked to the official PDFs, the graph's steps, the official answers |
| `src/config.py` | Load the settings file |

## Development findings

Measured on the 15-question development set, not the final test set:

| Chunk embedding | Right page in the top 3 | Right page in the top 10 |
|---|---|---|
| Chunk text only | 5 / 16 | 10 / 16 |
| Document title + chunk text | **12 / 16** | **15 / 16** |

Chunk text rarely names its institution, so a question like "At UET Lahore, ..." could not match on the name; adding the document title to each chunk's embedding fixes that. Questions that need two documents, and recognising questions the documents cannot answer, remain hard for retrieval alone: that is what the agentic steps are for. The results are identical on a Kaggle GPU and a laptop CPU.

**Reranking.** A cross-encoder (BGE-reranker-v2-m3) reads the question together with each of the search's top 20 chunks (as document title + chunk, like the index) and re-orders them. `python -m scripts.check_retrieval --rerank` reproduces this:

| Source pages found (of 16) | Search only | + Reranker |
|---|---|---|
| In the top 3 (what the LLM sees) | 12 | **14** |
| In the top 5 | 13 | 14 |
| In the top 10 | 15 | **16** |

One multi-hop question's two pages moved from ranks 7 and 12 to 1 and 2. Keeping 5 passages instead of 3 added nothing, so the reranker system keeps 3, like vanilla RAG. The results are identical on a Kaggle GPU (half precision) and a laptop CPU.

**Grading and rewriting (system 4), first try.** On Kaggle (the official setup, except that vLLM was 0.35.0), Qwen3-4B answered 12 of the 15 dev questions correctly and Qwen3-8B 14, with 2.8 and 2.5 model calls and about 10 s per question. In 3 of the 4 runs where the first search had missed a page of a multi-hop question, the grader said what was missing and the second search found it. It also searched again when nothing was missing: when the two facts of a comparison sat in two passages but no passage stated the comparison itself, and when two passages disagreed. So the grading prompt now counts both cases as complete, and the rewriting prompt asks for the missing fact only (Qwen3-4B's second search for a LUMS-versus-HEC question named both and found LUMS again). Both prompts now show a short worked example about made-up universities, after a first rewording made the small model invent a university name in its search. The first try's answers and grades are in `results/dev/first_prompts/`.

**Grading and rewriting (system 4), tuned prompts.** The same 15 dev questions on Kaggle, now with vLLM 0.34.0 like every official run, answered by the reranker system and by system 4 side by side (`results/dev/`):

| Dev set, 15 questions | Qwen3-4B, system 3 | Qwen3-4B, system 4 | Qwen3-8B, system 3 | Qwen3-8B, system 4 |
|---|---|---|---|---|
| Correct | 13 | 13 | 12 | 13 |
| Multi-hop correct (of 3) | 1 | 2 | 1 | 2 |
| Source pages shown to the answer step | 92% | 92% | 92% | **100%** |
| Answers supported by their passages | 91% | 85% | 92% | 92% |
| Model calls per question | 1 | 2.6 | 1 | 2.5 |
| Seconds per question | 3.6 | 9.2 | 3.5 | 7.4 |

The tuning worked where it was aimed: the comparison question is no longer searched twice, and in all 4 runs where the first search missed a page of a multi-hop question, the second search found it (3 of 4 before). One needless second search is left, for two passages of the same handbook that give different probation limits (2.00 and 2.50). Qwen3-4B's 92% hides a found page and a lost one: its grader kept the student handbook's copy of a grading table instead of the policy page the question was written from, and still answered correctly. The remaining mistakes are in the answer step. After its second search, Qwen3-8B got four passages, misread the LUMS refund (100% instead of 80%) and said HEC's share was not given; Qwen3-4B, keeping only the HEC refund table, placed day 21 past the 30-day band. The judge found both answers unsupported by their own passages, which is the kind of mistake the hallucination check (system 5) is for. One verdict looks inconsistent: Qwen3-4B's two systems gave the same facts for the FAST-NUCES-versus-Punjab attendance question, and the judge accepted one and failed the other, so it goes into the hand check of the judge. With 15 questions, one question is 6.7 points: the dev set shows that the steps do their jobs, and the test set will show which system is better.

**Answer checking (system 5), first try.** The same 15 dev questions on Kaggle (vLLM 0.34.0). Up to the check, system 5 took exactly the same steps as system 4 on every question, so every difference comes from the check:

| Dev set, 15 questions | Qwen3-4B, system 4 | Qwen3-4B, system 5 | Qwen3-8B, system 4 | Qwen3-8B, system 5 |
|---|---|---|---|---|
| Correct | 13 | 12 | 13 | 13 |
| Model calls per question | 2.6 | 3.7 | 2.5 | 3.5 |
| Seconds per question | 9.2 | 12.9 | 7.4 | 11.5 |

The check passed 23 of the 26 answers it read (21 of them correct and backed by their passages) and flagged 3. Two of those were the judge's own unsupported findings: Qwen3-4B placing day 21 past the 30-day refund band (the check's reason said exactly that: 21 days is before the 30th day) and a sentence about which programmes a NUST rule covers. The third was Qwen3-8B giving both NUST probation limits as if both applied. The rewrite fixed neither wrong answer: it was shown the flagged claims but not the check's reason, and gave the same wrong answers again. On the third, Qwen3-4B dropped the flagged sentence but ended its right answer with the refusal sentence, which the follow-up message had just repeated, so it was scored as a refusal. The check missed one mistake (Qwen3-8B's 100% LUMS refund). So the follow-up message now gives the check's reason with the claims, and no longer repeats the refusal sentence, which the answer prompt already contains. The first try's answers and grades are in `results/dev/first_check/`.

**Answer checking (system 5), tuned.** The same dev run with the new follow-up message:

| Dev set, 15 questions | Qwen3-4B, system 4 | Qwen3-4B, system 5 | Qwen3-8B, system 4 | Qwen3-8B, system 5 |
|---|---|---|---|---|
| Correct | 13 | 15 | 13 | 14 |
| Answers supported by their passages | 85% | 100% | 92% | 92% |
| Model calls per question | 2.6 | 3.7 | 2.5 | 3.5 |
| Seconds per question | 9.2 | 14.1 | 7.4 | 12.2 |

The check flagged the same three answers as in the first try, and this time every rewrite fixed its answer. Qwen3-4B now places day 21 inside the 30-day band (50% refunded), and replaces the unsupported sentence about programmes without adding the refusal sentence. Qwen3-8B now gives the 2.00 limit and says that the 2.50 page does not state that it covers engineering or science programmes. The second check still failed that last answer, which the judge grades correct: keeping the second answer rather than refusing saved it. One of Qwen3-4B's 15 is the judge again: its FAST-NUCES-versus-Punjab answer is word for word the one it failed twice before, so system 5 really gains one question for each model. The check still misses Qwen3-8B's 100% LUMS refund. Up to the check, both runs took system 4's steps; on one question the reranker (half precision on the GPU) placed different passages second and third, but the grader kept only the first, as before. Each question costs one more model call and about 5 s on a T4. This ends the tuning on the dev set: the test set will show whether the gain holds. These answers and grades are now in `results/dev/tuned_check/`.

**Question routing (system 5), dev and routing sets.** The same system with the router in front, on the 15 dev questions and the 15 messages of the routing set:

| | Qwen3-4B | Qwen3-8B |
|---|---|---|
| Dev questions sent to the documents | 15 of 15 | 15 of 15 |
| Dev questions correct (as without the router) | 15 | 14 |
| Model calls per dev question (without the router) | 4.7 (3.7) | 4.5 (3.5) |
| Seconds per dev question (without the router) | 16.6 (14.1) | 15.1 (12.2) |
| Off-topic messages answered directly | 10 of 10 | 10 of 10 |
| Education questions the documents lack: searched | 5 of 5 | 4 of 5 |
| Education questions the documents lack: refused | 4 of 5 | 4 of 5 |

Every dev question went to the documents, and the same passages were found, so the answers stayed word for word the same, except one Qwen3-8B sentence ("not before" became "after" the completion of 1.5 years), which the judge again grades correct. Routing costs one more model call and about 2 to 3 s per question. Each off-topic message took 2 model calls and about 3 s, and its reply ended with the note. There were two misses, both on education questions that no document covers. Qwen3-8B sent the question about a student visa for Germany to a direct reply, which advised contacting the German embassy, instead of searching. Qwen3-4B searched for the subjects of grade 5 in Punjab schools, but instead of the refusal sentence, its answer said the passage does not mention them and then listed the elective subjects of a university programme: the answer step's mistake, not the router's. Direct replies come from the model's own knowledge and are not checked: asked for a film, Qwen3-4B named two titles that nothing here confirms, and the note says that the reply is not from the documents. The routing set's answers are in `results/routing/`; they are not graded.

**Choosing the LLM.** Each candidate answered the dev questions from fixed passages (its evidence plus distractors, no search) on Kaggle's 2 x T4 GPUs, served by vLLM 0.34.0 in float16 with thinking switched off:

| Model | Starts on a T4 | Speed | Right page cited | Unanswerable refused | Correct (checked by hand) |
|---|---|---|---|---|---|
| Qwen3-4B | yes | 19.4 tokens/s | 13 / 13 | 2 / 2 | 15 / 15 |
| Qwen3-8B (split over 2 GPUs) | yes | 19.8 tokens/s | 13 / 13 | 2 / 2 | 14 / 15 |
| Qwen3.5-4B and 9B | no | | | | |

Qwen3 4B and 8B are the project's two model sizes. Qwen3.5 did not start: vLLM compiles one of its kernels for the T4 while loading, and linking it failed on Kaggle's image (`cannot find -lcuda`). Citing the right page is not the same as answering correctly: Qwen3-8B cited the right page for a refund question but answered 60% instead of 50%, so the final evaluation also judges correctness.

**Tables.** About a quarter of the pages hold tables: PyMuPDF's table finder detects 606 tables on 492 of the 1,796 pages, in 32 of the 42 documents. The plain page text already reads most of them row by row: of 5,278 table rows that link two or more cells, 4,413 (84%) appear side by side and in order, like "B+ 80 – 84 3.3" in a grading table. Checked by hand, the lowest-scoring tables are mostly tables of contents, checklists and lists read down their columns, and in a few the check is too strict (wrapped cells that the text reads correctly). A Markdown table reader (pymupdf4llm) drew neater tables, but it turned the merged cell "Tuition Fee" in a refund table into "Tii F" and "uton ee", joined some words, and took up to 2.6 s per page, so the index keeps the plain text. `python -m scripts.check_tables` reproduces these numbers (11 minutes with 3 processes on a laptop CPU).

**Checking the judge.** Before it grades anything official, the judge graded 60 answers whose expected grades were fixed in advance (`results/judge_check/`): 45 real dev-set answers from Qwen3 4B and 8B, and 15 copies with planted mistakes (wrong numbers, missing parts, a wrong conclusion, an invented detail, an answer to an unanswerable question). Real answers are almost all correct, so the planted ones show whether the judge catches errors rather than just agreeing.

| | Agreed with the expected grade |
|---|---|
| Correct? 45 real answers | 44 / 45 |
| Correct? 15 planted mistakes | **15 / 15** |
| Backed by the passages? 39 real answers | 39 / 39 |
| Backed by the passages? 14 planted mistakes | 13 / 14 |

Showing the question to the support check stopped it from flagging answers that only repeat the question's words (50 → 52 of 53). Its remaining misses: once it called a correct comparison incorrect, and a wrong conclusion drawn from true facts passed the support check (the correctness check caught that one). A second run gave the same correctness verdict for 51 of 52 answers, so a temperature-0 judge is not perfectly repeatable either. Grading takes about 1,500 judge tokens per answer.

## Tests

```powershell
python -m pytest                        # all tests
python -m pytest -m "not integration"   # fast tests only, no models needed
```

The integration tests load BGE-M3 and call Ollama, so they need about 6 GB of free memory.

## Data

42 public English documents, about 1,800 pages:

- **19 HEC policies:** undergraduate and graduate education, plagiarism, fee refunds, harassment, distance learning, exams and credit transfer, qualifications framework, degree attestation and more.
- **23 regulation documents from 11 Pakistani universities:** student handbooks, academic rules, admission, grading, conduct, hostel and refund policies.

`data/sources.csv` lists every document with its official link, and `python -m scripts.download_data` downloads them into `data/raw/`. The PDFs come from the publishers' own websites and are not redistributed in this repository.

Websites change: Habib University's course catalog link now redirects to an online catalog instead of the PDF. For a file like this, `data/sources.csv` also gives `archive_url`, a copy saved by the [Internet Archive](https://web.archive.org): the download script fetches it when the official link gives no PDF, and the demo's citations link to it. The Habib copy is byte for byte the file the questions were written from. The official runs use those exact files, attached to the Kaggle notebook as a private dataset, and `tests/test_questions.py` confirms them: every evidence quote must be on its stated page.

## License

Copyright (c) 2026 Raja Faraz Tariq. All rights reserved. The code, documentation, question sets and results can be read here, but copying, modifying or reusing any part of them needs the author's written permission: see [LICENSE](LICENSE). The HEC and university documents belong to their publishers, and the models and libraries keep their own licenses.
