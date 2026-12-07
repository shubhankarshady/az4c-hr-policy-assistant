# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### Implementation

This solution uses section-aware chunking and a dependency-free hybrid lexical retriever:

1. `assistant/chunker.py` parses numbered Markdown sections and keeps each section's tables, examples, and exceptions intact. Superseded Appendix A sections are excluded; Appendix B abbreviations remain available.
2. `assistant/retrieval.py` ranks sections with BM25 and sparse TF-IDF cosine similarity, then combines the rankings with reciprocal-rank fusion (RRF).
3. `assistant/qa.py` sends the top sections to the supplied OpenAI-compatible LLM client (`assistant/llm.py`). The prompt requires evidence-only answers and abstention for unsupported questions. It validates JSON and ensures the cited section was actually retrieved.

TF-IDF here is sparse lexical vector retrieval, not a semantic embedding model. No API key is stored in the repository.

### Run locally

```bash
python data/generate.py --me your.email@example.com
pip install -r requirements.txt
python -m pytest
```

The challenge grader supplies its own LLM settings. For local answer-generation tests, start an OpenAI-compatible model endpoint and configure `LLM_BASE_URL`, `LLM_MODEL`, and optionally `LLM_API_KEY` as described in `assistant/llm.py` (the default is Ollama at `http://localhost:11434/v1`, model `llama3.2`). The challenge sample tests (`tests/test_sample.py`) call the model, so they cannot pass answerable questions when no model endpoint is running. If the LLM is unavailable, the assistant deliberately fails closed with `Please ask HR` rather than inventing a policy answer. The retrieval and validation tests in `tests/test_retrieval.py` run offline (`python -m pytest tests/test_retrieval.py`).

### Tests and evaluation

- `tests/test_sample.py` checks the generated challenge sample questions.
- `tests/test_retrieval.py` checks 25 paraphrased questions, appendix filtering, table preservation, and fail-closed QA validation.
- `RESEARCH.md` records the retrieval evaluation (`25/25` Top-5 recall, `22/25` Top-1 precision) and clearly distinguishes retrieval recall from end-to-end answer accuracy.

### Design choices and limitations

Section-sized chunks are aligned with the handbook's policy numbering and make citations straightforward. Hybrid lexical retrieval works well for exact terms, grade codes, and numerical policy facts. It is not semantic retrieval, and the model can still misunderstand retrieved evidence. The system prompt and output validation reduce that risk but do not prove entailment. A stronger next version would add semantic embeddings, evidence-span validation, adversarial prompt-injection tests, and a larger independently labelled evaluation set.

### AI-use note

AI assistance was used to help draft and review the implementation, tests, and research note. The author reviewed the code, verified the offline retrieval tests, and should run the complete test suite with the generated personal handbook and live LLM settings and be prepared to explain the retrieval pipeline, abstention behaviour, and limitations in the submission video.

### Submission notes

Before submission, regenerate your own `data/handbook.md` and `data/sample_qa.json` using the email tied to your invitation, run the complete test suite with grader-compatible LLM settings, and record a short demonstration including an unsupported question. Do not commit API keys.
