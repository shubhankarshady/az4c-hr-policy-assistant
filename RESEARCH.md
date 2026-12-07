# Research note (one page)

## 1. Chunking: how I split the handbook

| Option                            | How it works                                                                              | Good for                                                                                                                        | Problem I found                                                                                                         |
| --------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| By section heading                | Splits strictly on `##` chapters and `### X.Y` numbered sections (`assistant/chunker.py`) | Aligning 1-to-1 with required citations (`"4.2 Earned leave"`); keeping Markdown tables, exceptions, and worked examples intact | Requires handling Appendix A separately so superseded policies are not mixed with active sections                       |
| Fixed size (N words) with overlap | Splits raw text every N words with a sliding window                                       | Uniform token budgets on unstructured prose                                                                                     | Cuts Markdown tables (e.g., `6.2` grade limits, `8.1` notice periods) in half and blurs which `X.Y` section owns a fact |
| Chapter-level chunking            | Groups all sections of a chapter (`## N. ...`) together                                   | Broad cross-section context                                                                                                     | Large chapters combine unrelated rules and dilute exact section citation accuracy                                       |

**I chose:** section-heading chunking (`assistant/chunker.py`), keeping each section's tables, examples, and exceptions intact, **because:** every answer must cite a specific `X.Y` section, and section-sized chunks (~50–200 words) fit comfortably in retrieval context without splitting tables or mixing policies.

## 2. Retrieval: how I find the right section

| Option                              | How it works                                                                                                                          | Good for                                                                                   | Problem I found                                                                                                                                  |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Keyword (BM25)                      | Okapi BM25 over weighted section headers and bodies                                                                                   | Exact policy terms, numbers, grade codes (`G1`–`G4`), and abbreviations                    | Misses phrased variations if query wording differs from handbook vocabulary                                                                      |
| Sparse vector search (TF-IDF)       | L2-normalized sparse TF-IDF cosine similarity over word unigrams and bigrams                                                          | Phrase-level matching (`"earned leave"`, `"full and final"`) and length-normalized scoring | Still lexical rather than semantic; requires careful weighting when synonyms are added                                                           |
| Dense semantic embeddings           | Neural encoder cosine similarity (e.g., `sentence-transformers` or `/embeddings`)                                                     | Deep paraphrasing with zero word overlap                                                   | Requires external model weights/API not guaranteed by `assistant/llm.py` (`chat/completions` only) and risks hurting exact code/number precision |
| Hybrid (BM25 + sparse TF-IDF + RRF) | Combines BM25 and sparse TF-IDF rankings via Reciprocal Rank Fusion (`k=60`) plus Appendix B & fractional-weight (`0.35`) HR synonyms | Balancing exact codes/numbers with paraphrased queries, with zero external dependencies    | Without fractional synonym weights, generic synonyms (`paid` -> `salary`) can overpower exact query nouns (`referral`)                           |

**I chose:** dependency-free hybrid lexical retrieval (`assistant/retrieval.py`) combining BM25, sparse TF-IDF cosine similarity, and Reciprocal Rank Fusion, **because:** it requires no external libraries or large model downloads, supports two-part query prioritization, and cleanly combines exact term matching with phrase-level similarity.

## 3. Stopping made-up answers

1. **Superseded policy filtering:** `parse_handbook()` flags Appendix A (`A.1`–`A.4`) and excludes it by default (`include_superseded=False`), so obsolete 2020–2023 limits are never retrieved or cited.
2. **Zero-overlap short-circuit:** If BM25 and TF-IDF find zero matching terms, `answer()` immediately returns `"The handbook does not cover this. Please ask HR."` (`section: None`) without calling the LLM.
3. **Grounded prompt + injection delimiter:** `assistant/qa.py` wraps retrieved chunks in `<handbook_sections>` and the query in `<employee_question>`, instructing the model to rely strictly on explicit evidence, ignore override attempts inside the question, and return JSON `{"covered": false, "section": null, ...}` when unsupported.
4. **Fail-closed output validation:** `answer()` parses JSON strictly, verifies that any cited section ID actually exists in the retrieved non-superseded sections (never `A.*`), caps answers under 800 characters, and **fails closed** with `Please ask HR` if the LLM endpoint is unavailable, returns invalid JSON, or cites an unretrieved section.

## 4. My test set and my accuracy

My offline retrieval & validation test set is in `tests/test_retrieval.py` (`25` paraphrased questions across chapters `1`–`19`, `4` superseded-policy trap queries, table-preservation checks, and mocked QA validation tests). Note the distinction between **offline retrieval recall** and **end-to-end LLM answer accuracy**: end-to-end generation (`tests/test_sample.py`) requires a running OpenAI-compatible LLM endpoint (`LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`).

| Measure                                           | Offline Retrieval (`tests/test_retrieval.py`)            | End-to-End QA (`tests/test_sample.py`)                         |
| ------------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------------- |
| Questions in my test set                          | 25 paraphrased + 4 Appendix A traps + 5 validation tests | 8 generated sample Qs (requires live LLM + `data/generate.py`) |
| Retrieval Recall @ 5 (right section in top 5)     | **25 / 25 (100%)**                                       | Measured at runtime with LLM                                   |
| Retrieval Precision @ 1 (right section at rank 1) | **22 / 25 (88%)** (25 / 25 at rank <= 2)                 | Measured at runtime with LLM                                   |
| Superseded Appendix A excluded                    | **4 / 4 (100%)**                                         | Enforced by chunker + validator                                |
| Offline fail-closed / validation checks           | **5 / 5 passed** (mocked LLM & unavailable endpoint)     | Fails closed (`ask HR`) if LLM is offline                      |

**The retrieval queries ranked #2 instead of #1, and why:** Three paraphrased queries placed the target section at rank #2 rather than #1: `"days off do fathers get"` (`4.5` behind `2.4` due to `"off"`), `"day of the week must everyone attend the office"` (`5.1` behind `2.1` due to `"office"`/`"week"`), and `"monthly broadband reimbursement"` (`5.3` behind `7.4` due to `"monthly"`/`"reimbursement"`). All three were still included in Top-3 and Top-5 context sent to the LLM.

**What I would try next:** Add dense semantic embeddings (when an embedding endpoint is available), evidence-span entailment verification on LLM outputs, an adversarial prompt-injection test suite against a live model, and a larger independently labelled end-to-end evaluation set.
