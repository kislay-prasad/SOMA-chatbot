# SOMA Knowledge Engine: checklist report

Branch `claude/knowledge-engine` (draft PR #3). `[x]` = verified by an automated offline test or by inspection. `[ ]` = NOT verified; needs your machine.

## Requirements
- [x] Local vector storage (SQLite, embeddings stored per chunk, embedder name recorded)
- [x] Semantic retrieval + keyword (FTS5/BM25) merged by rank fusion
- [x] Source citations built from stored metadata, never from model text
- [x] Invented citation numbers are not listed (test)
- [x] Automatic incremental updates: per-topic watermark, unchanged records skipped, changed records replaced (test)
- [x] One failing topic does not block others and does not advance its watermark (test)
- [x] Integrated into `ask_soma()` and exposed as `search_knowledge` tool (tests)
- [x] No network at question time; only `python -m knowledge update` fetches
- [x] Works without the engine (SOMA_KNOWLEDGE=0 / import failure degrades gracefully) (test)

## Preserved behaviour
- [x] Existing 33 memory/e2e tests still pass (61/61 total)
- [x] Patient route (GEPER id + ClinVar) never retrieves and never calls the model (test)
- [x] Questions with patient/clinical identifiers are not embedded or searched (test)
- [x] Memory context still injected alongside knowledge (test)
- [x] Ollama URL/model/tool loop unchanged; knowledge store is separate from the memory DB and git-ignored

## Verification gate (before anything is retrievable)
- [x] Allow-listed sources only; others rejected
- [x] Retracted/withdrawn rejected; rejected can never be approved (test)
- [x] Older than policy minimum year (2018) rejected for literature
- [x] Preprints labelled; never auto-approved on clinical topics (test)
- [x] ClinVar needs criteria, no conflict, expert-panel/guideline/multi-submitter review (test)
- [x] Case reports, weak ClinVar, incomplete records quarantined; named human reviewer required; audit log written (test)
- [x] Hospital-specific policy file supported
- [ ] "Accepted in all hospitals": NOT claimable. Each hospital must review the policy and the queue.

## Not tested (need your Windows machine)
- [ ] Live PubMed / Europe PMC / arXiv / Ensembl / gnomAD calls (connectors tested on recorded samples only)
- [ ] Real `nomic-embed-text` embeddings (tests use the hash embedder and a fake Ollama endpoint)
- [ ] Real GPT-OSS 20B answers and whether it follows the citation rules
- [ ] Retrieval quality on a real corpus; scale/performance beyond small test data
- [ ] Task Scheduler daily update run
- [ ] SOMA-chatbot has no CI configured, so nothing ran in GitHub Actions

## Known limits
- Questions naming a specific variant (rsID, HGVS) get no knowledge-base context by design.
- The hash fallback is lexical only; install the Ollama embedding model for real semantic search.
- Vectors are held in memory for search (exact search); fine for thousands to low hundreds of thousands of chunks, not full PubMed.
- gnomAD/Ensembl cover gene-level data only, not per-variant frequencies.

## Live checklist (Windows)
1. `ollama pull nomic-embed-text`
2. `python -m knowledge update`
3. `python -m knowledge queue`, then approve or reject held items
4. `python -m knowledge stats`
5. `python soma_agent.py`, ask a BRCA1 question, confirm `[n]` citations and a Sources list
6. Ask about a GEPER patient and confirm no knowledge context is used
