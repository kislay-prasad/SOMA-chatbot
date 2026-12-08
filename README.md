# SOMA-1

SOMA-1 is a locally run AI assistant prototype built around Ollama. The Python agent orchestrates conversation and tools; Ollama supplies the language model.

## What a teammate gets from GitHub

Cloning this repository downloads the **Python source code and setup files**, not the GPT-OSS model weights. The Windows setup script downloads the model separately through Ollama and creates the local alias `soma-1:latest`.

The model is approximately 13 GB to download. Each teammate needs enough disk space and suitable hardware to run it.

## Quick start (Windows)

1. Install Git and Python 3.10+.
2. Install Ollama for Windows from https://ollama.com/download.
3. Open PowerShell and run:

   ```powershell
   git clone https://github.com/kislay-prasad/SOMA-chatbot.git
   cd SOMA-chatbot
   .\setup.ps1
   ```

4. If setup reports all required support modules are present, start SOMA:

   ```powershell
   .\.venv\Scripts\python.exe .\soma_agent.py
   ```

The setup script checks Ollama, downloads `gpt-oss:20b` if needed, creates the `soma-1:latest` Ollama alias, and prepares a Python virtual environment.

If PowerShell blocks local scripts, run this once in that PowerShell window, then retry setup:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Current repository contents and limitations

- `soma_agent.py` — SOMA agent/orchestration code.
- `github_inspector_v2.py` — read-only GitHub API inspector for `kislay-prasad/GEPER`.
- `setup.ps1` — Windows setup script.
- `requirements.txt` — Python dependencies currently listed.
- `.gitignore` — excludes local environments, secrets, patient files, and large genomic/database files.

**Local ClinVar database required for local lookups:** `local_clinvar_tool.py` is included, but the large SQLite snapshot is intentionally not stored in this public repository. Set the `SOMA_CLINVAR_DB` environment variable to the full path of your local `clinvar_snapshot.sqlite`. If unset, SOMA looks for `data\\clinvar_snapshot.sqlite` inside the repository. For example, in PowerShell:\n\n   ```powershell\n   $env:SOMA_CLINVAR_DB = "C:\\path\\to\\clinvar_snapshot.sqlite"\n   ```\n\n   The NCBI online ClinVar tool uses the `requests` dependency. The agent also expects optional local patient-data JSON files for patient-specific tools. Do not put real patient records or the database snapshot in this public repository.

## Persistent memory

SOMA stores conversations and a small set of long-term facts in a local SQLite file (`data\soma_memory.sqlite` by default, git-ignored; override with `SOMA_MEMORY_DB`). No extra dependencies.

- **Short-term:** every turn of the current conversation is sent to Ollama (`num_ctx` 16384, override with `SOMA_NUM_CTX`). Older turns are folded into a stored summary once history exceeds ~24k characters.
- **Long-term:** explicit statements from *you* ("my name is ...", "our project is called ...", "we selected ...", "I prefer ...", "remember that ...") are saved as facts and injected into every prompt. Ordinary chat, questions and model output are **not** promoted to long-term memory. Messages containing patient/clinical identifiers (GEPER ids, HGVS variants, rsIDs, RefSeq/Ensembl ids, DOB/MRN/SSN, e-mail addresses, long numbers) are stored only as a placeholder, and any turn that runs a patient-data tool is withheld entirely (question, reply, title and derived facts). The filter is identifier-based: free-text patient details with no identifier are not detected.
- **Recall:** questions such as "what did I tell you earlier?" or "what were we discussing yesterday?" retrieve labelled records from stored conversations instead of guessing.
- **Resume:** SOMA resumes the most recent conversation on start.

Commands: `/new [title]`, `/list`, `/resume <id>`, `/memory`, `/forget <memory id>`, `/help`.

If the database cannot be opened SOMA warns and continues with non-persistent memory.

Repository-inspection questions are answered in their existing isolated, evidence-only path; they are recorded in the conversation but do not receive memory context.

Tests: `python -m unittest discover -s tests -v`. The end-to-end tests use a local stand-in for Ollama, so they verify what SOMA sends to the model, not GPT-OSS behaviour. Manual check with the real model: say "My name is Kim." and "Our project is called GEPER.", exit, restart, then ask "What is my name?" and "What is our project called?".

## Knowledge Engine (local RAG)

SOMA answers from a local, growing knowledge base so it can use information newer than GPT-OSS 20B's training data, with no mandatory live web search and no retraining.

```
connectors (PubMed, Europe PMC, arXiv, ClinVar snapshot, Ensembl, gnomAD)
   -> trust gate (allow-list, retraction check, tiering, quarantine)
   -> chunking -> embeddings (Ollama nomic-embed-text; hash fallback)
   -> data/knowledge.sqlite (documents, chunks, FTS5, vectors, watermarks, audit)
ask_soma() -> hybrid retrieval (vectors + BM25, rank fusion) -> KNOWLEDGE CONTEXT -> Ollama
           -> answer + "Sources:" list built from stored metadata (only [n] the answer cites)
```

Setup: `ollama pull nomic-embed-text` (otherwise a keyword-strength hash embedder is used and a note is shown by `stats`). Edit `knowledge/topics.json` to choose what to track, then:

```powershell
python -m knowledge update          # the only step that uses the network; run daily via Task Scheduler
python -m knowledge stats
python -m knowledge queue           # records waiting for human approval
python -m knowledge approve 12 --by "Dr Name" --note "checked against guideline"
python -m knowledge search "BRCA1 pathogenic variants"
python -m knowledge reindex         # after changing SOMA_EMBED_MODEL
```

Environment: `SOMA_KNOWLEDGE=0` disables it; `SOMA_KNOWLEDGE_DB`, `SOMA_EMBED_MODEL`, `SOMA_EMBED_BACKEND=hash`, `SOMA_KNOWLEDGE_POLICY` (JSON policy file: `allowed_sources`, `min_year`, `blocked_ids`, `require_review_for_tiers`).

**Verification before anything becomes retrievable.** Only `approved` records are searchable. No software can certify that a statement is accepted by every hospital, so the gate is conservative and auditable instead: allow-listed sources only; retracted/withdrawn rejected; preprints never auto-approved on clinical topics and always labelled "not peer reviewed"; ClinVar needs assertion criteria, no conflict and expert-panel/guideline/multi-submitter review; case reports, weak ClinVar statuses and incomplete records are quarantined for a *named* human reviewer; every decision is written to an audit table. Each hospital should tighten the policy file and review the queue before relying on it.

**Privacy.** Patient-routed turns never retrieve. Questions containing patient/clinical identifiers (the same filter as memory) are not embedded or searched, and the knowledge store is never written from chat. The knowledge DB holds public literature only and is git-ignored.

Not clinical validation: retrieved passages are reference material, not a diagnosis. Tests: `python -m unittest discover -s tests -v` (offline: fixtures + a fake Ollama).

### Loading history (2018 to today)

```powershell
python -m knowledge backfill --query "BRCA1[Title/Abstract] OR variant classification[Title/Abstract]" --start 2018-01-01   # month by month, resumable
python -m knowledge bulk C:\data\pubmed\pubmed26n*.xml.gz      # NCBI baseline/update files you downloaded; filtered by knowledge/scope.json
```

Both routes pass every record through the trust gate and checkpoint progress, so an interrupted run continues where it stopped. Size warning (rough estimates): all of PubMed from 2018 on is roughly 9 million abstracts; at 768-dimension vectors that is tens of GB on disk and more RAM than an exact in-memory search can use, and embedding it on CPU takes days. Keep `knowledge/scope.json` focused, and add an approximate-nearest-neighbour index before going past a few hundred thousand chunks.

## Model details

- Base model: `gpt-oss:20b`
- Local SOMA alias: `soma-1:latest`
- The alias is created locally from the base model. It is not a separately trained or fine-tuned model.
- Model weights are downloaded by Ollama, not stored in this Git repository.

## GitHub repository inspection

The inspector reads the public `kislay-prasad/GEPER` repository. It does not write to GEPER. An optional GitHub token can be supplied through the `GITHUB_TOKEN` environment variable to increase API rate limits. Never commit tokens.

## Safety and privacy

- This is a development prototype, not a clinically validated or regulated diagnostic system.
- Its output is not a substitute for qualified clinical review.
- Never commit real patient records, identifiable health information, database snapshots, API tokens, passwords, virtual environments, or local cache contents.
- This repository is public. Publish only code and documentation you are comfortable making public.
