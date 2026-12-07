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
