# SOMA-1

SOMA-1 is a locally run AI assistant prototype built around Ollama. It combines a Python orchestration layer with local patient-data helpers, ClinVar lookup utilities, variant validation, and a read-only GitHub repository inspector for the GEPER codebase.

## Current status

This initial bootstrap includes the SOMA agent and GitHub inspector. Supporting ClinVar/validation modules and local data files must be added separately after review; they were not available in the current upload workspace.

## Architecture

- `soma_agent.py` — conversational agent, tool routing, patient/variant helper integration, and repository-grounded question handling.
- `github_inspector_v2.py` — read-only GitHub API access for `kislay-prasad/GEPER`, with a local 24-hour disk cache.
- Ollama serves the local model at `http://localhost:11434/api/chat`.
- The configured model alias is `soma-1:latest`.

## Requirements

- Python 3.10+
- Ollama installed and running
- A local Ollama model available as `soma-1:latest`
- Python dependencies in `requirements.txt`
- Supporting modules referenced by `soma_agent.py`: `clinvar_tool.py`, `local_clinvar_tool.py`, and `variant_validator.py`

## Setup

1. Install Ollama and ensure its local API is available at `http://localhost:11434`.
2. Pull or create the `soma-1:latest` model alias.
3. Create and activate a Python virtual environment.
4. Install dependencies: `python -m pip install -r requirements.txt`.
5. Place the three supporting Python modules listed above next to `soma_agent.py`.
6. If using patient-data tools, add your own local `patient_data.json` and `multi_patient_data.json` files. These are intentionally not included.
7. Run with `python .\soma_agent.py`.

## GitHub access

The inspector reads the public `kislay-prasad/GEPER` repository. It does not write to GEPER. An optional fine-grained GitHub token can be supplied through the `GITHUB_TOKEN` environment variable to increase API rate limits. Never commit tokens.

## Safety and privacy

- This is a development prototype, not a clinically validated or regulated diagnostic system.
- Its output is not a substitute for qualified clinical review.
- Never commit real patient records, identifiable health information, database snapshots, API tokens, passwords, virtual environments, or local cache contents.
- This repository is public. Publish only code and documentation you are comfortable making public.

## Repository status

Initial bootstrap. Supporting modules, tests, and expanded setup documentation remain to be added after review.
