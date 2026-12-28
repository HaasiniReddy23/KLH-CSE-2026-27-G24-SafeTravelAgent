# Safe Multilingual Travel Assistant

Team G24 | KLH CSE | Generative AI and AI Platform Engineering (25CS2207E) | 2026-27
Members: Haasini Reddy B (2520030265), Arjun Tomar (2520030285). Supervisor: Dr. D. Bheekya

A travel assistant that answers from travel documents (English, Hindi, Telugu) and uses five allow-listed tools.
The rule of the design: **the AI proposes, code decides.** All hotels, bookings and logins are mock data.

## How a message flows
message -> screening -> document search -> Gemini returns one JSON decision -> citations and output checked,
or the tool gateway checks the call. Booking and cancelling only create a pending action that the user confirms.

## Status
- Done: multilingual RAG, prompt-injection screening, tool gateway, user-confirmed bookings, fixed replies in
  Hindi and Telugu, red team, MCP server, offline LLM judge, token-cost script
- Pending: web interface, held-out agent tests, human labels for the judge

## Run locally (Windows)
1. `python -m venv .venv` then `.venv\Scripts\activate`
2. `pip install -r requirements.txt`
3. `copy .env.example .env`, set `LLM_PROVIDER=gemini`, your key and model
4. `python -m uvicorn src.main:app` then open http://127.0.0.1:8000/docs
5. Terminal chat: `python -m src.chat_cli`
6. Tests: `python -m pytest`

Never commit `.env`.

## MCP
`python -m src.mcp_tools.mcp_demo` (demo), `python -m src.mcp_tools.mcp_server` (stdio server).
There is no confirm tool; the user confirms with `python -m src.mcp_tools.confirm_cli ACTION_ID`.

## Evaluation
- `python -m src.evaluation.run_e2e_eval`
- `python -m src.evaluation.run_redteam_e2e --model gullible`
- `python -m src.evaluation.run_judge --limit 8`, label `results/human_labels.csv`, then `--compare`
- `python -m src.evaluation.token_cost`

Saved outputs are in `results/`. The test sets are small and written by the team, so treat scores as optimistic.

## Known limitations
- Simulated login.
- Keyword screening misses paraphrases.
- A document that states a false fact cannot be detected.
- A secret sent out in Base64 gets past the output check.
- Hindi or Telugu typed in English letters gets English fixed replies.
- An AI that can also run terminal commands could run the confirm script.
