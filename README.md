# DeepLense agentic lensing-sim demo

Small end-to-end demo built for the ML4SCI DeepLense GSoC 2027 idea
"Agentic AI for Autonomous Gravitational Lensing Simulation Workflows."

Stack: [Orchestral AI](https://pypi.org/project/orchestral-ai/) (agent framework, same one used
in ML4SCI's HEPTAPOD/ASTER) + local Ollama (`llama3.1:8b`) + `lenstronomy` (SIE lens + Sersic source).

## What's here

- `sim.py` — standalone lensing simulation + physical-bounds validation, no agent involved.
- `agent.py` — Orchestral AI agent wrapping `sim.py` as a tool call.
- `retry_loop.py` — validate/retry loop around the agent. Only trusts real tool-call results
  from the message history, never the model's prose — see note below on why.
- `batch_run.py` — runs a batch of scenarios through the agent unattended and compares
  against a "traditional pipeline" baseline (human hand-picks valid params, one direct call).

## Result

3/3 scenarios succeeded (100%), average 2.0 tool-call attempts per scenario, including a
deliberately adversarial "push ellipticity to the physical limit" prompt.

## Notable finding

`llama3.1:8b` occasionally fabricated a plausible-looking tool call and result *as plain text*
instead of actually invoking the tool again on a retry turn — confirmed via message-history
inspection, not just the printed reply. The retry loop treats this as a non-call and forces
another turn. Separately, the model could not reliably solve `e1^2 + e2^2 < 1` by trial and
error when asked to push both components near 1.0 — it needed the validation error to include
a concrete corrected value, not just the constraint description, to converge.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install lenstronomy orchestral-ai
ollama pull llama3.1:8b
.venv/bin/python batch_run.py
```
