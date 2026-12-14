# Sentinel Range — Coding Agent Rules

1. Work on one step at a time, in order. Do not start the next step until the current step's acceptance tests pass.
2. Never use global randomness. One `numpy.random.Generator(seed)` is created per run and passed as an argument.
3. Never let label columns (`campaign_id`, `stage`, `is_attack`, `scenario`, `attacker_host`, `victim_host`, `campaign_type`) reach a detector or model input. Labels are used only by the evaluator and the dashboard's "ground truth" overlay.
4. Nothing touches a real network. The simulator emits log records only. No sockets to outside hosts, no scanning code, no exploit code.
5. All thresholds, weights and playbooks live in `configs/*.yaml`, not in code.
6. Every module has unit tests. Run `make test` and `ruff check .` before declaring a step done.
7. Commit after each step with message `step N: <name>`.
8. If a requirement is ambiguous, pick the simplest option, write the choice in `docs/decisions.md`, and continue.
