# Evaluation criteria (locked 2026-12-12, before the research ran)

Source of every criterion: the final PRD (`../prd-tichu-app/prd-tichu-app.md`). Q can change the weights; a change after scoring is recorded as such.

## Decision 1: app stack

Disqualifiers
- S-D1: no build for both Android and iOS from the stack.
- S-D2: the rules engine and bots cannot run headless on a Linux CI machine (INV-5, OKR-1, OKR-2).
- S-D3: no way to use the phone-to-phone link chosen in decision 2 on both platforms.
- S-D4: cannot be built and installed with a Mac and a free Apple account.

| Criterion | Weight | 1 means | 5 means |
|---|---|---|---|
| Link support (both BLE roles or the chosen link, on both platforms) | 25 % | hand-written native code on both platforms | maintained library covers it |
| One codebase for a solo developer with coding agents | 20 % | UI and logic written twice | UI and logic written once |
| Headless simulation speed and tooling | 15 % | slow or awkward off-device runs | fast native-speed runs with a plain test command |
| Bot path (search in background threads, on-device model inference) | 15 % | no workable path | maintained options for both |
| Build and test in Linux CI, agent-friendly tooling | 10 % | most checks need a Mac or a device | unit tests and Android build run on Linux |
| Ecosystem health (releases, backing, risk of abandonment) | 10 % | stagnating or at risk | active, backed, growing |
| Fit with Q's existing skills | 5 % | new language and tooling | known language |

## Decision 2: phone-to-phone link

Disqualifiers
- L-D1: does not connect an iPhone and an Android phone to each other.
- L-D2: needs a server or internet access (INV-3).
- L-D3: cannot hold 4 phones in one game.
- L-D4: needs hardware or a programme membership Q's friends cannot be expected to have.

| Criterion | Weight | 1 means | 5 means |
|---|---|---|---|
| Proven iPhone-to-Android interoperability | 30 % | no shipped example | several shipped apps or open-source projects |
| Reliability of a 4-phone table (OKR-5) | 20 % | frequent drops reported | stable in reports and documents |
| Time to table and setup friction (OKR-6) | 15 % | manual network setup | discover and join in seconds |
| Library maturity in the candidate stacks | 15 % | none; write native code | maintained library |
| Room for a game that survives a host drop | 10 % | topology forbids it | straightforward |
| Build effort and complexity | 10 % | high | low |
