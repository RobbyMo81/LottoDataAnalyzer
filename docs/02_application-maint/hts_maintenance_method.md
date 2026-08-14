# HTS-Controlled Maintenance Method — LottoDataAnalyzer

**Status:** ACTIVE
**Purpose:** Apply the controlled maintenance and refactoring method from `C:\Users\RobMo\Rob_Hermes\trading_workflow\07_HTS_Maint.Op` to every future maintenance action, bug fix, refactor, upgrade, or architecture change in this application.

This is an application-safe adaptation of the HTS method. It imports the process, evidence standards, architecture-safety thinking, and change traceability; it does not import trading-specific execution rules into LottoDataAnalyzer.

## Binding control rule

Before future maintenance or refactoring work:

1. Read `AGENTS.md`, this method, the applicable maintenance rules, the open issues list, and the latest journal entry.
2. Read the relevant source, tests, and architecture documentation.
3. For architecture or cross-cutting changes, classify affected layers and failure shapes.
4. Define acceptance criteria and verification commands before implementation.
5. Record the diagnosis before changing code.
6. Do not mark the work complete until evidence, documentation, and handoff are recorded.

## Controlled read order

1. `AGENTS.md` — repository conventions and safety constraints.
2. `docs/02_application-maint/hts_maintenance_method.md` — this controlled method.
3. `docs/02_application-maint/agent_loop_rules.md` — binding maintenance rules, when present.
4. `docs/02_application-maint/agent_loop_workflow.md` — six-phase loop, when present.
5. `docs/01_agent-journal/open_issues.md` — active issue state, when present.
6. `docs/01_agent-journal/agent_journal.md` — latest handoff and prior evidence, when present.
7. Relevant source, tests, and architecture references.

Do not bulk-read the repository. Use issue IDs, symbols, filenames, and dates to route investigation.

## Application layer model

Every non-trivial change must state affected layers and contracts that must remain intact:

| Layer | Name | Examples | Must not break |
|---|---|---|---|
| L0 | Windows/runtime substrate | Python, filesystem, paths, processes, dependencies | Windows compatibility and correct interpreter |
| L1 | Entrypoints/orchestration | `app.py`, launchers, workflow services | Startup behavior and authoritative execution path |
| L2 | UI/observability | Streamlit views, status, logs, reports | Errors remain visible; no false success |
| L3 | Data ingestion/source | CSV loading, stores, validation | Canonical dataset integrity and schema |
| L4 | Analytics/features | Feature engineering, statistical analysis | Feature type/shape contracts |
| L5 | Models/predictions | Training, persistence, prediction generation | Artifact compatibility and valid predictions |
| L6 | Persistence/state | SQLite, model artifacts, experiment tracking | No accidental data loss or unsafe migration |
| L7 | Maintenance/reporting | Journals, issues, maintenance and architecture docs | Traceability and accurate handoff |

## Failure-shape classification

Classify the issue before editing. Use one or more:

- **Stale contract:** caller or test expects an old signature, type, schema, or feature count.
- **Silent fallback:** failure is swallowed and a plausible but incorrect result is returned.
- **Type/shape mismatch:** runtime data does not match the consumer contract.
- **State pollution:** tests or dry-runs mutate production data or generated artifacts.
- **Persistence divergence:** files, database state, and in-memory state disagree.
- **Observability masking:** status reports success while the operation failed or never ran.
- **Environment drift:** behavior differs across Windows interpreters or dependencies.
- **Dead-path drift:** obsolete code, tests, or documentation remain after replacement.

## Standard improvement loop

Use this order for each issue; do not interleave separate issues without explicit scope:

1. **Investigate** — reproduce the issue, inspect actual source, and trace all callers.
2. **Research** — compare project patterns, tests, documentation, and prior fixes.
3. **Plan** — define minimal files, acceptance criteria, risks, and verification commands.
4. **Debate** — consider alternatives for architectural, cross-cutting, or irreversible changes.
5. **Consensus** — confirm consistency with project rules, layer contracts, and data protection; ask Rob when trade-offs are meaningful.
6. **Build** — apply one logical change using `patch` or `write_file`; avoid drive-by cleanup.
7. **Verify** — run targeted tests, the full suite, startup verification when applicable, and a direct runtime probe.
8. **Start next item** — update issues and handoff evidence before beginning another issue.

## Traceability and definition of done

Record for every issue or refactor:

- Issue/task identifier, affected files and symbols.
- Application layers and failure shapes.
- Root cause, complete call chain, and blast radius.
- Minimal change plan and alternatives considered.
- Observable acceptance criteria.
- Targeted, full-suite, startup/integration, and direct runtime verification.
- Regression test added or updated and proof it reaches the intended path.
- Data/state side effects and how they were isolated or prevented.
- Documentation and handoff updates.

Minimum done criteria:

1. Target behavior works with real local data or a deterministic fixture.
2. Relevant regression test passes and exercises the intended path.
3. Full suite passes; warnings and pre-existing limitations are reported.
4. Application startup is verified when imports or entrypoints may be affected.
5. Tracked production CSV/SQLite/model state is not unintentionally mutated.
6. Journal and issue status match the actual result.

## Change-control rules

- One logical change per commit.
- Do not commit unrelated working-tree changes.
- Do not delete or overwrite tracked data without explicit approval and a timestamped backup.
- Use scratch artifacts or isolated fixtures for tests that write models, databases, logs, or reports.
- A test that returns `True`/`False` instead of asserting is not sufficient evidence; independently verify the target path and correct the harness when in scope.
- Public interface, module boundary, persistence schema, feature shape, or orchestration changes require architecture-document updates.

## Evidence record

Use this record in the journal or change note:

```text
Item: <issue or task>
Layers: <L0-L7>
Failure shapes: <classification>
Root cause: <summary>
Change: <files and symbols>
Acceptance criteria: <observable outcomes>
Targeted verification: <command and result>
Full verification: <command and result>
Runtime probe: <command, result, types/shapes>
Data/state safety: <isolation or unchanged-state evidence>
Documentation: <files updated>
Handoff: <next item or blocker>
```

## Handoff requirements

At the end of every maintenance action:

1. Mark the issue accurately as `RESOLVED`, `IN_PROGRESS`, or `OPEN`.
2. Append diagnosis, action, verification, and next steps to the journal when the journal exists.
3. Update the open-issues list and maintenance log when those files exist.
4. Update architecture references when structure or contracts changed.
5. Run `git status`; commit only the intended logical change.
6. State warnings, unverified claims, pre-existing failures, and remaining risks plainly.

The next agent must be able to continue from the files without relying on chat history.
