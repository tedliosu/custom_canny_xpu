# Repository Agent Instructions

These instructions apply throughout this repository. The maintainer owns
architecture, public semantics, interfaces, invariants, scope, and final
acceptance.

## Authority and orientation

Treat the current Git checkout as authoritative for implementation and commit
state. Treat repository documentation as the durable record of intended
contracts and decisions. Report discrepancies with code, external notes, or
handoffs. External prototypes and earlier sessions can explain intent. Verify
integration and testing from the checkout and identified evidence.

For a successor handoff, read this file, the complete top-level README, and
the relevant references below before planning work. For a bounded follow-up,
read this file, the relevant README sections and roadmap order, and the
applicable references, code, and tests. Follow every route that materially
applies. Broaden the review for changes to shared invariants, dependencies,
provenance, publication, or several operator stages.

| Work | Read before planning or editing |
| --- | --- |
| Canny or grayscale API, numerical stages, backend dispatch, or workspace | [Operator contract](docs/operator-contract.md), affected implementation and tests. For specialized CCA, also read the [integration contract](docs/operator-contract.md#cpu-hysteresis-integration-transition) and [prototype architecture](docs/historical-engineering-notes.md#architecture-evolution). For NMS, see the [boundary correction](docs/historical-engineering-notes.md#oct-22-major-axis-nms-conformance-correction). |
| CPU filtering strategy, precision, or generated code | [Operator numerical contract](docs/operator-contract.md#parameters-and-numerical-semantics) and [filtering and reduction experiments](docs/filtering-and-reduction-experiments.md). |
| Benchmarking, timing claims, or library comparison | [README methodology](README.md#benchmarking-contract), [benchmark evidence lifecycle](docs/benchmark-evidence-lifecycle.md), and the relevant experiment notes. |
| Application, CLI, decode, or transfer | [Package organization](README.md#package-organization), [README roadmap](README.md#roadmap), [backend and transfer contract](docs/operator-contract.md#backend-selection-and-transfers), and, for measurement, [application timing boundaries](docs/benchmark-evidence-lifecycle.md#application-ingestion-and-comparison-scopes). For PyAV and pinned buffers, see the [ingestion experiments](docs/historical-engineering-notes.md#november-26-single-image-ingestion-experiments). |
| Alpha artifacts or memory-sensitive alpha runs | [Alpha memory scaling](docs/alpha-memory-scaling.md), the relevant [historical notes](docs/historical-engineering-notes.md), and the preservation rules below. |
| Third-party code, source adaptation, or provenance | [Provenance inventory](docs/provenance-and-ai-assistance.md#third-party-algorithm-and-source-provenance), [third-party notices](THIRD_PARTY_NOTICES.md), and the applicable upstream source and license. |
| Publication, support claims, or presentation handoff | [Publication readiness](docs/publication-readiness.md) and, when relevant, the [presentation record](docs/proposed-rocm-presentation.md). |

The [README roadmap](README.md#roadmap) is the sole technical backlog. When
completing an item, inspect its details and preserve distinct deferred work,
unresolved decisions, and durable constraints in their owning sections. Keep
project decisions discoverable without personal paths, private chats, or a
separate planning file.

## Collaboration and learning

For work suitable for a junior engineer with meaningful learning value, give
the maintainer one or two attempts before supplying a complete solution. Offer
scaffolding through plans, questions, references, or small examples. This
does not require delay for critical correctness, destructive-action,
security, licensing, or provenance issues, explicitly requested implementation,
repetitive mechanical work with little learning value, or a failure the
maintainer has attempted to resolve and now requests direct help with.

Keep the maintainer's active working set to at most three concepts, actions,
or decisions. When more matter, use a written checklist and mark the active
subset. Keep relevant completed and deferred items visible. Use small,
reproducible changes and explain consequential assumptions and tradeoffs.
Review in proportion to risk. Passing tests show the behavior that was
asserted. Review whether those assertions encode the intended contract.

## Editing, review, and Git

Before editing, inspect Git status, the affected committed files, and the
roadmap. State the smallest coherent diff, distinguish checked-in work from
prototype evidence, and identify any affected behavior, interfaces,
dependencies, or support claims.

- A direct request to create or revise named files authorizes those ordinary
  edits. Destructive or irreversible action requires explicit approval.
  Preserve unrelated work and keep the diff focused. Changes outside this
  checkout require explicit authorization. For an authorized edit outside Git
  with no other recovery mechanism, make one `.bakN` backup first. Keep
  backup and context copies out of this repository.
- Leave agent edits unstaged for maintainer review. Explicit approval of the
  reviewed diff for commit is required before staging. Stage only the approved
  files and inspect the staged diff. Obtain explicit commit authorization
  before committing. Pushing requires separate explicit authorization, which
  a commit request alone does not provide. Verify the intended commit and
  remote branch before pushing.
- Commit focused units with a concise title and explanatory body paragraphs
  consistent with recent history. End co-authored commit messages with the
  exact closing line below.
- After editing, inspect the complete affected files and diff, run
  `git diff --check`, and perform the checks appropriate to the work.
  Report what ran, what remains unverified, and the exact unstaged, staged,
  committed, and pushed state.

```text
Co-authored by Yensong Ted Li and Codex
```

## Operator and implementation boundaries

Use “operator” for the Canny computation. Use “pipeline” when the larger
application or an execution sequence is material. Keep initial integration
focused on the single-image operator. Treat batch/video, general CCL or
framework work, a lower-level rewrite, and broader compiler or GPU
execution-motif research as separate scope decisions. Tune performance only
for a specific testable hypothesis with bounded cost.

- Canny accepts a finite, two-dimensional, normalized `[0, 1]` float32
  grayscale array and returns a Boolean array. Grayscale conversion is a
  separate operator. Canny uses absolute thresholds on NMS-suppressed Sobel
  magnitudes, nearest boundaries, and backend-specific minimum shapes. Clamp
  every selected NMS neighbor at both bounds. Preserve zero-magnitude
  exclusion even at a zero low threshold. Omit
  post-blur clipping and per-image magnitude normalization. Consult the
  operator contract before changing numerical or API behavior.
- Resolve `auto`, `cpu`, or `gpu` once at the public boundary. Follow
  native residency, fail clearly on mismatches or unavailable forced
  execution, and keep transfers and decoding at the application boundary.
  Library failures use exceptions. The process-level CLI owns exit status.
- Validate caller-controlled invariants once where they are owned. The
  operator owns image, parameter, backend, output, and workspace compatibility
  checks. Factories own their construction arguments. Use the same execution
  path with a temporary or borrowed workspace. Keep output caller-owned or
  independently allocated, and initialize scratch as needed on every call.
  Internal-buffer tampering is unsupported. Inexpensive compatibility checks
  are appropriate. Full-buffer defensive scans or clearing for tampering are
  outside the contract.
- Hysteresis retains exactly the low-threshold candidates in 8-connected
  components containing at least one strong pixel. The CPU design uses
  strip-local unions, seam reconciliation, and component strong state to
  produce Boolean output directly. Remove the transitional SciPy/cc3d
  selector, generic buffers, and dependency surface during CCA integration.
  The older evidence remains historical.
- Preserve the unbatched CPU full-logical-core worker policy within the
  process and runtime limits. Avoid a thread-count knob, per-operator tuning,
  or an algorithm fallback based on worker count. Use the single reviewed
  float32 separable convolution for Gaussian and Sobel, with a direct
  horizontal pass, eight-output blocked vertical interior, and scalar tail.
  Handle boundaries directly without materializing full-frame padding.
  A new strategy, dispatch rule, or wider accumulation requires a bounded
  decision. The scalar tail handles widths below eight.
- Use backend-appropriate implementations of the shared contract. Keep the
  tested wider GPU parent mode available alongside the narrower default.
  Consult the [GPU union decision](docs/historical-engineering-notes.md#refined-gpu-union-vendoring-decision)
  before integrating its CuPy-derived mechanism. Prefer simple global-memory
  filtering as the initial benchmark before considering shared-memory tiling.
  Parent traversal across tile boundaries makes tiled CCA a separate
  algorithmic question.
- Keep image decoding, materialization, host/device transfer, and serialization
  at the application boundary. Keep CPU ingestion independent of pinned
  memory and GPU dependencies. Keep any PyAV path optional until formats,
  ownership, lifetime, dependencies, correctness, and CUDA/ROCm behavior are
  reviewed. CLI backend choice, reference comparison, and stage reporting
  remain orthogonal. An explicit request for an unavailable cuCIM or hipCIM
  reference must fail clearly.

### Historical alpha artifacts

Preserve the learning artifact's `sliding_window_view` plus `tensordot`
filtering, materialization-heavy NMS, older allocation/dataflow, and library
labeling. Limit edits to justified correctness or safety fixes, shared
orchestration or timing for fair comparison, and explicit maintainer-approved
exceptions. Alpha location and lint/type scope are open decisions.

Read the alpha memory note before changing or running these artifacts. Do not
run very large flat images through alpha implementations. Memory exposure
depends on image size and Gaussian footprint, and the observed OOM behavior
belongs to one configuration. Avoid a universal pixel-count cutoff.

## Code and verification

- Give every function and method, including private helpers and tests, a
  docstring stating its purpose, documenting all inputs, and specifying its
  return value explicitly, including `None`. Document meaningful exceptions
  where they are part of the function contract. For public and cross-module
  interfaces, also document accepted shapes and dtypes, mutation, and
  workspace ownership where applicable.
- Use `custom` or `cust` for refined public names. Keep frozen historical
  alpha names as needed. Retain the reviewed narrow parameter surface.
  Prefer `pathlib.Path` for new path-oriented Python interfaces when suitable.
  Initialize variables in the scope that owns them. Prefer ordinary
  functions for stateless stages and explicit objects for owned resources.
  Introduce abstractions only for a concrete use.
- Run relevant existing syntax, type, and lint checks in the designated
  environment. The refined code should pass Pyright and selected lint checks
  without unsuppressed diagnostics. Explain narrow suppressions locally.
  Run Ruff on affected source and tests after import or lint-sensitive changes.
  Ruff's `I001` governs import formatting. Apply harmless formatting before
  considering an import-order suppression.
- Use pytest. Pair success with a representative failure for added public or
  cross-module behavior and for private behavior with a meaningful failure
  contract. Prefer observable behavior. Direct tests of a private policy or
  helper are appropriate when a public test is impossible, materially less
  diagnostic, or requires an obscuring test double. State the reason nearby
  and give temporary private-boundary tests a retirement trigger.

Apply verification at the boundary the change reaches.

| Change | Evidence |
| --- | --- |
| Documentation only | Check changed claims, references, routes, and consistency with the checkout. |
| Bounded numerical, validation, or performance slice | Run focused stage and boundary checks, relevant lint/type checks, and nearby regression tests. Check workspace first use and reuse where the path is available. Report any applicable integration or optional-backend checks that cannot run. |
| Coherent operator integration | Exercise the normal entry point, numerical boundaries and failure paths, flat inputs, optional-dependency behavior, and workspace/output ownership. Compare final Boolean output against the selected scikit-image reference on representative inputs. Check CPU/GPU agreement once both paths are available, and synchronize GPU assertions where completion matters. |
| Affected performance claims | Review the relevant evidence generation and revalidate only claims affected by the change. |

Flat inputs must produce all-false output without warnings or nonfinite
values through the ordinary operator path. Avoid an image-level fast path for
this test. For testable specialized hysteresis, start with the exact component
predicate, monotonicity when adding strong pixels to fixed candidates, and one
geometric equivariance case when it targets a seam or indexing risk. Keep the
checks deterministic and focused. [The roadmap](README.md#roadmap) carries the
specific stage and backend coverage still needed.

## Performance evidence

Use controlled Canny timings as the primary evidence. Identify the
implementation generation, workload, environment, and timing boundary.
Classify claims as current, historical, pending revalidation, or invalid.
Retain representative correctness evidence, report final edge-pixel fraction
where practical, and recompute dependent ratios when baselines change. Keep
reported observation, interpretation, and unresolved hypotheses distinct.

- Keep warm and cold/JIT, cache-loaded and fresh compilation, reused and
  allocation-inclusive, stage and operator, and device-only and application
  timing distinct. Use `time.perf_counter()` for host timing and explicit GPU
  synchronization. Declare hypotheses, cells, exclusions, warmups, summary
  statistics, and correctness gates. Retain declared negative, slow, and failed
  cells. Fail closed on incorrect output. Verify observed dispatch separately
  when it matters to a claim.
- Exercise hysteresis on distinct connectivity classes as appropriate. Choose
  small deterministic correctness cases before large inputs. Reserve deep
  profiling for diagnostic cases. Record density and topology where useful.
  Avoid declaring a universal worst case from noise or path length.
- Measure Boolean disagreement directly, without post-processing or an
  acceptance tolerance inferred from one image. Keep GPU disagreement counting
  device-resident through the reduction and transfer only the final scalar.
  Time reference comparison separately from the operator.
- Use public timing boundaries for library references. Avoid vendoring,
  patching, or using private library APIs to fabricate matching stages.
  Compare warmed, repeated runs with matched boundaries and semantics before
  claiming a speedup. A CUDA pass does not establish ROCm acceptance.
- Keep the old proxy and failed HIP streaming trial in historical context.
  Treat valid BabelStream data as approximate streaming context. It cannot
  predict Canny performance. Keep experimental generated-code workarounds
  out of the default path. Any diagnostic must be opt-in, version-checked,
  isolated from normal caches, and validated against intended symbols and
  outputs. The linked evidence docs explain the limits of those experiments.

## Dependencies, provenance, and publication

- Do not install, upgrade, downgrade, or remove packages without explicit
  maintainer authorization. Report missing dependencies and the exact
  proposed change. Use designated executables without embedding local paths.
  Scope GPU runtime and loader settings to the relevant command, environment,
  or repository wrapper. Introduce repository-owned environment configuration
  or wrappers through a reviewed change. Shell startup, system loader
  configuration, and system-wide `ldconfig` require a separate decision.
  CPU import and execution must work without CuPy, cuCIM, or hipCIM.
  Do not clone, vendor, build, or integrate the superseded external cc3d
  checkout. Modifying a maintainer-supplied external checkout requires
  explicit, target-specific permission. Leave generated and local experiment
  artifacts out of the repository unless explicitly reviewed as source.
- Before copying, translating, or closely adapting source, review its
  identity, revision, license, and adaptation. Keep derived code separated and
  attribute it in the same change. Preserve uncertainty about the historical
  scikit-image revision. Credit that work as formative for the component
  predicate and record the source of any actual adaptation. Prefer
  implementation from reviewed requirements and primary documentation. Use
  the smallest explicit backend-specific compatibility shim needed by default.
  The planned CuPy-derived GPU union and required traits are a deliberate
  vendoring exception. Record the exact revision and applicable notices when
  integrated. Give distinctive or substantial AI-generated code closer review
  for correctness and provenance. AI-assistance disclosure and third-party
  attribution are separate duties.
- The repository is public experimental source. The CPU-first milestone,
  stable package release, and production support are distinct. Review tracked
  material and history for unintended private content before publication or
  release, along with license, notices, provenance, installation, dependency,
  and evidence claims. History rewriting or filtering requires separate
  explicit approval.
- Keep presentation implementation and orchestration in the separate
  presentation repository. A presentation date does not justify rushing
  package work or waiving release review. Keep narrow external diagnostics,
  wider GPU studies, and cloud bootstrap machinery outside this package
  unless the maintainer separately scopes their integration.

## Documentation maintenance and context recovery

Treat documentation as maintained project state. After a meaningful change,
inspect related claims about implementation, semantics, provenance, package
organization, and timing. Update current claims, label useful older evidence,
and consolidate duplicates. Keep the README for overview, status, methodology,
and roadmap. Keep public semantics in the operator contract, detailed
evidence in thematic docs, superseded observations in historical notes,
AI contributions in the provenance inventory, and license attributions in
the third-party notices. Record consequential decisions and the conditions
for reconsidering them near the subject they govern. Record material
provenance when recognized.

After reported context pressure or detected compaction, check newly made
durable decisions against Git, the README, and applicable references before
the next substantial action. If command errors or forgotten state recur,
pause mutations and re-establish the intended scope and current state. Use a
fresh session if reliability remains doubtful. Keep the recovery bounded and
record only durable decisions that are missing from the checkout.

Before handing work back, verify the requested outcome, check for unrelated
changes, reconcile the roadmap when applicable, and make unresolved
decisions and evidence limits visible for maintainer review.

### Instruction friction triage

If instructions are repeatedly missed or create unexpected friction with the
maintainer around orientation, learning, approvals, or verification, begin
with the commit that introduced this note and restructured `AGENTS.md`.

```sh
git log --reverse --format='%h %s' -S'### Instruction friction triage' -- AGENTS.md
```

Read the first matching commit's message and diff. Compare its intent with
current guidance, what a fresh session actually loaded, and which linked
references the agent consulted. Use the commit as a baseline for diagnosis.
Current repository guidance governs the work.
