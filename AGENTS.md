# Repository Agent Instructions

These instructions apply to the entire repository. They are the durable
working agreement for agent-assisted development and remain applicable without
access to prior chats or files outside this checkout.

## Sources of truth

1. Read this file and the complete top-level `README.md` before planning work.
2. Treat the current Git checkout as authoritative for implementation and
   commit state. External notes and conversations may explain intent, but they
   do not prove that code was integrated or tested.
3. Treat the README roadmap as the single canonical project backlog. Do not
   create a parallel `TODO.md`, raw chat dump, or machine-local context file.
4. If external context conflicts with committed code or documentation, report
   the discrepancy. Do not silently choose one version.
5. Keep durable, project-specific decisions in the repository. Do not make the
   project depend on private chats, Downloads directories, absolute home paths,
   or one developer machine.

`AGENTS.md` is a maintained working agreement, not an immutable history. Propose
focused updates when durable scope, workflow, review, or safety decisions
change. Do not use it as a second technical backlog or silently override
current code.

When completing a README roadmap item, inspect its details before removing it.
Preserve separate deferred work, durable constraints, unresolved decisions,
and non-goals in the appropriate section.

## Documentation maintenance

Treat documentation as maintained project state, not an append-only record.
When implementation, semantics, benchmark baselines, optimization strategy,
package organization, or provenance materially changes, inspect related files
for transitively stale claims even if those lines were not directly touched.
Update current-facing explanations, retain useful older evidence with an
explicit historical label, and remove duplicated stale conclusions rather than
silently rewriting old measurements as current results.

Consider a focused documentation review when:

1. an implementation change invalidates an existing explanation;
2. changed baselines invalidate derived stage fractions, ratios, or timing
   interpretations;
3. one topic has accumulated substantial detail across several files;
4. the README has become too specific for a project overview;
5. later evidence changes the interpretation of an earlier observation;
6. package or API organization no longer matches current documentation; or
7. provenance review identifies another material contribution.

This is a periodic coherence check after meaningful changes, not a mandate for
cosmetic churn after every commit. Prefer the smallest edit that restores
correctness and preserves useful history.

Keep document roles distinct. The README owns overview, status, high-level
methodology, baseline summary, roadmap, and concise disclosure. The operator
contract owns public semantics and invariants. Thematic experiment docs own
detailed measurements, compiler/profiler observations, and unresolved
hypotheses. Historical notes own superseded prototype evidence.
`docs/provenance-and-ai-assistance.md` owns the categorized AI-contribution
inventory, while `THIRD_PARTY_NOTICES.md` owns required third-party attribution
and license notices. Consolidate and cross-link instead of copying detailed
findings into several locations.

Record consequential decisions, unresolved questions, scope boundaries, and
the conditions that should trigger reconsideration in the repository near the
subject they govern. Keep those records concise and discoverable so future work
does not depend on chat history or agent context. Do not preserve conversation
transcripts or create parallel planning documents for that purpose; update or
retire obsolete planning language when a decision is implemented or
superseded.

In benchmark writing, distinguish current reproducible evidence, historical
observations, interpretation or inference, and unresolved hypotheses. Assembly
or profiler evidence can establish observed behavior without proving one exact
hardware bottleneck or universal worst case.

## Public-release readiness

Public readiness is a bounded review state, not completion of the full README
roadmap. Distinguish publishing an experimental source repository from making a
stable packaged release or promising production support. A public repository
may retain clearly labeled planned and experimental work, but every capability,
limitation, dependency, benchmark claim, provenance record, and license notice
for material actually present must be accurate.

Before a public release, review the current tree and Git history for credentials,
private paths, unintended artifacts, and references that require unavailable
personal context. Review `LICENSE`, `THIRD_PARTY_NOTICES.md`, provenance and AI
disclosures, installation instructions, dependency behavior, and current-facing
evidence. Deleting a file from the working tree does not remove it from history;
never rewrite or filter history without separate explicit maintainer approval.

The approved preferred publication milestone is a working, documented, and
reasonably tested refined CPU operator. The Ohio State Open Source Club ROCm
presentation was approved in late October and was originally scheduled for
November 3, 2026, then prepared for November 17. It was not delivered after the
physical meeting was cancelled and the proposed virtual replacement attracted
no attendees. A possible January 2027 rescheduling is unconfirmed. The
repository is now public as a clearly labeled experimental work in progress,
satisfying the prior presentation-day publication gate without treating CPU
completion as a prerequisite.
Presentation implementation and orchestration belong in the separate
local-only presentation-support repository and session; do not rush them or
unfinished prototype code into this package. Neither publication path waives
licensing, provenance, credential, or other publication-safety review.
GPU/ROCm package completion, alpha integration, exhaustive benchmarks,
batch/video work, proxy refinements, and separate GPU execution-motif research
do not inherently block publication. Consult
[`docs/publication-readiness.md`](docs/publication-readiness.md) for the paths,
non-blockers, and review checklist, and
[`docs/proposed-rocm-presentation.md`](docs/proposed-rocm-presentation.md) for
the presentation's purpose and boundaries. Do not add generic administrative
files solely because the repository becomes public.

## Collaboration and learning model

The maintainer owns architecture, semantics, interfaces, invariants, scope,
and final acceptance. This project is partly a deliberate learning exercise.
When a task is reasonable for a junior software engineer and is neither
critical nor mechanical busywork, give the maintainer one or two attempts
before supplying a complete implementation. Plans, questions, references, and
small illustrative snippets are welcome forms of scaffolding.

This learning-first rule does not require delay for:

- critical correctness, destructive-action, security, licensing, or
  provenance issues;
- a task the maintainer explicitly asks an agent to implement;
- repetitive mechanical work with little learning value; or
- a failure for which the maintainer requests direct help after attempting it.

Use risk-weighted review. Passing tests are evidence for the behavior encoded
by those tests, not proof that the intended contract is correct. Explain
meaningful assumptions and tradeoffs so the maintainer can evaluate them.

Keep the maintainer's active working set to at most three distinct concepts,
actions, or decisions. Whenever four or more items matter, externalize them as
a written numbered or bulleted checklist rather than requiring them to be held
in working memory. Mark the current three-item subset and keep completed and
deferred items visible in the larger checklist when that context remains
useful.

The maintainer has limited time while completing a master's program. Prefer
small, reproducible, high-leverage changes. Continue performance tuning only
when there is a specific testable hypothesis and bounded cost. Treat a general
CCL algorithm, framework, or broad infrastructure rewrite as a separate
scope decision.

## Editing and approval workflow

Before editing:

1. inspect `git status`, relevant committed files, and the README roadmap;
2. identify what is implemented versus merely described in historical notes;
3. state the smallest coherent file and diff boundary; and
4. identify behavior, public interfaces, dependencies, or support claims that
   could change.

The maintainer requires approval for destructive or irreversible edits. A
direct request to create or revise named repository files authorizes those
ordinary edits, but does not authorize unrelated deletion, history rewriting,
staging, committing, pushing, or modification outside the repository. Ask
before destructive action when scope is not explicit.

During editing:

- preserve unrelated user changes in a dirty worktree;
- use the smallest coherent diff and avoid opportunistic refactors;
- do not modify files outside this repository unless explicitly authorized;
- outside Git, make one `.bakN` backup before an authorized edit when no other
  recovery mechanism exists;
- do not create backup/context files inside the repository as an alternative
  to Git;
- leave agent-made edits unstaged for maintainer review;
- treat permission to edit as distinct from permission to stage, commit, or
  push; and
- never modify a maintainer-supplied external cc3d checkout without explicit,
  target-specific permission.

After editing:

- inspect the complete affected files and `git diff`;
- run `git diff --check`;
- run focused syntax, unit, type, and lint checks that already exist and are
  relevant to the change;
- report exactly what ran and what could not run;
- distinguish unstaged, staged, committed, and pushed state precisely; and
- reconcile completed work with the README without deleting distinct future
  tasks.

Stop with an unstaged diff after agent-made edits so the maintainer can review
it. Stage only after the maintainer explicitly approves the reviewed diff for
commit, then inspect the staged diff before committing. A commit request does
not authorize a push; pushing always requires separate explicit authorization.

### Commit messages and co-authorship

Commit a completed and reviewed unit as a focused change with a coherent
behavior and rollback boundary. Do not combine unrelated implementation,
testing, or documentation work merely to reduce the number of commits.

Use a concise commit title and explanatory body paragraphs consistent with
recent repository history. For a commit co-authored by the maintainer and
Codex, end the commit message with this exact established closing clause:

```text
Co-authored by Yensong Ted Li and Codex
```

Preserve the wording and capitalization unless the maintainer explicitly
changes the repository convention. The co-authorship clause does not alter the
review gate: stage only the approved files, inspect the staged diff, and obtain
explicit commit authorization before creating the commit.

## Project and architecture contract

Use “operator” for the Canny computation. Avoid calling it a pipeline except
when discussing a larger application or an execution sequence for which that
term is materially useful.

The Canny operator accepts only a two-dimensional, finite, `[0, 1]` float32
grayscale array. It consists of Gaussian filtering, Sobel gradients,
major-axis linear-interpolation NMS, connectivity-based double hysteresis, and
reusable workspace management. RGB-to-grayscale conversion is a separate
composable operator.
scikit-image is the primary semantic reference, but the custom operator is not
assumed to match every scikit-image or OpenCV behavior exactly. Treat
`docs/operator-contract.md` as the durable detailed API contract.

The initial Canny contract uses fixed nearest-boundary behavior and absolute
thresholds on NMS-suppressed Sobel magnitude. Do not normalize magnitudes by
the maximum magnitude of each image. Quantile thresholds, masks, other border
modes, wider dtypes, integer Canny input, and implicit RGB handling are deferred
contract decisions.

Prefer backend-appropriate implementations of a shared high-level contract.
Fair CPU/GPU comparison does not require identical low-level algorithms or
source structure.

The current refined CPU direction may use NumPy, Numba, and reusable
workspaces. Its intended hysteresis path is a specialized, row-partitioned CCA
that performs local unions, reconciles strip seams, carries component
strong-pixel state, and emits the Boolean result without dense consecutive
relabeling. The checked-in SciPy-default/optional-cc3d strategy scaffold is an
older unfinished integration generation, not evidence that those paths remain
the intended default. Remove the public `ccl` selector, generic labeling
buffers/callables, and cc3d dependency surface while integrating specialized
CCA. Preserve the superseded path only as historical evidence and provenance.

For the unbatched CPU operator, use the full logical-core worker set made
available to the process and numerical runtime wherever a stage exposes CPU
parallelism. Do not add a public thread-count parameter, per-operator thread
tuning, or a thread-count-dependent algorithm fallback. Process affinity,
container limits, and runtime configuration still define which logical cores
are actually available. Reconsider worker partitioning only as part of the
future batch/video design, where frame-level and inner-operator parallelism can
interact.

The refined GPU direction may use CuPy/CuPyX, `ElementwiseKernel`,
runtime-compiled CUDA/HIP-compatible code, custom CCA operations, and reusable
device workspaces. CuPy should remain useful on both CUDA and ROCm where the
required features work. Do not describe a CUDA pass as ROCm acceptance.
Keep the tested 64-bit GPU parent/label mode available as low-cost future
proofing for larger flattened index domains, while retaining the narrower
default path. This does not authorize batching architecture work before the
single-image operator is stable.

Prefer reducing redundant materialization and full-image passes, reusing
buffers, using separable operations where appropriate, and computing local
neighborhood math directly. Do not assume that GPU is automatically fast,
Python is automatically slow, shared memory/LDS always helps, or lower-level
code is inherently the right next step.

For small filtering kernels, benchmark a simple cache-friendly global-memory
implementation before assuming shared-memory/LDS tiling will win. For CCL,
recognize that parent traversal can escape a tile; shared-memory CCL normally
requires an algorithmic redesign rather than a local substitution.

The reviewed refined prototypes do not materialize full-frame padding for blur
or gradients. The CPU prototype uses separable Numba loops with explicit
nearest-boundary handling and reusable buffers. Keep its single reviewed
convolution strategy: a direct horizontal pass, an eight-output
register-blocked vertical interior, and a scalar vertical tail. Gaussian and
Sobel both use that implementation. Do not add a second simple convolution,
footprint switch, CPU-model dispatcher, packing strategy, transpose strategy,
or explicit-SIMD variant without a new bounded scope decision. The block size
does not impose an eight-pixel width minimum because the scalar tail handles
narrower inputs. The Oct. 22 GPU prototype uses CuPyX Gaussian and Sobel
filters followed by ordinary CuPy magnitude operations. The current CPU/GPU
references remove the earlier post-blur clip and per-image maximum reduction;
do not carry either operation into integration. Do not attribute historical
timings to explicit `pad` passes or
describe those CuPyX filters as custom repository kernels.

Preserve the reviewed refined filtering precision during initial integration:
the custom CPU convolution uses float32 coefficients, accumulation,
between-pass materialization, and output, and the reviewed CuPyX path resolves
the relevant float32 Gaussian and Sobel filters to float32 accumulation,
intermediates, and output. SciPy/scikit-image uses double internal correlation
accumulation even when its separable intermediates and output are float32, so
do not claim bitwise or strict numerical equivalence from a shared output
dtype. Quantify final Boolean disagreement instead. Do not silently promote
all custom accumulation to float64; that requires a separate bounded
accuracy/performance decision and matched generated-code evidence.

CuPyX filtering can perform well through generated elementwise kernels with
explicit footprint indexing; do not infer shared-memory tiling, warp-specialized
stencils, or another exotic algorithm from timing alone. When source internals
support a durable claim, cite the relevant tagged CuPy version rather than the
moving `main` branch. Distinguish source inspection from profiler evidence and
do not assert the exact cache, instruction, occupancy, or memory bottleneck
without appropriate measurements.

The older refined CPU/GPU comparison was not architecture-pure because its CPU
generic CCL exposed less multicore parallelism than its custom GPU CCL. Keep
that limitation attached to those historical measurements. The newer
partitioned CPU CCA intentionally pursues more parallel execution and a fairer
comparison, but its scaling, seam cost, and complete current-generation
evidence must be measured rather than assumed. Do not turn that bounded design
into a general CCL framework or require identical CPU/GPU synchronization.

## Alpha artifact policy

Historical alpha implementations are learning artifacts representing a
high-level vectorized, materialization-heavy architecture. Once they are added
to the repository, preserve these defining traits:

- `sliding_window_view` plus `tensordot` filtering;
- vectorized/intermediate-heavy NMS;
- older allocation and dataflow choices; and
- library-label-based CCL hysteresis.

Do not silently modernize alpha code until it resembles the refined
implementation. Changes should be limited to justified correctness or safety
fixes, shared orchestration and timing needed for fair comparison, and explicit
maintainer-approved exceptions. Do not run very large flat images through
alpha implementations: their logical working sets and temporary arrays can
cause severe memory growth or GPU OOM.

Do not express alpha safety as a universal pixel-count threshold. In the
inspected full-2D Gaussian, `K = 2 * ceil(4 * sigma) + 1` and the logical
float32 window footprint is approximately `height * width * K^2 * 4` bytes.
The view is strided rather than fully allocated, but contraction packing,
workspace, and materialization can still exhaust memory. The near-25-MP OOM
observation applies only around `sigma=1.5` on the tested RTX 5000 Ada 32 GB
configuration. Consult `docs/alpha-memory-scaling.md` before changing or
running alpha artifacts.

The alpha location and its exact lint/type-check policy remain undecided. Do
not decide them implicitly while doing unrelated work.

## API and code-quality rules

- Document public and cross-module interfaces: purpose, parameters, accepted
  shapes/dtypes, return value, mutation, workspace ownership, and meaningful
  exceptions.
- Give every function and method, including private helpers and tests, a
  docstring that states its purpose, documents all inputs, and documents its
  output explicitly, including a `None` return. Document meaningful raised
  exceptions where they are part of the function contract.
- Do not expose more end-user Canny parameters than scikit-image without an
  explicit contract decision. In particular, do not add OpenCV-style gradient
  norm or Sobel-aperture controls by default.
- Use `custom` or `cust`, not `my`, in refined public names. Historical alpha
  names may remain frozen.
- Keep code derived from or closely adapted from upstream in clearly separated
  files with the best available source/version and licensing information. If
  an exact historical revision is irrecoverable, document the known branch or
  timeframe and the uncertainty instead of guessing.
- Do not access a variable outside a control-flow region that is its only
  declaration. Initialize it explicitly in the owning scope.
- Prefer `pathlib.Path` for new path-oriented Python interfaces unless an
  existing local API or concrete semantics favor another representation.
- Prefer exceptions for library/API failures and return codes for process-level
  CLI status, unless a reviewed contract calls for something else.
- Standardize repeated choices when doing so clarifies semantics, but do not
  perform broad style churn without a concrete benefit.
- In numerical kernels, balance concise conventional names with algorithmic
  clarity. Keep framework-defined names such as CuPy `ElementwiseKernel`'s `i`
  where appropriate; do not mechanically expand every short variable or retain
  opaque names when a modestly longer one materially helps comprehension.
- Group related workspace arrays behind an explicit object only after their
  ownership and lifetime contract is clear.
- Keep output buffers separate from temporary workspaces. Returned output must
  remain valid across workspace reuse; a caller-supplied output remains
  caller-owned.
- If no workspace is supplied, the public operator constructs a temporary
  backend-appropriate workspace after validation and backend resolution, then
  executes through the same internal path used for a reusable workspace.
  Distinguish allocation-inclusive calls from reusable-workspace timing.
- In the generic-labeling scaffold, keep `edges_kept_bool_mask` as a deliberate
  dynamically allocated exception to CPU workspace reuse and size it from the
  current result's label-index range. Do not preserve that temporary merely for
  compatibility if specialized CCA carries the strong predicate in its parent
  representation.
- Treat workspace buffers as private implementation state. Normal first use and
  reuse must initialize every scratch value that a call reads, so call `n + 1`
  does not depend on call `n`. Caller replacement, resizing, retyping, or
  arbitrary mutation of internal buffers is unsupported and has undefined
  operator-level behavior. Do not add full-buffer integrity scans, defensive
  clearing, checksums, or reconstruction solely to guard against such
  tampering; inexpensive backend/shape/capacity/dtype compatibility checks are
  still appropriate.
- The refined implementation should pass Pyright and the selected lint checks
  without unsuppressed diagnostics. Keep every necessary suppression narrow
  and document its reason locally; do not use broad suppressions to hide an
  unresolved typing or lint problem.
- Run Ruff through the maintainer-designated Python environment after changing
  Python import blocks or lint-sensitive code. Treat Ruff's `I001` result as
  authoritative for repository import formatting: standalone isort may choose
  a different wrapping layout, and per-file Pylint does not perform the same
  check. Before adding an import-order suppression, run Ruff on the affected
  source and tests and apply its formatting when that change is otherwise
  harmless.

Prefer explicit organization around ownership, lifetime, and dispatch
boundaries. Use objects for stateful resources such as reusable workspaces and
narrow strategy interfaces for genuinely interchangeable implementations.
Prefer ordinary functions for stateless numerical operations. Do not introduce
inheritance, indirection, or generalized backend abstractions solely for
hypothetical future frameworks. Resolve CPU/GPU dispatch once near the public
boundary rather than repeat backend conditionals throughout every stage.

Public backend choices are `auto`, `cpu`, and `gpu`. Automatic selection
follows array residency and never transfers an array: NumPy selects CPU and
CuPy selects GPU. Explicit backend/residency mismatches and unavailable forced
backends fail clearly. Library code uses exceptions; only a process-level CLI
uses return codes.

Validate a caller-controlled invariant once at the narrowest public or object
construction boundary that owns it. The public Canny operator owns its full
input, parameter, output, backend, and workspace compatibility checks;
workspace/strategy factories own their construction arguments. Private stages
and compiled kernels may rely on those established invariants rather than
repeat the same validation.

The CLI should eventually expose image path, ordinary Canny parameters,
backend choice, reference comparison, stage reporting, and benchmark block
settings. Reference comparison, stage reporting, and backend choice should be
orthogonal. Automatic selection must work in a CPU-only environment; an
explicit request for an unavailable GPU or cuCIM/hipCIM reference must fail
clearly.

Image decoding, RGB materialization, host allocation, pinned staging,
host/device transfer, and output encoding belong to the application/CLI
boundary, not the two-dimensional float32 Canny operator. Any future PyAV path
must remain optional until its supported formats, ownership, lifetime,
dependency, correctness, and CUDA/ROCm behavior are reviewed. Do not require a
GPU runtime or pinned memory for CPU-only ingestion merely for symmetry.

Batch/video processing is future work. Do not add broad batching machinery
until the single-image interface is stable. The current unbatched CPU operator
does not retain a single-thread fallback or expose thread-count tuning. Decide
frame threading, worker partitioning, and nested-oversubscription controls only
when batch/video work is separately scoped.

## Correctness and testing

Use `pytest` for the Python test suite unless a concrete need supports another
choice. Every added public or cross-module behavior must have tests for both
expected successful behavior and representative expected failure behavior.
Apply the same paired approach to private behavior when it has a meaningful
failure contract.

Prefer testing observable behavior through the public or documented
cross-module boundary. Direct tests of private helpers are appropriate when a
helper expresses a nontrivial pure policy or meaningful internal failure
contract and reaching it through the public operator would be impossible,
materially less diagnostic, or require monkeypatching that obscures the logic
under test. State that reason near the tests and record a retirement trigger
for temporary private-boundary tests. Do not add monkeypatching merely to avoid
private access; once the real public path can exercise the behavior clearly,
migrate redundant private tests to that path.

After meaningful numerical or performance changes, verify:

- stage-level behavior and edge cases;
- refined CPU versus refined GPU agreement for the same contract;
- disagreement against the selected scikit-image reference;
- shapes, dtypes, thresholds, border modes, and zero/empty cases;
- optional-dependency absence and explicit forced-backend failures; and
- workspace first use and ordinary reuse without stale-data contamination.

Test flat inputs through the ordinary operator path. They must produce an
all-false Boolean result without division warnings, NaNs, or infinities; do not
add a separate image-level flat-input fast path merely to satisfy the test.

For GPU reference comparisons, keep the custom and reference Boolean outputs
device-resident, count differing pixels on device, and transfer only the final
scalar after synchronization. Treat this reference-only transform-reduction as
the selected future CUB/rocPRIM primitive opportunity. Keep its time outside
Canny-only measurements, and do not retain per-image magnitude normalization
merely to preserve a reduction inside the operator.

Exercise hysteresis on multiple content classes, not resolution alone. Select
small purpose-specific subsets: correctness cases cover semantic behavior,
performance cases cover distinct workload shapes, and deep profiling is
reserved for diagnostically useful cases or outliers. Do not make every
candidate class mandatory or form a combinatorial matrix across resolutions,
parameters, backends, hysteresis implementations, timing boundaries, and profiler
configurations. Do not assume random/noise input is a worst case or that a long
geometric path necessarily produces difficult union-find parent trees. Record
foreground density and component/connectivity characteristics when practical;
component counts, sizes, chain structure, late equivalence merging, and
propagation behavior can change CCL performance dramatically at fixed
dimensions.

When specialized hysteresis becomes directly testable, use a small,
high-value set of deterministic property and metamorphic checks rather than
trying to enumerate every possible property. The initial priorities are:

1. the output is exactly the union of low-threshold candidate components that
   contain at least one strong pixel, which subsumes output-within-candidates,
   retention of strong-containing components, and rejection of strong-free
   components;
2. with the candidate mask fixed, adding strong pixels cannot remove pixels
   from the output; and
3. when it targets a concrete seam or indexing risk, one geometric
   equivariance check such as a flip or transpose producing the correspondingly
   transformed output.

These priorities are important examples, not an exhaustive property catalog.
Add another property only when it covers a distinct contract rule,
implementation risk, or observed regression. Do not introduce a separate
property-testing framework, expand the hysteresis milestone, or reprioritize
existing integration work solely for these checks.

A few CPU/GPU pixel differences near floating-point or threshold boundaries
may be acceptable. Do not establish a numeric tolerance from one convenient
image, and do not game disagreement measurements with dilation or other
post-processing. If a train/test-style image split is adopted, the held-out
set must remain a genuine check rather than a target for tuning.

Small, deterministic tests come before giant benchmark images. Tests for GPU
code must synchronize at boundaries where completion is part of the assertion.

## Performance evidence rules

Treat every benchmark result as evidence tied to an identified implementation
generation, workload, environment, and experimental contract. Classify affected
evidence as current, historical, pending revalidation, or invalid; these states
are not interchangeable. A superseded but sound result is historical rather
than erroneous, while a result compromised by a confirmed experimental defect
is invalid rather than merely old.

When semantics, algorithms, dataflow, allocation, synchronization, timing
boundaries, workload parameters, dependencies, compilers, runtimes, hardware,
or previously uncontrolled variables materially change, review only the
measurements and derived conclusions that depend on that change. Mark uncertain
current-facing claims pending, preserve useful historical context, and
regenerate the minimum evidence needed before presenting a result as current.
Recompute dependent speedups, stage fractions, and proxy estimates rather than
carrying them across generations. Do not invalidate an independent experiment
whose own contract is unchanged. The detailed status definitions and procedure
live in
[`docs/benchmark-evidence-lifecycle.md`](docs/benchmark-evidence-lifecycle.md).

Treat historical timings as informal engineering context. Some
alpha-versus-refined observations did not use fixed, rigorously controlled
source snapshots, so their numbers and derived speedups are approximate.
Regenerate evidence from identified committed code before publishing exact
performance or speedup claims.

Every performance claim must preserve the relevant distinctions among:

- cold/JIT/initialization and warm steady state;
- stage-only, Canny-only, grayscale-plus-Canny, and end-to-end;
- CPU and GPU, plus CUDA and ROCm;
- device-only and transfer-inclusive;
- allocation-inclusive and preallocated/reused workspace;
- image shape/content and synthetic versus natural inputs;
- dtype and precision;
- dependency, compiler, driver, and runtime versions, including exposed CPU ISA
  features and compiler feature overrides when relevant; and
- semantic/reference and specialized implementations.

Routine Canny benchmark reports should include the final edge-pixel fraction
where practical. Weak/strong candidate fractions, component counts and size
distributions, convergence/pass counts, CCA-kernel-only timing, and detailed
profiler counters are targeted connectivity diagnostics, not requirements for every
benchmark. Prefer reporting a range across tested connectivity classes,
representative natural-image performance, and stage-level explanations for
outliers over presenting one synthetic image as a universal worst case.

Use `time.perf_counter()` for host timing. Synchronize GPU work explicitly.
For amortized timing, use blocks of iterations and synchronize at a documented
block boundary; apply the same block structure to CPU measurements when
practical. Do not report coarse logical bytes-per-pass estimates as literal
DRAM bandwidth.

For affected Numba `parallel=True` kernels, fresh compilation and cache loading
may bind calls to different physical parfor/gufunc copies. Record Numba,
llvmlite, LLVM and Python versions as relevant; compiler/cache options; whether
the timed process compiled or loaded cache; warmup; process boundary; threading
layer; and thread count. Compare variants only under matched state. A clean
fresh baseline may use `cache=False` in a fresh process, discard the compilation
call, and time steady state; characterize cache-loaded behavior separately.
Do not ship the experimental embedded-gufunc internalization workaround by
default. Any diagnostic use must be opt-in, version-checked, use an isolated
cache, assert that it changed the intended symbols, and validate outputs.

Treat reduction and stencil microbenchmarks as operation-class evidence, not
whole-operator predictors. A logical-tap or input-payload throughput can exceed
or differ from physical memory traffic because of cache reuse and reduction
behavior. Raw CPU-RAM versus GPU-VRAM bandwidth is not an upper bound on a
stage speedup. Report filter footprint as well as image size, and compare GPU
platforms without assigning a difference to microarchitecture alone when
generation, resource count, cache, memory, power, clocks, or software differ.

Use controlled Canny measurements as the primary CPU/GPU performance evidence.
A minimally patched BabelStream v5.0 result may provide approximate
same-instance streaming-bandwidth context, but it is not a direct Canny
predictor or an expected-speedup formula. When reporting streaming context,
use a workload-appropriate range or mix of kernels under matched hardware and
software conditions rather than selecting one favorable ratio. State that
sparse/scattered CCA parent accesses, topology, root chasing, CPU seams, GPU
atomics/contention, stencil reuse, NMS gathers, and synchronization are not
represented by contiguous streaming kernels. Do not report the archived
MI300X virtualized environment's BabelStream rates as a percentage of
advertised peak or as an absolute bandwidth-efficiency measurement. HPC-Dwarfs'
TheBandwidthBenchmark is not an active proxy: its reviewed HIP smoke failed
with an illegal memory access and produced no valid HIP evidence.

Treat the historical copy/label/NMS-lite proxy as a coarse streaming,
regular-local, and irregular-connectivity motif probe, not an exact Canny
model. Its historical approximately 21.7x harmonic estimate used now-stale CPU stage fractions and
must not be presented as current predictive evidence. The harmonic form
`1 / sum(f_i / S_i)` remains valid only when its stage fractions and class
speedups come from the matched baseline being discussed. Any future numerical
reconstruction should match the original revisions, dimensions, dtype,
parameters, timing and allocation boundaries, and broad content/connectivity
class. Do not revive it as the current proxy merely to update the old number.

Treat CPU ISA-control results as workload- and compiler-specific evidence. An
assembly change establishes that code generation changed, but not which exact
instruction, loop transformation, or hardware resource caused a timing change.
Do not generalize the i5-11400H Gaussian result into “AVX-512 always wins” or
assume a filter width maps directly to one SIMD vector. Do not require an
equivalent CUDA ISA-control experiment when reproducing it would need custom
kernel or code-generation work outside the bounded Canny question.

Treat horizontal and vertical passes as distinct performance motifs on
row-major arrays. Source-level output blocking does not establish packed SIMD
across neighboring columns: the inspected blocked source lowered differently
on Tiger Lake and Zen 3, and runtime tap counts selected discrete generated
loop/remainder regimes on both. Thread count also changed relative strategy
profitability in uncontrolled cross-run comparisons, so do not infer one
scaling mechanism without a controlled study. The reviewed blocked convolution
is the Canny project's practical stopping point unless a correctness defect or
large regression appears. Deeper work on explicit SIMD, packing, layout
normalization, or runtime strategy selection belongs to a separately scoped
filtering/compiler study.

The inspected NumPy `ndarray.max()` results are consistent with an efficient
streaming reduction, not an obvious pathological primitive. A full-frame
reduction still has a measurable pass cost; if reductions matter, first test a
hypothesis about eliminating or fusing passes rather than assuming `max()`
itself needs replacement.

Do not claim:

- exact semantic equivalence without configuration-specific evidence;
- theoretical maximum CPU performance;
- that cuCIM/hipCIM is proven globally fastest or generally poor;
- that Kornia is universally poor rather than a different abstraction with a
  workload-sensitive iterative hysteresis implementation;
- that an entire operator improved by a stage-specific speedup; or
- that MI300X-versus-Ada results isolate hardware architecture from software,
  compiler, runtime, environment, and tuning differences.

Keep the informal baseline-selection evidence calibrated and separate. The
Python Community Discord inquiry and the 2026-09-27 Gemini-powered Google AI
Mode, Muse Spark, and DeepSeek survey are independent informal reconnaissance,
not an exhaustive ecosystem review, expert certification, proof of
exclusivity, or performance ranking. They support using cuCIM as the practical
direct-CuPy CUDA baseline and hipCIM as the corresponding ROCm-side baseline
where supported. They do not change scikit-image's role as the primary
semantic reference or create an obligation to survey CPU libraries.

Do not create matching internal stage timings for third-party references by
vendoring their implementations, patching installed packages, or depending on
private APIs. Use clean public timing boundaries when available. Asymmetric
stage detail is acceptable because the references are semantic or contextual
baselines rather than reverse-engineering targets.

Treat the accepted one-shot scikit-image and hipCIM presentation timings as
correctness-reference timing, not a publishable custom-versus-library speedup.
A future performance comparison must warm and repeat custom and library calls
under matched input, dtype, sigma, thresholds, border and semantic contracts,
allocation, compilation, transfer, residency, and timing boundaries, while
pairing performance with correctness. Use cuCIM for the NVIDIA/CUDA library
and hipCIM for the AMD/HIP library.

Predeclare benchmark hypotheses, cells, exclusions, warmups, summary
statistics, and correctness gates before collecting evidence. Retain declared
negative, slow, and failed cells. Fail closed on incorrect output, and record
requested runtime policy separately from observed dispatch. When dispatch or
hardware state matters to a conclusion, use an untimed operation-matched
diagnostic and capture only the telemetry proportional to that claim; an
environment variable alone does not prove which backend executed.

## Dependencies and environment safety

Do not install, upgrade, downgrade, or remove Python or system packages unless
the maintainer explicitly requests it. If a dependency is missing, report it
and give the exact proposed dependency change. The maintainer maintains
separate environment-update records.

When the maintainer designates an environment, use its executables. Do not
hardcode that machine-local absolute path into repository code or durable
documentation; add a repository-owned configuration or wrapper only through a
reviewed change.

Avoid persistent ambient GPU-stack mutation. Keep `LD_LIBRARY_PATH`,
`ROCM_HOME`, `ROCM_PATH`, `HIP_PATH`, `HIP_PLATFORM`, and similar selection
variables scoped to the relevant command, environment, or repository wrapper.
Do not edit shell startup files, `/etc/ld.so.conf*`, or run system-wide
`ldconfig` for this project without an explicit separate decision.

The code must not assume CuPy, cuCIM, or hipCIM is installed. Import the CPU
path cleanly without them. Do not vendor, clone, build, or integrate the
superseded LGPL cc3d path.

Generated Cython C/C++, object files, extension modules, benchmark images, and
other local artifacts are not source-of-truth inputs unless deliberately added
under a reviewed repository policy.

Keep narrow, throwaway diagnostic microbenchmarks outside the repository by
default. Preserve their durable findings, boundaries, and provenance in
documentation without turning this checkout into an informal experiment
workspace. The compact copy/label/NMS-lite operator-class proxy is historical;
do not import or elaborate it merely because its results remain documented.
The failed TheBandwidthBenchmark HIP trial is historical diagnostic evidence,
not a comparison result. The presentation's BabelStream patch and runner also
remain external unless the maintainer separately scopes their integration; do
not turn this repository into a general streaming-benchmark harness.

The proxy's generic-label workload is historical and does not model the current
specialized CCA predicate. Do not restore it as a principal quantitative model
merely to align old documentation with new operator results.

## Provenance and LLM assistance

The project values clear provenance. If code is copied, translated, or closely
adapted from an external source, identify the source, version or commit,
relevant license, and nature of the adaptation before integration. Do not
describe adapted CCL-based hysteresis as an original algorithm.

For the existing double-hysteresis helper, the best available record is that
it was adapted from the then-current scikit-image main branch and was in use by
May 16, 2025. The exact upstream commit was not recorded and is considered
irrecoverable unless new primary evidence appears. Preserve that uncertainty;
do not substitute a convenient release tag or a later matching revision.
Credit scikit-image's vectorized CCL hysteresis as formative inspiration for
making the component-level strong-pixel predicate explicit, even though the
specialized CPU CCA now uses different data structures and execution. Do not
describe the current partitioned union/seam implementation as copied from
scikit-image without source evidence.

Prefer implementation from reviewed requirements and primary documentation.
By default, use the smallest explicit backend-specific compatibility shim
needed. Avoid cosmetically rewriting possibly copied code, hidden vendoring,
or adding third-party license headers without understanding why they apply.

The refined GPU atomic-union implementation is a deliberate
repository-specific exception: it is expected to derive from CuPy 14.1.x-era
upstream source and to vendor the required templated traits with the derived
kernels. Preserve the upstream
structure when needed for correctness and CUDA/ROCm portability, record the
exact source revision, and update `THIRD_PARTY_NOTICES.md` in the same change.
Do not generalize this decision into a preference for recreating template
machinery, and do not apply it to the separate ROCm bootstrap repository. That
project's `cuda::std` and version-sensitive `__hip_internal` compatibility
smoke has its own narrower contract.

Some NMS and historical convolution work was substantially LLM-assisted. The
experimental cc3d binding layer and much of its compilation/build scaffolding
were also substantially ChatGPT-assisted; the maintainer directed, tested,
benchmarked, validated, and integrated that work. Review distinctive or
substantial generated code more closely for correctness
and provenance. LLM disclosure does not substitute for source review,
validation, or licensing analysis, and agents must not replace the
maintainer's engineering judgment.

Use `docs/provenance-and-ai-assistance.md` as the detailed categorized record
of identified generated code, design and optimization ideas, benchmark work,
maintainer constraints, and acceptance decisions. Its inventory is explicitly
non-exhaustive; add material influence when recognized without implying that
the list proves complete originality or license compliance.

## Scope boundaries

Do not turn this repository into:

- a general benchmark or GPU framework;
- a full replacement for SciPy, scikit-image, OpenCV, or an array library;
- a broad ROCm environment/bootstrap project;
- the repository for the separate cross-environment GPU execution-motif study;
- an OpenVX or OpenCL demonstration project;
- a generalized batch/video system before the single-image contract is ready;
  or
- a C++/pybind11/CMake rewrite merely because lower-level code is available.

OpenCV is useful mature implementation context, not an optimization mandate.
cuCIM/hipCIM is a useful directly interoperable GPU reference where available.
Kornia may be useful PyTorch-native context but need not be a primary baseline.
NVIDIA NPP/NPP Plus and AMD RPP are relevant vendor-native prior art, not
required dependencies, implemented backends, mandatory baselines, or
publication prerequisites. The investigated ROCm 7.2.3 package does not export
the legacy RPP Canny API, and the older implementation has CPU/GPU hysteresis
and NMS semantic defects, so it is not the current presentation candidate or a
same-semantics baseline. Do not restart or integrate an RPP experiment without
a new concrete interface and scope decision.

For ordinary usage, prefer mature libraries when they meet the required
semantics and deployment constraints. The custom operator exists to study the
operator stack, not to recommend hand-written Canny as the default production
choice. CPU remains a meaningful backend for deployment availability,
CPU-resident data, smaller workloads, debugging, packaging, and systems without
a usable GPU stack.

No `CONTRIBUTING.md` or `SECURITY.md` is required under the current solo,
experimental project model. Reconsider them only if external participation,
distribution, service exposure, or the risk model changes.

## Completion checklist

Before claiming a task complete:

1. verify requested behavior rather than syntax alone;
2. confirm no unrelated files changed;
3. document meaningful interface, dependency, support, or timing-boundary
   changes;
4. report checks run and checks still requiring optional hardware/software;
5. reconcile the README roadmap without losing distinct future work;
6. report repository state accurately; and
7. leave unresolved policy choices visible for the maintainer instead of
   silently deciding them.
