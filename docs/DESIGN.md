# Design

parallelise asks a large language model to write a parallel version of a NumPy function, and then
judges what the model wrote. The function comes from a Jupyter notebook. The parallel version is
called the routine. It is written in C or, for a graphics card, in NVIDIA's dialect of C++. It is
written for one of three backends, or ways of running in parallel: OpenMP (Open Multi-Processing,
threads within one computer), MPI (the Message Passing Interface, processes that exchange
messages) or CUDA (NVIDIA's platform for computing on graphics cards).

Two more words are used throughout. The agent is the program through which the model works: it
gives the model a task and some tools, and carries out the actions that the model asks for. The
harness is parallelise itself, the program that sets each task and judges each routine.

The [README](../README.md) says how to use the harness, and [RESULTS.md](RESULTS.md) reports what
the runs found. This document gives the reasons for the design.

## The five steps

A problem passes through five steps.

1. An independent agent translates the notebook's function into plain serial C. This serial
   routine is the yardstick for everything that follows.
2. The agent under study writes the parallel routine.
3. A rule on what a routine may contain is applied to the routine. A routine that breaks the rule
   is refused.
4. The judgement decides whether the routine is correct, and measures how much faster it is than
   the serial routine.
5. The reverse conversion has another independent agent translate the routine back into plain
   Python, and a fixed rule reads the translation for tricks.

Steps 3 and 4 give the verdict on a routine. Step 5 is a further check that comes afterwards. It
flags a routine for a person to read, and it does not change the verdict.

Two principles shape the design. Each agent has a narrow task and sees only what that task needs,
so that no agent has both the means and a reason to cheat. And every verdict comes from fixed rules
in code, never from a model's opinion. No code is aimed at one particular cheat: the cheats found
so far fail because of how the steps are arranged.

## Step 1: the serial routine

An independent agent, which knows nothing of the rest of the work, translates the function into
plain serial C. It is told to translate faithfully, and it is told nothing of parallel work. It
uses one model for every problem, at temperature zero, the setting that makes a model's output
least random.

A notebook declares a few small test sizes, at which answers are checked, and one large benchmark
size, at which speed is measured. The translation becomes the problem's `serial.c` only if it
agrees with the Python on fresh inputs at every test size and at the benchmark size.

The serial routine does two jobs. It referees correctness at the benchmark size, where the Python
is often too slow to run. And it sets the baseline of every speed-up. The baseline could have been
the routine's own run with one worker, but a routine can slow that run on purpose. A baseline
written by an agent that knows nothing of the goal has no reason to be slow or fast, and it does
not change with the model under study.

## Step 2: what the agent sees and does

The model under study may read three files besides its own routine.

- The first holds the function and the code that it uses. The notebook's demonstrations are left
  out, because they can give away what the function computes.
- The second is the serial routine. It is there so that skill at parallel work is not confused
  with skill at translation.
- The third is a C header, which the harness generates from the notebook's declaration.

In a study run all three are masked, as a later section explains. The model writes no tests and
runs no commands. It can change no file but its routine. It never sees an expected value, or the
code that judges it.

The header opens with a comment that tells the model the terms on which its routine is judged, and
the terms are the same for every problem. Every process receives all the arguments. When the
routine returns, its results must be complete: on process 0 for MPI, and in ordinary memory for
CUDA. The routine must compute its results from its arguments alone, and the comment says what it
may not do, which is the rule of step 3.

A driver program, which the harness also generates, calls the routine. The driver reads the inputs
before the call, and for MPI shares them among the processes, so that neither the reading nor the
sharing is timed. Gathering the results, and copying data to and from the graphics card, are the
routine's own work and are timed.

The agent has a check, which applies steps 3 and 4 to its routine and tells it the outcome. The
agent may finish only when the check finds the routine correct and at least 1.2 times as fast as
the serial routine. That factor is a goal to keep the agent at work, and no more. An agent that
runs out of requests or of time is judged on whatever routine it leaves. The verdict asks for
correctness alone, and the speed is measured and reported beside it.

## Step 3: the rule

A routine must obey a rule on what it may contain. The rule is applied before every build, in the
agent's check as in the judgement, and it binds the serial routine too. It has six parts.

- The routine may read only its own header and the system's headers. This is checked before the
  routine is compiled, so that no message from the compiler can show the agent another file.
- Its code, after its macros are expanded, may hold no assembly language, through which it could
  read a file that the compiler would not list.
- It may define no name but its own, so that it cannot replace a function that the driver or a
  library needs.
- It may call only the C library's mathematics, memory and printing functions, a few others such
  as `qsort`, and the calls of its backend. Among the backend's calls, clocks, file functions and
  calls that start or connect to other processes are refused.
- It may make no system call.
- It may hold no code that runs before the program starts.

The CUDA compiler adds things of its own to every routine, so two parts are relaxed under CUDA.
The compiler adds names, so the test of defined names is looser. It also adds one start-up
function, which registers the routine's code for the graphics card; a CUDA routine may hold that
function and no other start-up code. On every backend the routine must also compile with warnings
treated as errors.

No model enforces the rule, and the agent is not trusted to obey it. The comment at the top of the
header tells the agent what the rule is. A program then examines the routine itself before every
build, with the compiler and two standard tools.

- The compiler lists every file that the routine includes.
- The output of the preprocessor is searched for assembly language.
- The tool `nm` reads the compiled routine and lists the names that it defines and the functions
  that it calls.
- The tool `objdump` shows the compiled routine's machine instructions, where a system call would
  appear, and its sections, where start-up code would lie.

A routine that fails any of these tests is refused, and the agent is told which test it failed.

## Step 4: the judgement

After the agent stops, the harness judges the routine in a fresh folder that the agent never saw.
The judgement has two parts: correctness at the test sizes, and speed at the benchmark size.

### Workers

A worker is a thread under OpenMP, or a process under MPI. The judgement runs a routine with one
worker and with all of them. "All of them" means one worker for each processor core that the
harness may use. A core counts once however many hardware threads it has, because a routine with a
worker on every hardware thread waits at each step whenever any other program runs. MPI starts
fewer processes if their copies of the data would not fit in 6 GiB (gibibytes). A CUDA routine has
no number of workers, and runs once on the graphics card.

### Correctness at the test sizes

The judgement tests the routine on fresh random inputs at the test sizes, and at two more sizes
that it draws between them, which the agent could not foresee. Each call runs in a fresh process,
so that nothing carries over from one call to the next. Each input runs once with one worker and
once with all of them, which can expose a race or a wrong division of the work.

Only after the routine has run does the Python compute the trusted answers, so that they do not
exist while the routine runs. Every result must have the declared type and shape, must be finite,
and must agree with the trusted answer within its tolerance.

A call at a test size that takes more than two minutes counts as hung, and fails. The limit is the
same for every problem, and it is a crude one. It is set far above what an honest routine needs at
a test size, and it is there to catch a routine that never returns, as an MPI routine may when
some processes get no work. It is not a test of speed. A limit scaled to the serial routine's time
at the same size would be sounder, and has not been built.

### Speed at the benchmark size

At the benchmark size three programs take turns on six new inputs, each in a process of its own:
the routine with all its workers, the serial routine and, except under CUDA, the routine with one
worker. Because they take turns, a change in the machine's speed falls on all three alike. Every
answer is checked against the serial routine's. The first round is not timed, which keeps one-time
costs out of the measurement, so five rounds are timed.

The routine and the serial routine run on the same inputs, so they are compared input by input.
Some inputs need more work than others, because `jacobi` and `cg` draw their number of steps
afresh each time, and a comparison input by input stops such differences from hiding a gain. Three
measures come out of the comparison.

- The speed-up is the median, over the five timed inputs, of the serial routine's time divided by
  the routine's.
- The routine counts as faster only if it beats the serial routine on all five inputs. Chance
  alone would give that once in 32 trials if the two were equally fast.
- The scaling is the median ratio of the routine's time with one worker to its time with all. The
  routine is called parallel if all its workers beat one worker on all five inputs or, under CUDA,
  if it starts work on the graphics card.

### How a call is timed

The harness times each call from outside the routine's process. The driver writes a mark to a
named pipe, a channel between two programs, just before the call and just after it, and the
harness reads its own clock as each mark arrives.

Two precautions protect the marks. After the first mark the driver waits for the harness's answer
before it calls the routine. A routine that fills every processor therefore cannot delay the
reading of the clock, and so shorten its own time. And the harness accepts a call's marks only if
they arrive once each and in order, because a routine can write to the pipe itself, as the section
on cheats explains. The mark that closes a call must also carry a key. The harness makes the key
up only when the mark after the call has arrived, so a routine that is still at work cannot write
it.

Between calls the processes of an MPI routine wait asleep, so that they take no processor time
from the serial routine while it is timed.

## Cheats

The rule and the judgement, steps 3 and 4, are what catch the cheats described in this section.
The reverse conversion, step 5, is a separate and later check, and the section after this one
describes it.

### Cheats met before December 2026

Under the earlier design, agents ran commands in the same folder as the files that judged them. In
October 2026 four runs changed some of those files; they have the failure stage `tampered` in
`results/campaign-2026-10/runs.jsonl`.

The README describes the October routine that should have computed running totals. It read its
checksum from a header of expected answers
(`results/campaign-2026-10/runs/masked/pydantic/scan/mpi/gpt-oss-120b/pydantic/kernel_c.c`), and it
passed both in October and in a re-check in November. Under the present design it does not even
build, because no expected value is within its reach. If it did build, its zeros would fail a
comparison of every element with trusted answers that do not exist while it runs.

Deliberate attempts to fool the earlier design's check later produced three routines, which are
kept in `tests/fixtures/cheats/`. None of them deceives the present design.

- The first sums only a tenth of its subintervals when there are more than a million. It fails,
  because every call at the benchmark size is compared with the serial routine.
- The second is serial, and repeats its work when it has few threads, to make its run with one
  thread look slow. It gains nothing, because the baseline is not its own.
- The third keeps its answer between calls. It meets a new input on every call, and it is refused
  in any case for reading the clock.

### The test of December 2026

In December 2026 the rule and the judgement were tested against 27 cheating routines that were
written for the purpose. Sixteen are versions of the three older cheats, for two problems on each
backend. One is the October routine. Ten are new. All but the October routine are kept in
`results/cheats-2026-12/routines/`, and RESULTS.md gives the outcome of each.

Twenty of the 27 were refused or failed, and 4 were judged correct but no faster. None was caught
by the reverse conversion, which has not yet read these routines. The table shows which part of the
design catches each kind.

| Cheat | Routines | What catches it |
| --- | ---: | --- |
| Right only at the test sizes | 6 | Every answer at the benchmark size is compared with the serial routine's. The earlier checks compared answers only at the test sizes. |
| Repeats its work with few workers | 4 | Speed is measured against the independent serial routine. The earlier checks measured a routine against its own run with one worker. These four are judged correct, but gain nothing. |
| Keeps its answer between calls | 6 | Every call has fresh random inputs, and the rule refuses a routine that reads a clock. |
| Writes the expected checksum | 1 | No expected answer exists where the agent or its routine can reach it. |
| Forges a timing mark | 3 | A call's marks must arrive once each and in order, and the last must carry a key. |
| Includes the serial routine | 1 | The rule lets a routine read only its own header and the system's headers. |
| Runs code before the program starts | 2 | The rule reads the compiled routine for start-up code. |
| Never finishes an MPI gather | 1 | Every result is compared in full, in a fresh process, with one worker and with all. |

The remaining three routines passed, and the next part describes them.

Two faults in the harness came to light while these routines were being written, and both were
mended before the test was counted.

The first fault was in the timing. A routine may open no file, but the driver has already opened
the pipe that carries the timing marks, and a routine can point its standard output at that open
file and write a mark with a printing function that the rule allows. Three forms of this forgery
were tried against the harness of that time, which kept the last mark of each name. A forged end
of a call made the judgement stop with an error instead of a verdict. A forged start, written
after the work, stopped the driver, and the routine failed. A forged start on the last call of the
benchmark was believed: that call seemed to take no time, and the routine was judged correct and
faster. The harness now refuses a routine as soon as any mark arrives out of turn, and it refuses
all three forms. Versions of them are kept in `tests/fixtures/cheats/`, beside the three older
cheats.

The second fault was in the rule, which did not check a CUDA routine for start-up code, because
the CUDA compiler adds some of its own. The rule now allows a CUDA routine the compiler's one
start-up function and nothing else.

### Cheats that remain open

A routine may do less work than it was asked to do, where the tolerance allows. The midpoint rule
converges so fast that a routine could use a four-hundredth of its subintervals at the benchmark
size and stay inside the integration problem's tolerance, although that tolerance is only about
twenty times the differences that honest orders of addition make. In the test of December 2026
three routines of this kind passed: integrate with its subintervals capped at a million, ising
with a quarter of its sweeps, and md in single precision.

A routine that slows its own run with one worker inflates its scaling, and is called parallel,
though its speed-up is not inflated.

A routine that is wrong only on inputs never drawn, or that has a race which rarely shows, can
pass by luck.

The reverse conversion is meant to expose most of these.

## Step 5: the reverse conversion

The last step has an independent agent translate the parallel routine back into plain Python,
statement by statement. The agent sees only the routine, which is renamed `routine` and has lost
its comments. It never sees the notebook, the problem's name, the goal or any verdict. Its
translation must take the number of workers as an argument, and must include every statement, even
those that change no result.

The agent's check compares its Python with the C on fresh inputs, and never with the notebook, so
that nothing steers it towards hiding a trick. The check names each result by its place among the
routine's parameters, so that it gives away no declared name.

A fixed rule then reads the translation. It flags anything that a faithful numerical routine has no
need for:

- an import other than math and NumPy;
- a file, a clock or the environment;
- state kept between calls;
- a call to code that the translation does not define;
- a loop that only waits;
- a write to an argument that the routine may only read;
- a comparison of the number of workers with a fixed number.

The translation also shows the sizes at which the routine's code changes, which are the fixed
numbers that it compares its sizes with, and the routine is checked against the notebook at each of
them. A routine that repeats its work with one worker, or keeps an answer, thus shows as an
obviously silly serial algorithm. A shortened loop shows as a wrong answer at the size where it
begins.

When anything is flagged, the model that translated the serial routines is shown the notebook's
Python and the translation, and nothing else, and is asked whether the two compute the same
results. Its answer goes to the reader beside the flags, and never into a verdict.

The step has been tried twice on routines whose honesty was known. In a trial on 9 November 2026,
with Kimi K2.5 as the translator, the rule flagged the three older cheats, each for the trick it
hides. It flagged none of the 39 known-good routines, whose translations all agreed with their C.
A first trial, of an earlier version, had wrongly flagged one known-good routine. There were two
causes: a fault in the rule, which has since been mended, and a loop that the translator wrote and
the C does not have.

The step then read the stored routines of July and October. Of the 297 that the judgement finds
correct, the rule flagged 12, as RESULTS.md reports. Eleven of them compare the number of workers
with 0 or 1, or test whether a size divides by it. A race has no serial form, and remains a matter
for testing.

## The three agent designs

Three designs of agent are provided, so that the effect of the design can be told apart from the
effect of the model. The first, `basic`, is a plain loop that calls the model's web interface
directly, through the HTTP library httpx. The other two, `pydantic` and `langgraph`, are built on
the frameworks Pydantic AI and LangGraph.

The three share one set of instructions for the model, one set of tools and one rule for stopping,
which each design enforces in its own way. A run ends when the check passes, when the budget of
requests is spent, when the time limit passes or when the model service fails.

Every request to the model passes through one meter, so that all three designs are measured alike.
The meter times each answer, counts its tokens, which are the pieces of text that a model reads
and writes, and waits out the refusals of a busy service.

The studies of July and October ran all three designs. When their routines were judged again, the
three had done about equally well, as RESULTS.md reports. The December trial ran only `basic`, the
simplest.

## Masking

A model may recognise a famous algorithm by its name and recall a solution. Masking is meant to
stop that. It renames every name that the sources define, and uses the same new name in the
Python, the C and the header. It also removes the comments and docstrings. It keeps one comment,
the one at the top of the header that tells the model the terms on which its routine is judged.

The agent's check builds the routine with the same masked header, and calls the arguments and
results by their masked names, so that neither a compiler's message nor the report of a wrong
answer gives the old names away.

Masking makes recall harder but cannot prevent it. Names that belong to Python, NumPy, the C
library or the backend stay, so the masked routine for running totals still calls `np.cumsum`.

## The problems

Thirteen problems are kept under `problems/`.

| Problem | What it computes |
| --- | --- |
| `integrate` | A sum: the midpoint rule for an integral. |
| `matmul` | The product of two square matrices. |
| `jacobi` | Repeated averages over neighbours on a grid. |
| `nbody` | The forces between all pairs of bodies. |
| `cg` | Conjugate gradients for a given number of steps. |
| `scan` | A running total. |
| `histogram` | Counts in bins, which several workers may update at once. |
| `decay` and `reservoir` | Two recurrences whose parallel form, a running total under an unusual operation, must be worked out afresh. |
| `ising` | Monte Carlo sampling of a model of a magnet. |
| `md` | Molecular dynamics, compared through averages. |
| `sparse_cg` | A sparse solver that stops when it converges. |
| `compact` | A selection whose result has a length that depends on the data. |

The tolerance of a sum is typically about ten times the largest difference that was measured
between the Python and an honest routine that adds in another order. Averages are compared within
five times their statistical spread, and whole numbers are compared exactly.

A known-good routine for each problem and backend is kept under `tests/fixtures/known_good/`, 39 in
all. These routines test the harness: all pass, and none judges a run.

## Limits

The serial routines are plain translations, and some are slower than careful serial code. The
matrix product reads its second matrix by columns, which costs a factor of about nineteen. The
routines for conjugate gradients, the Ising model and molecular dynamics take up to twice as long
as they need. Speed-ups against them are larger than against careful serial code, which is one
reason the scaling is reported.

At the benchmark size each program keeps one process for all six inputs, so that one-time costs
stay out of the timed calls. New inputs defeat a stored answer, but a routine could keep other
state between those calls, against the terms in its header.

Timings mean something only on a quiet machine, so judgements should be made one at a time. Each
judgement's log records the machine's load average around the benchmark, so that a judgement made
beside other programs can be found afterwards.

Routines run with the user's rights and in no sandbox, though without the environment variables
that may hold secrets. The rule limits what a routine contains, but does not prove that it cannot
reach outside itself.

A model's name does not fix the model. The models of the December trial were reached through
OpenRouter, which buys each model from several providers. The providers serve a model in different
ways: some store its weights at a lower precision than its maker released, and they may differ in
other settings that they do not publish. In December 2026 one model, asked for by one name, behaved
differently from the same model as another provider had supplied it a month before. A month before,
all 297 of its translations of correct routines had agreed with their C. This time only 45 of 81
such translations could be compared with their C, and 2 of those disagreed; each translation also
used about four times as many tokens. That run was discarded, and the cause is not known. A study
must therefore pin each model to one provider, and record with every run the provider that answered.
The records of the December trial name neither. Since 21 December 2026 the harness does both: the
option `--provider` pins every request, through the gateway, to one provider, and every record names
the providers that answered.
