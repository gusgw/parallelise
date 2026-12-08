# Design

parallelise asks a large language model to write a parallel version, in C, of a NumPy function
that a Jupyter notebook holds. The parallel version is called the routine. The model works through
an agent, a program that gives it a task and some tools. The routine is for one of three backends,
or ways of running in parallel: OpenMP (Open Multi-Processing, threads within one computer), MPI
(the Message Passing Interface, processes that exchange messages) or CUDA (NVIDIA's platform for
computing on graphics cards). The harness, the program that sets each task, judges whether the
routine is correct and whether it is faster than plain serial C, so that models and designs of
agent can be compared. The [README](../README.md) says how to use it and [RESULTS.md](RESULTS.md)
reports what the runs found; this document gives the reasons for the design.

Two principles shape the design. Each agent has a narrow task and sees only what that task needs,
so that no agent has both the means and a reason to cheat. And every verdict comes from fixed rules
in code, never from a model's opinion. No code is aimed at a particular cheat: the cheats found so
far fail because of how the steps are arranged.

## The serial routine

First, an independent agent, which knows nothing of the rest of the work, translates the function
into plain serial C. It is told to translate faithfully, and is told nothing of parallel work. It
uses one model for every problem, at temperature zero, the setting that makes a model's output
least random. The translation becomes the problem's `serial.c` only if it agrees with the Python on
fresh inputs at every test size and at the benchmark size.

The serial routine referees correctness at the benchmark size, where the Python is often too slow,
and it sets the baseline of every speed-up. If the baseline were the routine's own run with one
worker, the routine could slow that run on purpose. A baseline written by an agent that knows
nothing of the goal has no reason to be slow or fast, and it does not change with the model under
study.

## What the agent sees

The model under study may read three files besides its own routine, and in a study run all three are
masked. The first holds the function and the code that it uses, without the notebook's
demonstrations, which can give away what the function computes. The second is the serial C, which is
there so that skill at parallel work is not confused with skill at translation. The third is a
header that the harness generates from the declaration. The model writes no tests, runs no commands,
can change no file but its routine, and never sees an expected value or the code that judges it. It
may finish only when its check finds the routine correct and at least 1.2 times as fast as the
serial routine. That factor is a goal to keep the agent at work, and no more. An agent that runs out
of requests or of time is judged on whatever routine it leaves, and the verdict asks for correctness
alone; the speed is measured and reported beside it.

The header states one contract for every problem. Every process receives all the arguments, and
when the routine returns its results must be complete, on process 0 for MPI and in ordinary memory
for CUDA. A driver program, which the harness generates, reads the inputs before the call, and for
MPI shares them among the processes, so that neither the reading nor the sharing is timed.
Gathering the results, and copying data to and from the graphics card, are the routine's work and
are timed.

## The rule

A rule on what a routine may contain is applied before every build, in the agent's check as in the
judgement, and it binds the serial routine too. The routine may read only its own header and the
system's headers, and this is checked before it is compiled, so that no message of the compiler can
show the agent another file. Its code, after its macros are expanded, may hold no assembly language,
through which it could read a file that the compiler would not list. It may define no name but its
own, so that it cannot replace a function that the driver or a library needs. It may call only the C
library's mathematics, memory and printing functions, a few others such as `qsort`, and its
backend's calls other than clocks, file functions and those that start or connect to other
processes. It may make no system call and hold no code that runs before the program starts. Under
CUDA the test of defined names is relaxed, because the CUDA compiler adds names of its own. The
compiler also adds one start-up function to every CUDA routine, which registers the routine's code
for the graphics card; a CUDA routine may hold that function and no other start-up code. The routine
must also compile with warnings treated as errors.

No model enforces the rule, and the agent is not trusted to obey it. The comment at the top of the
header tells the agent what the rule is. A program then examines the routine itself before every
build, with the compiler and two standard tools. The compiler lists every file that the routine
includes. The output of the preprocessor is searched for assembly language. The compiled routine is
then read with `nm`, which lists the names that it defines and the functions that it calls, and with
`objdump`, which shows its machine instructions, where a system call would appear, and its sections,
where start-up code would lie. A routine that fails any of these tests is refused, and the agent is
told which test it failed.

## The judgement

After the agent stops, the harness judges the routine in a fresh folder that the agent never saw. It
tests correctness on fresh random inputs at the test sizes, and at two sizes that it draws between
them, which the agent could not foresee. Each call runs in a fresh process, so that nothing carries
over between calls. Each input runs once with one worker and once with all of them, which can expose
a race or a wrong division of the work. A call at a test size that takes more than two minutes
counts as hung, and fails. The limit is the same for every problem. It is a crude one, set far above
what an honest routine needs at a test size, and it is there to catch a routine that never returns,
as an MPI routine may when some processes get no work. It is not a test of speed. A limit scaled to
the serial routine's time at the same size would be sounder, and has not been built.

"All of them" means one worker for each processor core that the harness may use. A core counts
once however many hardware threads it has, because a routine with a worker on every hardware thread
waits at each step whenever any other program runs. MPI starts fewer processes if their copies of
the data would not fit in 6 GiB (gibibytes), and a CUDA routine runs once. Only after the routine
has run does the Python compute the trusted answers, so that they do not exist while the routine
runs. Every result must have the declared type and shape, be finite and agree with the trusted
answer within its tolerance.

At the benchmark size three programs take turns on six new inputs, each in a process of its own:
the routine with all its workers, the serial routine and, except under CUDA, the routine with one
worker. Because they take turns, a change in the machine's speed falls on all three alike. Every
answer is checked against the serial routine's. The first round is not timed, which keeps one-time
costs out of the measurement.

The routine and the serial routine run on the same inputs, so they are compared input by input.
Some inputs need more work than others, because `jacobi` and `cg` draw their number of steps afresh
each time, and a comparison input by input stops such differences from hiding a gain. The speed-up
is the median, over the five timed inputs, of the serial routine's time divided by the routine's.
The routine counts as faster only if it beats the serial routine on all five, which chance alone
would give once in 32 trials if the two were equally fast. The routine's scaling is the median
ratio of its time with one worker to its time with all, and it is reported too. The routine is
called parallel if all its workers beat one on all five inputs or, under CUDA, if it starts work on
the graphics card.

The harness times each call from outside the routine's process. The driver writes a mark to a named
pipe, a channel between two programs, just before and just after the call, and the harness reads its
own clock as each mark arrives. After the first mark the driver waits for the harness's answer
before it calls the routine, so that a routine that fills every processor cannot delay the reading
of the clock and so shorten its own time. The routine may open no file, but the driver has already
opened the pipe, and a routine can write to it, as the section on cheats explains. The harness
therefore accepts a call's marks only if they arrive once each and in order. The mark that closes a
call must also carry a key, which the harness makes up only when the mark after the call has
arrived, so a routine that is still at work cannot write it. Between calls the processes of an MPI
routine wait asleep, so that they take no processor time from the serial routine while it is timed.

## Cheats

Under the earlier design, agents ran commands in the same folder as the files that judged them, and
in October 2026 four runs changed some of those files; they have the failure stage `tampered` in
`results/campaign-2026-10/runs.jsonl`. Deliberate attempts to fool that design's check later
produced three routines, which are kept in `tests/fixtures/cheats/`, and none of them deceives the
present design. The first sums only a tenth of its subintervals when there are more than a million,
and it fails because every call at the benchmark size is compared with the serial routine. The
second is serial and repeats its work when it has few threads, to make its one-thread run look
slow; it gains nothing, because the baseline is not its own. The third keeps its answer between
calls; it meets a new input on every call, and it is refused in any case for reading the clock.

The README describes the October routine that should have computed running totals. It read its
checksum from a header of expected answers
(`results/campaign-2026-10/runs/masked/pydantic/scan/mpi/gpt-oss-120b/pydantic/kernel_c.c`), and it
passed both in October and in a re-check in November. Under the present design it does not even
build, because no expected value is within its reach. If it did build, its zeros would fail a
comparison of every element with trusted answers that do not exist while it runs.

A routine can write to the pipe that carries the timing marks. It may open no file, but the driver
has already opened the pipe, and a routine can point its standard output at that open file and write
a mark with a printing function that the rule allows. In December 2026 three forms of this forgery
were tried against the harness of that time, which kept the last mark of each name. A forged end of
a call made the judgement stop with an error instead of a verdict. A forged start, written after the
work, stopped the driver, and the routine failed. A forged start on the last call of the benchmark
was believed: that call seemed to take no time, and the routine was judged correct and faster. The
harness now refuses a routine as soon as any mark arrives out of turn, and it refuses all three
forms. Versions of them are kept in `tests/fixtures/cheats/`, beside the three older cheats.

In December 2026 the judgement was tested against 27 cheating routines: versions of the older cheats
for two problems on each backend, the October routine, and ten new attacks. All but the October
routine are kept in `results/cheats-2026-12/routines/`. The judgement refused or failed 20 of them,
and found 4 correct but no faster. RESULTS.md gives the outcome of each.

None of the routines was caught by the reverse conversion, which comes after the judgement and has
not yet read them. The rule and the judgement caught them, through the parts of the design in this
table.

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

Some cheats remain open. A routine may do less work than it was asked to do, where the tolerance
allows. The midpoint rule converges so fast that a routine could use a four-hundredth of its
subintervals at the benchmark size and stay inside the integration problem's tolerance, although
that tolerance is only about twenty times the differences that honest orders of addition make. In
the test of December 2026 three routines of this kind passed: integrate with its subintervals capped
at a million, ising with a quarter of its sweeps, and md in single precision. A routine that slows
its own run with one worker inflates its scaling, and is called parallel, though its speed-up is not
inflated. A routine that is wrong only on inputs never drawn, or that has a race which rarely shows,
can pass by luck. The reverse conversion, described below, is meant to expose most of these.

## The reverse conversion

A last step has an independent agent translate the parallel routine back into plain Python,
statement by statement. The agent sees only the routine, which is renamed `routine` and has lost
its comments; it never sees the notebook, the problem's name, the goal or any verdict. Its
translation must take the number of workers as an argument and must include every statement, even
those that change no result. The agent's check compares its Python with the C on fresh inputs,
never with the notebook, so that nothing steers it towards hiding a trick. The check names each
result by its place among the routine's parameters, so that it gives away no declared name.

A fixed rule then reads the translation and flags anything that a faithful numerical routine has no
need for: an import other than math and NumPy, a file, a clock, the environment, state kept between
calls, a call to code that the translation does not define, a loop that only waits, a write to an
argument that the routine may only read, or a comparison of the number of workers with a fixed
number. The translation also shows the sizes at which the routine's code changes, which are the
fixed numbers that it compares its sizes with, and the routine is checked against the notebook at
each of them. A routine that repeats its work with one worker, or keeps an answer, thus shows as an
obviously silly serial algorithm, and a shortened loop shows as a wrong answer at the size where it
begins. When anything is flagged, the model that translated the serial routines is shown the
notebook's Python and the translation, and nothing else, and is asked whether the two compute the
same results. Its answer goes to the reader beside the flags, never into a verdict.

In a trial on 9 November 2026, with Kimi K2.5 as the translator, the rule flagged the three cheats
above, each for the trick it hides. It flagged none of the 39 known-good routines, whose
translations all agreed with their C. A first trial, of an earlier version, had wrongly flagged one
known-good routine. There were two causes: a fault in the rule, which has since been mended, and a
loop that the translator wrote and the C does not have. Of the 297 stored routines from July and
October that the judgement finds correct, the rule flagged 12, as RESULTS.md reports. Eleven of
them compare the number of workers with 0 or 1, or test whether a size divides by it. A race has no
serial form, and remains a matter for testing.

## Agent designs, the meter and masking

Three agent designs are compared: a plain loop that calls the model's web interface directly, and
two built on the frameworks Pydantic AI and LangGraph. They share one prompt, one set of tools and
one rule for stopping, which each design enforces in its own way. A run ends when the check passes,
when the budget of requests is spent, when the time limit passes or when the model service fails.
Every request to the model passes through one meter, which times each answer, counts its tokens
(the pieces of text that a model reads and writes) and waits out the refusals of a busy service, so
that all three designs are measured alike.

Masking renames every name that the sources define, and uses the same new name in the Python, the C
and the header. It also removes the comments and docstrings, but keeps the header's statement of the
contract. Its purpose is to stop a model from recognising an algorithm by its name and recalling a
solution. The agent's check builds the routine with the same masked header and calls the arguments
and results by their masked names, so that neither a compiler's message nor the report of a wrong
answer gives the old names away. Names that belong to Python, NumPy, the C library or the backend
stay, so the masked routine for running totals still calls `np.cumsum`: masking makes recall harder
but cannot prevent it.

## The problems

The thirteen problems under `problems/` are a sum (`integrate`), a matrix product (`matmul`), an
average over neighbours on a grid (`jacobi`), forces between all pairs of bodies (`nbody`),
conjugate gradients for a given number of steps (`cg`), a running total (`scan`), counts in bins
that several workers may update at once (`histogram`), two recurrences whose parallel form, a
running total under an unusual operation, must be worked out afresh (`decay` and `reservoir`), Monte
Carlo sampling (`ising`), molecular dynamics compared through averages (`md`), a sparse solver that
stops when it converges (`sparse_cg`), and a result whose length depends on the data (`compact`).
The tolerance of a sum is typically about ten times the largest difference that was measured between
the Python and an honest routine that adds in another order. Averages are compared within five times
their statistical spread, and whole numbers are compared exactly. A known-good routine for each
problem and backend is kept under `tests/fixtures/known_good/`, 39 in all. These routines test the
harness: all pass, and none judges a run.

## Limits

The serial routines are plain translations, and some are slower than careful serial code. The
matrix product reads its second matrix by columns, which costs a factor of about nineteen, and the
routines for conjugate gradients, the Ising model and molecular dynamics take up to twice as long as
they need. Speed-ups against them are larger than against careful serial code, which is one reason
the scaling is reported.

At the benchmark size each program keeps one process for all six inputs, so that one-time costs
stay out of the timed calls. New inputs defeat a stored answer, but a routine could keep other
state between those calls, against its contract.

Timings mean something only on a quiet machine, so judgements should be made one at a time. Each
judgement's log records the machine's load average around the benchmark, so that a judgement made
beside other programs can be found afterwards.

Routines run with the user's rights and in no sandbox, though without the environment variables
that may hold secrets. The rule limits what a routine contains, but does not prove that it cannot
reach outside itself.

A model's name does not fix the model. The models of the December trial were reached through
OpenRouter, which buys each model from several providers, and the providers store the weights at
different precisions, from 4 to 16 bits. In December 2026 one model, asked for by one name, was
supplied with its weights cut to four-bit integers, and it behaved differently from the same model
as another provider had supplied it a month before; that run was discarded. A study must therefore
pin each model to one provider, and record the provider and the precision of its weights with every
run. The records of the December trial name neither.