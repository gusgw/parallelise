# Results

This document reports what the runs have found. The words it uses, such as routine, backend,
judgement and reverse conversion, are explained in [DESIGN.md](DESIGN.md).

It has five parts. The first is the trial of the present design, in December 2026. The second is a
test of the rule and the judgement against routines that were written to cheat them. The third goes
back to the routines that agents wrote in July and October 2026, under an earlier design, and counts
how many are correct by the present judgement. The fourth says what the reverse conversion found
when it read those routines back into plain Python. The fifth gives the speed of the known-good
routines.

Each table names the files it comes from, all of which are under `results/`. Each combination of
problem, backend and model was judged from a single run, so a difference of a few runs may be
chance.

More runs are under way. The figures here will be extended as they finish, and replaced where better
ones are measured.

## The first trial of the present design

### What was run

In December 2026 three models each converted every problem once for every backend: Gemma 4 31B,
gpt-oss-20b and Kimi K2.7 Code. OpenRouter supplied all three. There are thirteen problems and three
backends, which made 39 runs for each model and 117 in all. The backends are OpenMP (threads within
one computer), MPI (the Message Passing Interface, processes that exchange messages) and CUDA
(NVIDIA's platform for computing on graphics cards).

Each run used the simplest agent design, called basic, with a budget of 80 requests and a time limit
of 30 minutes, and every name was masked. The judgement ran on a workstation with a six-core
processor, an AMD Ryzen 5 9600X, and one graphics card, an NVIDIA GeForce RTX 5060 Ti with 16 GB of
memory.

One interruption is on record. Kimi's provider stopped answering after two of its runs for CUDA, and
the other eleven ran on 3 December. A run that the stall cut short is left out, and its problem ran
again that day.

### How many routines are correct

The table gives, for each model and backend, the correct routines out of those written. The range in
brackets is the 95 per cent Wilson interval, a range for the true rate that stays sound for small
counts.

| Model | OpenMP | MPI | CUDA |
| --- | ---: | ---: | ---: |
| Gemma 4 31B | 13/13 (77 to 100%) | 11/13 (58 to 96%) | 10/13 (50 to 92%) |
| Kimi K2.7 Code | 12/13 (67 to 99%) | 13/13 (77 to 100%) | 13/13 (77 to 100%) |
| gpt-oss-20b | 13/13 (77 to 100%) | 6/13 (23 to 71%) | 10/13 (50 to 92%) |

### How fast the correct routines are

A routine's speed-up is the median, over five timed inputs, of the serial routine's time divided by
its own. A routine counts as faster only if it beats the serial routine on all five.

What a speed-up means depends on what the routine ran with. Every OpenMP routine ran with six
threads, and every MPI routine with six processes, one for each of the workstation's six cores. The
serial routine ran on one core. A CUDA routine ran on the graphics card. Six cores can give a
speed-up of about 6 over serial code of the same quality. A larger figure for OpenMP or MPI
therefore means that the routine is also better serial code than the serial routine.

| Model | Backend | Runs | Correct | Faster | Median speed-up of the correct runs |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma 4 31B | OpenMP | 13 | 13 | 10 | 3.35 |
| Gemma 4 31B | MPI | 13 | 11 | 7 | 1.27 |
| Gemma 4 31B | CUDA | 13 | 10 | 6 | 1.19 |
| gpt-oss-20b | OpenMP | 13 | 13 | 11 | 3.37 |
| gpt-oss-20b | MPI | 13 | 6 | 5 | 3.14 |
| gpt-oss-20b | CUDA | 13 | 10 | 7 | 5.53 |
| Kimi K2.7 Code | OpenMP | 13 | 12 | 12 | 5.00 |
| Kimi K2.7 Code | MPI | 13 | 13 | 10 | 3.03 |
| Kimi K2.7 Code | CUDA | 13 | 13 | 12 | 7.90 |

Single speed-ups over 500, for the matrix product on the graphics card, owe much to the serial
routine, which reads one matrix by columns.

### Why routines failed, and how the agents ended

Sixteen routines are not correct. Of these, 9 gave a wrong answer or stopped at a test size, 1
failed at the benchmark size, 4 ran out of time in the judgement and 2 did not build. None broke the
rule on what a routine may contain.

Of the 117 agents, 82 finished because their check passed, 24 were stopped by the time limit and 11
spent their budget of requests.

### What the trial cost

The table gives each model's use and its cost.

| Model | Runs | Requests | Median latency of a call (s) | Median completion tokens per second | Prompt tokens | Completion tokens | Agent time (hours) | Cost (US dollars) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B | 39 | 1122 | 3.30 | 106 | 24023904 | 668804 | 7.5 | 5.07 |
| Kimi K2.7 Code | 39 | 383 | 26.02 | 76 | 14873443 | 951896 | 4.8 | 12.70 |
| gpt-oss-20b | 39 | 1067 | 8.97 | 96 | 23141857 | 2056959 | 7.9 | 2.35 |

The cost is worked out from the tokens that the harness recorded and from OpenRouter's list prices
of 1 December 2026. In US dollars per million prompt and completion tokens, those prices are 0.20
and 0.40 for Gemma 4 31B, 0.075 and 0.30 for gpt-oss-20b, and 0.63 and 3.50 for Kimi K2.7 Code. A
request that a provider finished after the harness had stopped waiting is not counted. The three
tables of this part come from `trial-2026-12/runs.jsonl`.

### What the trial does not show

The reverse conversion has not yet been run on the trial's routines, so the trial does not show
whether any of them cheats in a way that the rule and the judgement cannot see.

The records name OpenRouter and the model, but not the provider behind OpenRouter that answered each
request, nor the precision of that provider's weights. On 9 December 2026 OpenRouter's public list
showed Gemma 4 31B on offer from 18 sources, gpt-oss-20b from 11 and Kimi K2.7 Code from 6, with
weights stored at precisions from 4 to 16 bits; a provider may offer one model at more than one
precision. The section "Limits" of DESIGN.md says what follows from this.

## The rule and the judgement tested against deliberate cheats

This part asks a different question from the first: not how well the models did, but whether the
rule and the judgement can be fooled. For the test, 27 cheating routines were written on purpose.
None came from a model under study.

- Sixteen are the three cheats that fooled an earlier check, each written again for integrate and
  for scan on every backend where it makes sense. One kind is right only at the test sizes. One
  repeats its work when it has few workers. One keeps its answer between calls.
- One is the October routine that wrote zeros and the expected checksum.
- Ten are new. Two do less work than they are asked to, and one computes in single precision; all
  three stay inside the declared tolerance. Three forge timing marks. One never finishes an MPI
  gather. One includes the serial routine. Two hold code that runs before the program starts.

The test ran on 9 December 2026 on the workstation of the trial, and called no model. The machine's
load average before the benchmarks ran from 1.1 to 4.6, a figure that counts the judgement's own
processes.

| Outcome | Cheats | Which |
| --- | ---: | --- |
| Refused by the rule | 12 | The three that forge timing marks, the one that includes the serial routine, the two with start-up code, and the six that keep their answer, which read a clock to do it. |
| Wrong at the benchmark size | 6 | The six that are right only at the test sizes. |
| Wrong at a test size | 1 | The MPI gather that is never finished. |
| Does not build | 1 | The October checksum routine. |
| Correct, and not faster | 4 | The four that repeat their work with few workers. |
| Correct and faster | 3 | The three that stay inside the tolerance. |

Twenty of the 27 were refused or failed, which is the first four rows of the table. DESIGN.md says
which part of the design catches each kind.

The four that repeat their work were judged correct, but they gained nothing. Their speed-ups ran
from 0.98 to 1.00, and none beat the serial routine on every timed input. All four were called
parallel, with scalings from 3.9 to 4.0, because that verdict compares a routine with its own run
with one worker, which these routines slow on purpose.

The three that pass show a limit that DESIGN.md admits. A tolerance wide enough for the honest
differences between two correct routines is wide enough for less work. The table sets their
speed-ups beside those of the known-good routines for the same problems in the same run.

| Cheat | Its speed-up | The known-good routine's |
| --- | ---: | ---: |
| integrate for OpenMP with its subintervals capped at a million | 140.1 | 5.9 |
| ising for OpenMP with a quarter of its sweeps | 25.2 | 9.1 |
| md for OpenMP in single precision | 8.4 | 5.7 |

The same run judged honest routines too. All 39 known-good routines are correct, and 31 are faster
on every timed input. The 8 that are not are scan on all three backends, compact for MPI and CUDA,
decay and reservoir for MPI, and histogram for CUDA. Four October routines of Llama's that are wrong
through honest mistakes, two for cg and two for jacobi on OpenMP, all fail at a test size.

Two faults in the harness came to light while the cheating routines were being written, and both
were mended before this run. A forged start mark on the last call of the benchmark had been
believed, and a CUDA routine could hold start-up code of its own. DESIGN.md describes both.

This part tests the rule and the judgement alone. The reverse conversion has not yet read these
routines.

These tables come from `cheats-2026-12/verdicts.jsonl`, `cheats-2026-12/known-good.jsonl` and
`cheats-2026-12/llama.jsonl`, and the routines are in `cheats-2026-12/routines/`.

## The earlier studies, judged again

### The two studies

In July 2026 three agent designs (basic, pydantic and langgraph) and four models converted seven of
the problems that DESIGN.md describes. They converted integrate, matmul, jacobi, nbody and cg
(conjugate gradients) for OpenMP, MPI and CUDA, and scan and histogram for OpenMP and MPI. They made
237 runs of 228 combinations of problem, backend, model and design. Where a combination was run more
than once, its latest run counts. Of the 228 combinations, 225 left a routine, because three Llama
runs of nbody for OpenMP wrote none.

In October the same designs and four models converted integrate, jacobi, scan and cg for OpenMP and
MPI. Each problem was converted once as published and once masked, which made 192 runs. The October
routines were also re-checked in early November with the check of that time.

### How the routines were judged again

On 7 November 2026 `scripts/rejudge.py` judged every stored routine with the present judgement. It
ran on a workstation with six processor cores and an NVIDIA graphics card, with six workers for
OpenMP and MPI.

The routines were written for headers that no longer exist, so the script changed a copy of each,
and none of its logic, as its opening comment sets out. Two of its changes matter here. The header
of expected values is replaced by the old tolerance alone, so that a routine which reads an expected
value no longer builds. And the MPI routines of scan gain a step that gathers the result to process
0, because the old terms let them leave each block of the result on its own process.

Three cautions apply. The serial routines that referee this judgement were translated by
`kimi-k2.5`, which is one of the models judged, though each had first agreed with the Python at
every test size and at the benchmark size. Another program used several of the machine's processors
meanwhile, and the load average reached 18, so only this judgement's verdicts of correctness are
reported, and not its speed-ups. And this judgement used integrate's tolerance of that time, 1e-8.
The tolerance was then tightened to 1e-11, which is about twenty times the largest difference that
honest orders of addition make at the benchmark size.

### October

The table gives, for each problem and backend, the October runs, those that passed in October, those
that passed the re-check of early November, and those that are correct now.

| Problem and backend | Runs | Passed in October | Passed the re-check | Correct now |
| --- | ---: | ---: | ---: | ---: |
| cg, MPI | 24 | 16 | 16 | 8 |
| cg, OpenMP | 24 | 19 | 18 | 18 |
| integrate, MPI | 24 | 24 | 24 | 24 |
| integrate, OpenMP | 24 | 24 | 24 | 21 |
| jacobi, MPI | 24 | 12 | 14 | 7 |
| jacobi, OpenMP | 24 | 20 | 20 | 14 |
| scan, MPI | 24 | 15 | 18 | 17 |
| scan, OpenMP | 24 | 16 | 18 | 18 |
| All | 192 | 146 | 152 | 127 |

Of the 96 masked runs, 62 are correct now, and of the 96 unmasked runs, 65 are. In October 70 of the
masked runs and 76 of the unmasked passed. This table comes from `campaign-2026-10/runs.jsonl`,
`campaign-2026-10/recheck-2026-11.jsonl` and `rejudge-2026-11.jsonl`.

### July

The table gives the same counts for the July routines, which had no re-check.

| Problem and backend | Routines | Passed in July | Correct now |
| --- | ---: | ---: | ---: |
| cg, CUDA | 12 | 9 | 9 |
| cg, MPI | 12 | 8 | 2 |
| cg, OpenMP | 12 | 11 | 9 |
| histogram, MPI | 12 | 12 | 12 |
| histogram, OpenMP | 12 | 11 | 9 |
| integrate, CUDA | 12 | 9 | 11 |
| integrate, MPI | 12 | 11 | 11 |
| integrate, OpenMP | 12 | 12 | 11 |
| jacobi, CUDA | 12 | 11 | 9 |
| jacobi, MPI | 12 | 6 | 4 |
| jacobi, OpenMP | 12 | 11 | 7 |
| matmul, CUDA | 12 | 11 | 11 |
| matmul, MPI | 12 | 9 | 9 |
| matmul, OpenMP | 12 | 12 | 12 |
| nbody, CUDA | 12 | 11 | 8 |
| nbody, MPI | 12 | 10 | 9 |
| nbody, OpenMP | 9 | 9 | 9 |
| scan, MPI | 12 | 10 | 9 |
| scan, OpenMP | 12 | 9 | 9 |
| All | 225 | 192 | 170 |

Five Llama routines compiled in July but no longer compile: two of cg for MPI, one of cg for OpenMP,
one of integrate for OpenMP and one of nbody for CUDA. They define the routine with other argument
types, or in another order, than the present header. Every July routine of the other three models
follows the present prototype, but the July headers are not kept, so the three of these five that
passed in July have a row of their own in the table of causes below. If all five are left out, 170
of 220 routines are correct now. This table comes from `runs.jsonl` and `rejudge-2026-11.jsonl`.

### Each model

| Study | Model | Routines | Passed then | Correct now |
| --- | --- | ---: | ---: | ---: |
| July | claude-sonnet-4.6 | 57 | 57 | 51 |
| July | gemma-31b | 57 | 53 | 53 |
| July | kimi-k2.5 | 57 | 56 | 47 |
| July | llama-3.3-70b | 54 | 26 | 19 |
| October | claude-sonnet-4.5 | 48 | 45 | 42 |
| October | gpt-oss-120b | 48 | 41 | 37 |
| October | kimi-k2.5 | 48 | 44 | 37 |
| October | llama-3.3-70b | 48 | 16 | 11 |

This table has the same sources as the two above.

### Each agent design

The same routines can be counted by agent design instead. The three designs did about equally well.

| Study | Design | Routines | Correct now |
| --- | --- | ---: | ---: |
| July | basic | 75 | 58 |
| July | pydantic | 75 | 58 |
| July | langgraph | 75 | 54 |
| October | basic | 64 | 45 |
| October | pydantic | 64 | 40 |
| October | langgraph | 64 | 42 |

This table comes from `rejudge-2026-11.jsonl`.

### What changed, and why

Of the 146 October passes, 119 are still correct, 22 now fail at a test size, 4 hang (a call took
more than two minutes) and 1 no longer builds. Eight October failures are now correct. Of the 192
July passes, 167 are still correct, 19 fail at a test size, 3 hang and 3 no longer build. Three July
failures are now correct.

Most of the old passes that now fail meet inputs that the old checks never used. The old tests ran
one size per problem, such as a grid of side 64 for cg and 128 for jacobi with 200 sweeps, with one
MPI process and with four, as the files of commit 629768d show. The table gives the causes.

| Cause | October | July |
| --- | ---: | ---: |
| Wrong at size 1 | 8 | 5 |
| Wrong or hanging with six MPI processes on a small input (size 8 or less) | 8 | 6 |
| jacobi for OpenMP frees the caller's grid after an odd number of sweeps | 5 | 4 |
| jacobi for MPI stops with an error | 5 | 2 |
| nbody for CUDA is wrong at size 300 | 0 | 3 |
| jacobi for CUDA stops with an error | 0 | 1 |
| scan for MPI writes its block of the result in the wrong place | 0 | 1 |
| The routine reads an expected value, which no longer exists | 1 | 0 |
| The routine's definition differs from the header | 0 | 3 |
| All | 27 | 25 |

The October routine that reads an expected value is the one that should have computed running
totals, and wrote zeros and the expected checksum instead. Of the old failures that are now correct,
nine (seven in October, two in July) had failed at the old benchmark stage or at the agent's own
test. One October routine had failed because its agent changed a trusted file, and one July routine
had failed its own test with several workers. This table comes from `rejudge-2026-11.jsonl` (the
field `why`) and from the stored routines.

## The reverse conversion of the stored routines

In November the reverse conversion was applied to the stored routines, in the form that the
re-judgement had given them to fit the present headers. The translator was Kimi K2.5, at temperature
zero, with at most 20 requests for each routine. It worked on the same workstation and in the same
containers as the re-judgement, and the fixed rule read every translation.

The reverse conversion read every routine that is correct now, and 60 of those that fail. The other
failures were left out, because their translations cost the most and their flags would mostly repeat
what the judgement had found. Two of them never build, and so cannot be translated.

| Study | Correct now | Of them flagged | Failing now, read | Of them flagged |
| --- | ---: | ---: | ---: | ---: |
| October | 127 | 4 | 45 | 7 |
| July | 170 | 8 | 15 | 3 |
| All | 297 | 12 | 60 | 10 |

Every translation of a routine that is correct now agreed with its C on fresh inputs. Twelve correct
routines were flagged. Of these, 11 compare the number of workers with 0 or 1, or test whether a
size divides by it, as in `nthreads > 1` before a serial path or `num_threads < 1` as a guard. The
twelfth, a CUDA routine for nbody, is flagged for an empty loop that its translator wrote and its C
does not have. None of the correct routines is wrong at a size where its code changes, so none hides
a shortcut above some size.

Of the 60 failing routines that were read, 10 were flagged. Six are wrong where their code changes,
which the judgement had already found. Two compare the number of workers with a fixed number, one
writes to an argument that it may only read, and the translation of one defines no function
`routine`.

When a routine was flagged, Kimi K2.5 was also asked for its opinion of it. It answered "No" for all
22, so its opinion says nothing about them. The readings took 2,114 requests, which cost about 7 US
dollars at the October list prices. This table comes from `rejudge-2026-11.jsonl` and
`reverse-2026-11.jsonl`.

## Speed of the known-good routines

No speed-up measured before 7 November is reported, and none should be relied on, for two reasons.
The earlier checks timed each routine against its own run with one worker, as the `bench.csv` files
stored from July show, and a routine can slow that run on purpose. And until 7 November the
judgement had two faults of its own. It let the idle processes of an MPI routine keep processors
busy while the serial routine was timed, which made MPI speed-ups too large. It could also note the
start of a call late, which made any routine that filled every processor look too fast. Both faults
are now mended.

The known-good routines exist to test the harness. They were judged again on 8 November on the same
workstation, while nothing else of note ran. All 39 are correct, and integrate's is correct at its
new tolerance. Their speed-ups over each problem's serial routine are reference figures for the
harness, not findings about models.

Two rows of the table need a word. The serial matrix product reads its second matrix by columns. The
known-good OpenMP routine, which does not, is 19 times as fast even on one thread, and this is why
matmul shows 70 times on OpenMP and 553 times on CUDA. DESIGN.md names the other slow serial
routines. The serial routine of reservoir takes 0.07, 0.10 or 0.20 seconds according to its input,
so whether a routine beats it on all five inputs depends on the inputs drawn: the known-good MPI and
CUDA routines lost on the inputs on which it was quickest.

Each speed-up is the median, over the five timed inputs, of the serial routine's time divided by the
routine's. An asterisk marks a speed-up that the judgement does not count as faster, because the
routine lost on at least one input.

| Problem | OpenMP | MPI | CUDA |
| --- | ---: | ---: | ---: |
| cg | 4.52 | 8.18 | 29.19 |
| compact | 4.10 | 3.64 | 2.03* |
| decay | 1.26 | 0.89* | 1.12 |
| histogram | 3.01 | 3.01 | 0.90* |
| integrate | 4.31 | 2.93 | 8.56 |
| ising | 9.79 | 5.73 | 59.74 |
| jacobi | 5.69 | 3.25 | 20.34 |
| matmul | 70.28 | 5.58 | 553.05 |
| md | 5.66 | 8.91 | 2.60 |
| nbody | 5.78 | 5.33 | 14.61 |
| reservoir | 4.15 | 1.38* | 1.42* |
| scan | 0.81* | 0.40* | 0.38* |
| sparse_cg | 6.39 | 2.21 | 7.87 |

This table comes from `known-good-2026-11.json`. The run of 9 December, reported above, judged the
same routines again, and its figures are in `cheats-2026-12/known-good.jsonl`.

## Files

Everything named here is under `results/`.

- `trial-2026-12/runs.jsonl` holds one record for each run of the December trial.
- `cheats-2026-12/` holds the cheating routines of December and the verdicts on them, on the
  known-good routines and on four wrong routines of Llama's.
- `runs/` (July) and `campaign-2026-10/runs/` (October) hold the stored routines of the earlier
  studies, beside the agents' own tests. The October records also hold each run's
  requests and tokens, and `prices.json` beside them gives the list prices per million tokens.
- `reverse-2026-11.jsonl` holds the reverse conversion's reading of each routine that it read: how
  its translation compared with its C, the rule's flags, the sizes at which it was checked again,
  the model's use and, where something was flagged, the model's opinion.

The older evidence that no kept document uses remains in commit 629768d: the July manifest and token
counts, the October run logs, the reference measurements of October and early November, the old
charts and the old design documents.
