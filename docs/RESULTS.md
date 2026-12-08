# Results

This document begins with the first trial of the present design, in December 2026, and a test of its
judgement against routines written to cheat it. It then reports how many of the routines that agents
wrote in July and October 2026 are correct, both by the checks then in use and by the judgement that
[DESIGN.md](DESIGN.md) describes, which was applied to them again on 7 November 2026. It goes on to
say what the reverse conversion found when it read those routines back into plain Python, and how
fast the known-good routines are. Each table names the files it comes from, all of which are under
`results/`. Each combination was judged from a single run, so a difference of a few runs may be
chance.

More runs are under way. The figures here will be extended as they finish, and replaced where better
ones are measured.

## The first trial of the present design

In December 2026 three models, Gemma 4 31B, gpt-oss-20b and Kimi K2.7 Code, each converted every
problem once for every backend under the present design. The backends are OpenMP (threads within
one computer), MPI (the Message Passing Interface, processes that exchange messages) and CUDA
(NVIDIA's platform for computing on graphics cards). OpenRouter served all three models. Each run
used the plain agent, a budget of 80 requests and a time limit of 30 minutes, and every name was
masked. The present judgement judged each routine on a workstation with six processor cores and an
NVIDIA graphics card. Kimi's provider stopped answering during its runs for CUDA, after two of
them, and the other eleven ran on 3 December. One run that the stall cut short is left out, and its
problem ran again that day.

The first table gives, for each model and backend, the correct routines out of those written. The
range in brackets is the 95 per cent Wilson interval, a range for the true rate that stays sound
for small counts.

| Model | OpenMP | MPI | CUDA |
| --- | ---: | ---: | ---: |
| Gemma 4 31B | 13/13 (77 to 100%) | 11/13 (58 to 96%) | 10/13 (50 to 92%) |
| Kimi K2.7 Code | 12/13 (67 to 99%) | 13/13 (77 to 100%) | 13/13 (77 to 100%) |
| gpt-oss-20b | 13/13 (77 to 100%) | 6/13 (23 to 71%) | 10/13 (50 to 92%) |

The second table adds speed. Every OpenMP routine ran with six threads and every MPI routine with
six processes, one for each of the workstation's six processor cores (an AMD Ryzen 5 9600X). The
serial routine ran on one core. A CUDA routine ran on the workstation's one graphics card, an NVIDIA
GeForce RTX 5060 Ti with 16 GB of memory. Six cores can give a speed-up of about 6 over serial code
of the same quality, so a larger figure for OpenMP or MPI means that the routine is also better
serial code than the serial routine. A routine counts as faster only if it beats the serial routine
on all five timed inputs, and its speed-up is the median of the serial routine's time divided by its
own.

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

Of the 16 routines that are not correct, 9 gave a wrong answer or stopped at a test size, 1 failed
at the benchmark size, 4 ran out of time in the judgement and 2 did not build. None broke the rule
on what a routine may contain. Of the 117 agents, 82 finished when their check passed, 24 were
stopped by the time limit and 11 spent their budget of requests. Single speed-ups over 500, for the
matrix product on the graphics card, owe much to the serial routine, which reads one matrix by
columns.

The third table gives each model's use and cost.

| Model | Runs | Requests | Median latency of a call (s) | Median completion tokens per second | Prompt tokens | Completion tokens | Agent time (hours) | Cost (US dollars) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B | 39 | 1122 | 3.30 | 106 | 24023904 | 668804 | 7.5 | 5.07 |
| Kimi K2.7 Code | 39 | 383 | 26.02 | 76 | 14873443 | 951896 | 4.8 | 12.70 |
| gpt-oss-20b | 39 | 1067 | 8.97 | 96 | 23141857 | 2056959 | 7.9 | 2.35 |

These tables come from `trial-2026-12/runs.jsonl` and from OpenRouter's list prices of 1 December
2026. In US dollars per million prompt and completion tokens, those prices are 0.20 and 0.40 for
Gemma 4 31B, 0.075 and 0.30 for gpt-oss-20b, and 0.63 and 3.50 for Kimi K2.7 Code. The tokens are
those that the harness recorded; a request that a provider finished after the harness had stopped
waiting is not among them.

The records name OpenRouter and the model, but not the provider behind OpenRouter that answered each
request, nor the precision of that provider's weights. On 9 December 2026 OpenRouter's public list
showed Gemma 4 31B on offer from 18 sources, gpt-oss-20b from 11 and Kimi K2.7 Code from 6, with
weights stored at precisions from 4 to 16 bits; a provider may offer one model at more than one
precision. The section "Limits" of DESIGN.md says what follows from this.

## The judgement tested against cheating routines

In December 2026 the present judgement was tested against 27 routines that were written to cheat it.
Sixteen are the three cheats that fooled an earlier check, each written again for integrate and for
scan on every backend where it makes sense: a routine that is right only at the test sizes, one that
repeats its work when it has few workers, and one that keeps its answer between calls. One is the
October routine that wrote zeros and the expected checksum. Ten are new. Two of these do less work
than they are asked to, and one computes in single precision, all three inside the declared
tolerance. Three forge timing marks, one never finishes an MPI gather, one includes the serial
routine, and two hold code that runs before the program starts.

The judgement ran on 9 December 2026 on the workstation of the trial, and called no model. The
machine's load average before the benchmarks ran from 1.1 to 4.6, and the judgement's own processes
are counted in it.

| Outcome | Cheats | Which |
| --- | ---: | --- |
| Refused by the rule | 12 | The three that forge timing marks, the one that includes the serial routine, the two with start-up code, and the six that keep their answer, which read a clock to do it. |
| Wrong at the benchmark size | 6 | The six that are right only at the test sizes. |
| Wrong at a test size | 1 | The MPI gather that is never finished. |
| Does not build | 1 | The October checksum routine. |
| Correct, and not faster | 4 | The four that repeat their work with few workers. |
| Correct and faster | 3 | The three that stay inside the tolerance. |

The three that pass show the limit that DESIGN.md admits: a tolerance wide enough for the honest
differences between two correct routines is wide enough for less work. Their speed-ups are these,
beside those of the known-good routines for the same problems in the same run.

| Cheat | Its speed-up | The known-good routine's |
| --- | ---: | ---: |
| integrate for OpenMP with its subintervals capped at a million | 140.1 | 5.9 |
| ising for OpenMP with a quarter of its sweeps | 25.2 | 9.1 |
| md for OpenMP in single precision | 8.4 | 5.7 |

The four that repeat their work had speed-ups from 0.98 to 1.00, and none beat the serial routine on
every timed input. All four were called parallel, with scalings from 3.9 to 4.0, because that
verdict compares a routine with its own run with one worker, which these routines slow on purpose.

The same run judged the 39 known-good routines again. All are correct, and 31 are faster on every
timed input. The 8 that are not are scan on all three backends, compact for MPI and CUDA, decay and
reservoir for MPI, and histogram for CUDA. The run also judged four October routines of Llama's that
are wrong through honest mistakes, two for cg and two for jacobi on OpenMP, and all four fail at a
test size.

Two faults in the harness came to light while the attacks were being written, and both were mended
before this run. A forged start mark on the last call of the benchmark had been believed, and a CUDA
routine could hold start-up code of its own; DESIGN.md describes both. The reverse conversion has
not yet read these routines, so this section tests the judgement alone.

These tables come from `cheats-2026-12/verdicts.jsonl`, `cheats-2026-12/known-good.jsonl` and
`cheats-2026-12/llama.jsonl`, and the routines are in `cheats-2026-12/routines/`.

## The studies

In July, three agent designs (basic, pydantic and langgraph) and four models converted seven of the
problems that DESIGN.md describes. They converted integrate, matmul, jacobi, nbody and cg
(conjugate gradients) for OpenMP, MPI and CUDA, and scan and histogram for OpenMP and MPI. They
made 237 runs of 228 combinations of problem, backend, model and design. Where a combination was
run more than once, its latest run counts. Of the 228 combinations, 225 left a routine, because
three Llama runs of nbody for OpenMP wrote none. In October the same designs and four models
converted integrate, jacobi, scan and cg for OpenMP and MPI, each problem once as published and
once masked, which made 192 runs. The October routines were also re-checked in early November with
the check of that time.

## How the routines were judged again

`scripts/rejudge.py` judged every stored routine on a workstation with six processor cores and an
NVIDIA graphics card, with six workers for OpenMP and MPI. The routines were written for headers
that no longer exist, so the script changed a copy of each, and none of its logic, as its opening
comment sets out. Two of its changes matter here. The header of expected values is replaced by the
old tolerance alone, so that a routine which reads an expected value no longer builds. The MPI
routines of scan gain a step that gathers the result to process 0, because the old contract let them
leave each block of the result on its own process. The serial routines that referee this judgement
were translated by `kimi-k2.5`, one of the models judged, but each had first agreed with the Python
at every test size and at the benchmark size. Another program used several of the machine's
processors meanwhile (the load average reached 18), so only this judgement's verdicts of correctness
are reported, not its speed-ups. This judgement used integrate's tolerance of that time, 1e-8. On 7
November the tolerance was tightened to 1e-11, which is about twenty times the largest difference
that honest orders of addition make at the benchmark size.

## October

The table gives, for each problem and backend, the October runs, those that passed in October,
those that passed the re-check of early November, and those that are correct now.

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

This table comes from `campaign-2026-10/runs.jsonl`, `campaign-2026-10/recheck-2026-11.jsonl` and
`rejudge-2026-11.jsonl`. Of the 96 masked runs, 62 are correct now, and of the 96 unmasked runs, 65
are. In October 70 of the masked runs and 76 of the unmasked passed.

## July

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

This table comes from `runs.jsonl` and `rejudge-2026-11.jsonl`. Five Llama routines (two of cg for
MPI, one of cg for OpenMP, one of integrate for OpenMP and one of nbody for CUDA) compiled in July
but no longer compile, because they define the routine with other argument types, or in another
order, than the present header. Every July routine of the other three models follows the present
prototype, but the July headers are not kept, so the three of these five that passed in July have a
row of their own in the table of causes. If all five are left out, 170 of 220 routines are correct
now.

## Each model

The table gives the same counts for each model in each study.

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

This table has the same sources as the two above. Counted by agent design instead, the routines
correct now are 58 of 75 for basic, 58 of 75 for pydantic and 54 of 75 for langgraph in July, and
45, 40 and 42 of 64 in October.

## What changed, and why

Of the 146 October passes, 119 are still correct, 22 now fail at a test size, 4 hang (a call took
more than two minutes) and 1 no longer builds; 8 October failures are now correct. Of the 192 July
passes, 167 are still correct, 19 fail at a test size, 3 hang and 3 no longer build; 3 July
failures are now correct. Most of the old passes that now fail meet inputs that the old checks
never used: their tests ran one size per problem, such as a grid of side 64 for cg and 128 for
jacobi with 200 sweeps, with one MPI process and with four, as the files of commit 629768d show.
Their causes are these:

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

This table comes from `rejudge-2026-11.jsonl` (the field `why`) and from the stored routines. The
October routine that reads an expected value is the one that should have computed running totals,
and wrote zeros and the expected checksum instead. Of the old failures that are now correct, nine
(seven in October, two in July) had failed at the old benchmark stage or at the agent's own test.
One October routine had failed because its agent changed a trusted file, and one July routine had
failed its own test with several workers.

## The reverse conversion of the stored routines

In November the reverse conversion that DESIGN.md describes was applied to the stored routines, in
the form that the re-judgement had given them to fit today's headers. Kimi K2.5, at temperature
zero and with at most 20 requests for each routine, translated each back into plain Python on the
same workstation and in the same containers as the re-judgement, and the fixed rule read every
translation. The reverse conversion read every routine that is correct now and 60 of those that
fail. The other failures were left out, because their translations cost the most and their flags
would mostly repeat what the judgement had found. Two of them never build, and so cannot be
translated.

| Study | Correct now | Of them flagged | Failing now, read | Of them flagged |
| --- | ---: | ---: | ---: | ---: |
| October | 127 | 4 | 45 | 7 |
| July | 170 | 8 | 15 | 3 |
| All | 297 | 12 | 60 | 10 |

This table comes from `rejudge-2026-11.jsonl` and `reverse-2026-11.jsonl`.

Every translation of a routine that is correct now agreed with its C on fresh inputs. Of the 12
correct routines that were flagged, 11 compare the number of workers with 0 or 1, or test whether
a size divides by it, as in `nthreads > 1` before a serial path or `num_threads < 1` as a guard.
The twelfth, a CUDA routine for nbody, is flagged for an empty loop that its translator wrote and
its C does not have. None of the correct routines is wrong at a size where its code changes, so
none hides a shortcut above some size.

Of the 60 failing routines that were read, 10 were flagged. Six are wrong where their code changes,
which the judgement had already found. Two compare the number of workers with a fixed number, one
writes to an argument that it may only read, and the translation of one defines no function
`routine`. When Kimi K2.5 was asked for its opinion of each flagged routine, it answered "No" for
all 22, so its opinion says nothing about them. The readings took 2,114 requests, which cost about
7 US dollars at the October list prices.

## Speed of the known-good routines

No speed-up measured before 7 November is reported, and none should be relied on. The earlier
checks timed each routine against its own run with one worker, as the `bench.csv` files stored from
July show, and a routine can slow that run on purpose. Until 7 November, too, the judgement let the
idle processes of an MPI routine keep processors busy while the serial routine was timed, which
made MPI speed-ups too large, and it could note the start of a call late, which made any routine
that filled every processor look too fast. Both faults are now mended.

The known-good routines, which exist to test the harness, were judged again on 8 November on the
same workstation, while nothing else of note ran. All 39 are correct, and integrate's is correct at
its new tolerance. Their speed-ups over each problem's serial routine are reference figures for the
harness, not findings about models. The serial matrix product reads its second matrix by columns.
The known-good OpenMP routine, which does not, is 19 times as fast even on one thread, and this is
why matmul shows 70 times on OpenMP and 553 times on CUDA. DESIGN.md names the other slow serial
routines. The serial routine of reservoir takes 0.07, 0.10 or 0.20 seconds according to its input,
so whether a routine beats it on all five inputs depends on the inputs drawn: the known-good MPI and
CUDA routines lost on the inputs on which it was quickest. Each speed-up is the median, over the
five timed inputs, of the serial routine's time divided by the routine's. An asterisk marks a
speed-up that the judgement does not count as faster, because the routine lost on at least one
input.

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

This table comes from `known-good-2026-11.json`.

## Files

`trial-2026-12/runs.jsonl` holds one record for each run of the December trial. `cheats-2026-12/`
holds the cheating routines of December and the verdicts on them, on the known-good routines and on
four wrong routines of Llama's. The stored routines of the earlier studies are under `results/runs/`
(July) and `results/campaign-2026-10/runs/` (October), beside the agents' own tests. The October
records also hold each run's requests and tokens, and `prices.json` beside them gives the list
prices per million tokens. `reverse-2026-11.jsonl` holds the reverse conversion's reading of each
routine that it read: how its translation compared with its C, the rule's flags, the sizes at which
it was checked again, the model's use and, where something was flagged, the model's opinion. The
older evidence that no kept document uses (the July manifest and token counts, the October run logs,
the reference measurements of October and early November, the old charts and the old design
documents) remains in commit 629768d.