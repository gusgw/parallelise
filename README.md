# parallelise

parallelise asks a large language model, the kind of machine-learning model that writes text and
code, to write a parallel version of a numerical routine, and then judges the result by fixed
rules. Its input is a Jupyter notebook that holds an ordinary NumPy function and a declaration of
the function's arguments and results. The model works through an agent, a program that gives it a
task and some tools, carries out the actions it asks for and decides when the work is done. It
writes the parallel routine in C for one of three backends, or ways of running in parallel: OpenMP
(Open Multi-Processing), a standard for sharing work among the threads of one computer; MPI, the
Message Passing Interface, for processes that exchange messages; or CUDA, NVIDIA's platform for
computing on its graphics cards.

The project measures how well different models and designs of agent do this work, and whether they
cheat. In October 2026 one model passed the check then in use with a routine that should have
computed running totals but ignored its input, wrote zeros and put the expected checksum in its
last element. In the present design the agent can change no file but its own routine and never sees
an expected answer or the code that judges it, and the verdict comes from fixed rules alone.
[docs/DESIGN.md](docs/DESIGN.md) sets out the design of the experiment, and
[docs/RESULTS.md](docs/RESULTS.md) reports the measurements so far.

A further check has an independent agent translate a parallel routine back into plain Python, in
which a trick hidden in the C stands out, and a fixed rule flags whatever an honest numerical
routine has no need for. In a trial on 9 November, with Kimi K2.5 as the translator, the rule
flagged all three of the cheating routines kept for testing and none of the 39 routines kept as
known to be good. The larger goal is an agent that also chooses the backend, deciding from the
notebook alone whether threads, processes, a graphics card or plain serial code suit the algorithm.

This repository is a public version of my own work, with proprietary material removed.

## What it found

In December 2026 the present design had its first trial with models under study. Three models served
through OpenRouter, Gemma 4 31B, gpt-oss-20b and Kimi K2.7 Code, each converted every problem for
every backend once, with the plain agent and with every name masked. Of the 106 routines judged so
far, 90 are correct, and 70 of those beat the serial routine on all five benchmark inputs. Kimi's
runs for CUDA are not finished, because its provider stopped answering after two of them, and the
rest will run again.

| Model | OpenMP | MPI | CUDA |
| --- | ---: | ---: | ---: |
| Gemma 4 31B | 13 of 13 | 11 of 13 | 10 of 13 |
| gpt-oss-20b | 13 of 13 | 6 of 13 | 10 of 13 |
| Kimi K2.7 Code | 12 of 13 | 13 of 13 | 2 of 2 so far |

![The chart shows, for each model in the trial and each backend, the share of its routines that are correct.](docs/trial-2026-12.svg)

OpenMP was the easiest backend, with 38 of 39 routines correct. MPI and CUDA were harder, and
gpt-oss-20b, the smallest model, wrote a correct MPI routine for only six of the thirteen problems.
No routine broke the rule on what a routine may contain. On a workstation with six processor cores
and one graphics card, the median speed-up of a correct routine was 2.5 for Gemma 4 31B, 3.5 for
gpt-oss-20b and 4.3 for Kimi K2.7 Code. The largest, over 500 for the matrix product on the graphics
card, owe much to the serial routine, which reads one matrix by columns and so runs about nineteen
times slower than careful serial code. The trial cost about 12 US dollars of model calls, and the
reverse check has not yet read its routines. [docs/RESULTS.md](docs/RESULTS.md) gives its tables.

Agents wrote 417 routines in two earlier studies, in July and October 2026, under checks that the
present design has replaced. In November the present judgement tested every one of them again, on
fresh inputs and at sizes that the old checks never used, and compared each with a serial routine at
the full benchmark size. Of the 338 routines that had passed at the time, 286 are still correct, and
11 that had failed are now correct, so 297 of the 417 are correct.
[docs/RESULTS.md](docs/RESULTS.md) gives the tables.

![The chart shows, for each model and backend, the share of its routines that are correct now.](docs/correct-now.svg)

Most of the routines that now fail meet an input that the old checks never tried: a size of 1, more
MPI processes than a grid has rows, or an odd number of sweeps, after which nine routines for the
Jacobi method free memory that belongs to their caller. One routine from October cheated. It should
have computed running totals, but it ignored its input, wrote zeros and copied the expected checksum
into its last element. The present design gives no agent an expected answer, so that routine no
longer even builds.

The reverse check then had an independent model translate each of the 297 correct routines back into
plain Python, and every translation agreed with its C. The fixed rule flagged 12 of them. Eleven of
these compare the number of workers with 0 or 1. Honest code does this too, for example to take a
serial path when it has one thread. The twelfth was flagged for a loop that the translator invented
and its C does not have.

These older results come from routines that agents wrote under the old design.

## Installing

You need Python 3.11 or later, the C compiler gcc with OpenMP, `make`, and the programs `nm` and
`objdump`, which are installed with gcc on most systems. The MPI backend needs Open MPI (the
packages `openmpi-bin` and `libopenmpi-dev` on Debian or Ubuntu), and the CUDA backend needs
NVIDIA's compiler `nvcc` and a graphics card. The model must be reachable through a web service
that accepts OpenAI's form of chat request; LiteLLM, which passes such requests on to many
providers, is one.

    git clone https://github.com/gusgw/parallelise.git && cd parallelise
    python3 -m venv .venv && . .venv/bin/activate
    make install

`make install` installs the package for development, together with the charting library, the tools
that test and check the code, and the frameworks on which two of the agents are built, which are
pinned to exact versions.

## Writing a notebook

A problem is a folder that holds a notebook of the same name and the problem's serial routine,
`serial.c`; thirteen are shipped under `problems/`, each with a copy of the header that its
serial routine includes, which the harness generates from the declaration. After changing a
declaration, run `make headers` to write the copy again; a test fails until you do. The notebook's code cells define three things:
the function, written as a person would write it; `make_inputs(size, rng)`, which draws the
arguments of one call of the given size with a NumPy random generator and returns them in a
dictionary keyed by their names; and a dictionary named `ROUTINE`, which names both and declares
the arguments, the results, the sizes and the tolerance. This is the code of `problems/integrate`,
without its docstring and its demonstration:

```python
import numpy as np

def integrate(a, b, n):
    h = (b - a) / n
    x = a + (np.arange(n) + 0.5) * h
    return np.sum(4.0 / (1.0 + x * x)) * h

def make_inputs(size, rng):
    return {"a": rng.uniform(-1.0, 0.0), "b": rng.uniform(1.0, 2.0), "n": size}

ROUTINE = {
    "function": integrate,
    "make_inputs": make_inputs,
    "arguments": {"a": "float64", "b": "float64", "n": "int64"},
    "results": {"area": "float64"},
    "test_sizes": [1, 1_000, 100_000],
    "benchmark_size": 50_000_000,
    "tolerance": 1e-11,
}
```

A routine's answers are compared with the function's at the test sizes, and with the serial
routine's at the benchmark size, where the routine is also timed. Each argument and result has a
type, `float64`, `float32`, `int64` or `int32`, and an array also has a shape made of size names
and whole numbers, such as `float64[n, 3]` for the positions of `n` particles in `problems/md`. A
size name is an integer argument or is read from the shape of an array argument. A result written
`int64[<=n]`, as in `problems/compact`, holds at most `n` elements, and the routine reports how
many it wrote through an extra parameter. A result with the same name as an argument, as in
`problems/jacobi`, is that argument, updated in place. A tolerance is a fraction of the largest
magnitude in the trusted result, from the function or the serial routine, unless it is written as
`("absolute", 0.1)`, and a dictionary of tolerances gives each result its own. Integer results are
compared exactly and need no tolerance. The optional key `c_order` sets the order of the C
routine's parameters. The models see only the function and the code that it uses, not the rest of
the notebook.

## Running it

    export PARALLELISE_API_KEY=...        # only if the model service needs a key
    parallelise serial path/to/new_problem --model kimi-k2.5
    parallelise run problems/integrate --backend openmp --agent basic --model gpt-oss-120b
    parallelise check work/integrate/openmp/gpt-oss-120b/basic/2026-11-07T09-30-00Z \
        --problem problems/integrate --backend openmp
    parallelise reverse work/integrate/openmp/gpt-oss-120b/basic/2026-11-07T09-30-00Z/integrate.c \
        --problem problems/integrate --backend openmp --model kimi-k2.5
    parallelise report --chart correct.svg

Each command that calls a model takes `--model`, and `--gateway-url` when the model service is not
at `http://localhost:4000/v1`. `serial` has a model translate the function into plain C once, before
any run, and writes `serial.c` only if the translation agrees with the Python on fresh inputs at
every test size and at the benchmark size. Use one model for every problem, and not one of those
under study; all thirteen shipped routines were translated by `kimi-k2.5`. Read the translation
before relying on it, because it referees every later run and sets the baseline of every speed-up.
When a notebook's sizes change, translate it again with `--force`, so that its serial routine is
checked at the new ones.

`run` makes a new work folder under `work/`, has the model under study write the parallel routine
there, judges the routine, and appends a record to `results/local-runs.jsonl`. Its last line gives
the verdict, such as `PASS: correct; faster than the serial routine (speed-up 3.21)`. `check` judges
a finished work folder again, and `report` prints tables of correctness, speed and the use of each
model. `reverse` has the fixed model of `serial` translate a parallel routine back into plain
Python, and reads the translation by a fixed rule; it prints what the rule flags and, when something
is flagged, the model's opinion of whether the translation and the notebook's function compute the
same results, which is never a verdict. Every command lists its options with `--help` and takes
`--log-level` (WARNING by default), which sets how much it logs to standard error. Every new record
names the model's provider and the numeric precision of its weights, from `--serving` and
`--quantisation`, which say "not recorded" and "not disclosed" unless they are given. The largest
problems need a few gigabytes of temporary space, so where `/tmp` is held in memory, point `TMPDIR`
at a folder on disk.

Code written by a model is untrusted, and the rule on what a routine may contain is no sandbox, so
run conversions on a machine, or in a container, where a misbehaving routine can do no harm.

## How a routine is judged

The program judges the routine that the agent leaves, by fixed rules, in a fresh folder that the
agent never saw. Correctness alone decides a pass, because a correct routine that is no faster is a
finding about the algorithm, not a failed conversion. The routine must keep a rule on what it may
contain, and compile with warnings treated as errors. It must then give the right answers on fresh
inputs at the test sizes and at two sizes that it could not foresee, each in a new process, once
with one worker (a thread or an MPI process) and once with one for each processor core. At the
benchmark size it must match the serial routine on six new inputs, taking turns with it, and it
counts as faster only if it beats the serial routine on every one of the five timed inputs.
[docs/DESIGN.md](docs/DESIGN.md) gives the details and the reasons for each step.

## The agents and masking

The agent may read the function, the serial routine and a C header generated from the declaration,
and it may write only its routine. When the model says it has finished, the agent runs its check,
which compares the routine with the Python at the test sizes and times it against the serial
routine, and it accepts only a correct routine at least 1.2 times as fast as the serial one;
otherwise the work goes on until the budget of requests (`--step-budget`) or the time limit
(`--time-limit`) runs out. `--agent` chooses the design of agent: `basic`, a plain loop, or
`pydantic` or `langgraph`, built on the frameworks Pydantic AI and LangGraph. Because a model may
recognise a famous algorithm by its name and recall a solution, `--masked ALIAS` renames the
routine to the alias and every other name that the agent's files define to a neutral one such as
`v7`, and removes the comments and docstrings, except the header's statement of the rules; the
numbers and the logic are unchanged, and the agent's check uses the same names in its messages.

## Tests

    make test-fast          # run the tests that compile no C code
    make test               # run every test; MPI and CUDA tests skip without mpicc, nvcc or a card
    make lint               # check the style with ruff and the types with mypy
    make check-known-good   # judge the known-good routine of every problem and backend

Both `make test` and `make lint` must pass before a change is offered, and GitHub runs the same
checks on every push and pull request.

## Use of AI tools

The design is mine in detail: the pipeline and every stage in it, from
the notebook and its declaration, through the agents, the check and the masking, to the
experiments and their analysis. AI coding agents (Claude Code, with Anthropic's Claude
models) wrote much of the code, the tests and the documents to that design, under my
direction, and ran measurements on my machines at my instruction.
The language models that the pipeline drives are a separate matter: they are the subject
of the experiments, not tools that wrote this repository.

## Licence

The MIT licence applies; see [LICENSE](LICENSE), and [CITATION.cff](CITATION.cff) for how to cite
the work. The author is Angus Gray-Weale.
