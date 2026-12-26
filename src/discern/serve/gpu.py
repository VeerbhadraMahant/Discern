"""The single GPU-call decorator (system-design 8.1).

`gpu(duration=...)` wraps a function with `spaces.GPU` only when the `spaces` package is importable
and the `SPACE_ID` environment variable is set (that is, on a Hugging Face Space). Everywhere else
it only measures. A wrapped call is timed from the outside, so on ZeroGPU the figure includes time
spent waiting for a GPU slice: it is the wall time of the call, not kernel time.

If the first argument has a `record_gpu_ms(name, ms)` method, the measurement is reported to it,
but only on a runtime that has a GPU (a Space, or CUDA visible to torch).

ZeroGPU runs a wrapped call in a forked worker process: arguments and results are pickled, state the
call changes is lost, a callback never reaches the caller, and an exception arrives as a generic
one. A wrapped generator does reach the caller item by item, so progress is yielded; `streamed`
turns a function that reports to a callback into such a generator.
"""

import contextvars
import functools
import importlib
import inspect
import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])
SPACE_ENV_VAR = "SPACE_ID"
Duration = int | Callable[..., int]


def on_space() -> bool:
    """True on a Hugging Face Space with the `spaces` package installed."""
    if not os.environ.get(SPACE_ENV_VAR):
        return False
    try:
        importlib.import_module("spaces")
    except ImportError:
        return False
    return True


def gpu_available() -> bool:
    """Whether a call's wall time counts as GPU time: on a Space, or CUDA visible to torch."""
    if on_space():
        return True
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def gpu(duration: Duration) -> Callable[[F], F]:
    """Decorate a GPU-bound function. `duration` is the seconds requested from ZeroGPU, an int or
    a callable receiving the call's arguments; it comes from config, never a literal."""

    def decorate(fn: F) -> F:
        run: Callable[..., Any] = fn
        if on_space():
            spaces = importlib.import_module("spaces")
            run = spaces.GPU(duration=duration)(fn)

        def record(args: tuple[Any, ...], started: float) -> None:
            recorder = getattr(args[0], "record_gpu_ms", None) if args else None
            if callable(recorder) and gpu_available():
                recorder(fn.__name__, (time.perf_counter() - started) * 1000.0)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return run(*args, **kwargs)
            finally:
                record(args, started)

        @functools.wraps(fn)
        def generator(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                yield from run(*args, **kwargs)
            finally:
                record(args, started)

        return generator if inspect.isgeneratorfunction(fn) else wrapper  # type: ignore[return-value]

    return decorate


@dataclass(frozen=True)
class Done[T]:
    """The last item of `streamed`: what the work returned."""

    value: T


class _Abandoned(Exception):
    """Nobody reads the progress any more (the visitor left), so the work stops."""


def streamed[T](
    work: Callable[[Callable[[float, str], None]], T],
) -> Iterator[tuple[float, str] | Done[T]]:
    """Run `work` in a thread, yielding each (fraction, message) it reports and then its result.
    The thread carries this thread's context variables (ZeroGPU reads the visitor's identity from
    them). An exception in `work` is raised here."""
    updates: queue.Queue[tuple[float, str] | Done[T] | Exception] = queue.Queue()
    abandoned = threading.Event()

    def report(fraction: float, message: str) -> None:
        if abandoned.is_set():
            raise _Abandoned
        updates.put((fraction, message))

    def run() -> None:
        try:
            updates.put(Done(work(report)))
        except Exception as err:
            updates.put(err)

    threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True).start()
    try:
        while True:
            item = updates.get()
            if isinstance(item, Exception):
                raise item
            yield item
            if isinstance(item, Done):
                return
    finally:
        abandoned.set()
