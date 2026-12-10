"""Reuse JuliaCall on the main thread of one isolated forecast worker."""

from __future__ import annotations

import atexit
import multiprocessing
import os
import threading
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING

from GeoAgent.geoview_result_bridge import current_thread_id, resolve_result_directory

if TYPE_CHECKING:
    from GeoAgent.workflows.reservoir_forecast import ForecastRunResult

_FORECAST_TIMEOUT_S = 600
_RUN_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()


@dataclass
class _Worker:
    process: BaseProcess
    connection: Connection


_worker: _Worker | None = None


def _dispose(worker: _Worker) -> None:
    """Request normal shutdown, then bound the wait even during a native call."""
    try:
        try:
            worker.connection.send(None)
        except (EOFError, OSError):
            pass  # A crashed or already disconnected worker still needs reaping.
        worker.process.join(timeout=5)
        if worker.process.is_alive():
            worker.process.terminate()
            worker.process.join(timeout=5)
        if worker.process.is_alive():
            worker.process.kill()
            worker.process.join(timeout=5)
        worker.process.close()
    finally:
        worker.connection.close()


def _discard(worker: _Worker) -> None:
    global _worker
    with _STATE_LOCK:
        if _worker is not worker:
            return
        _worker = None
    _dispose(worker)


def stop_forecast_worker() -> None:
    """Stop this server's worker, including a forecast currently in progress."""
    with _STATE_LOCK:
        worker = _worker
    if worker is not None:
        _discard(worker)


atexit.register(stop_forecast_worker)


def _get_worker() -> _Worker:
    global _worker
    with _STATE_LOCK:
        if _worker is not None:
            if _worker.process.is_alive():
                return _worker
            _dispose(_worker)
            _worker = None
        context = multiprocessing.get_context("spawn")
        connection, child_connection = context.Pipe()
        process = context.Process(target=_serve, args=(child_connection,), daemon=True)
        try:
            process.start()
        except BaseException:
            connection.close()
            process.close()
            raise
        finally:
            child_connection.close()
        _worker = _Worker(process, connection)
        return _worker


def run_forecast_process(
    deck_path: str,
    months: int,
    source_fingerprint: str,
    control_changes: Mapping[str, object] | None = None,
) -> ForecastRunResult:
    """Serialize forecasts without sharing Julia objects with LangGraph threads."""
    from GeoAgent.workflows.reservoir_forecast import ForecastRunResult

    # Capture request ownership before crossing the process boundary.
    request = (
        deck_path,
        months,
        source_fingerprint,
        dict(control_changes) if control_changes is not None else None,
        str(resolve_result_directory()),
        current_thread_id(),
    )
    with _RUN_LOCK:
        worker = _get_worker()
        try:
            worker.connection.send(request)
            if not worker.connection.poll(_FORECAST_TIMEOUT_S):
                raise TimeoutError(
                    f"The reservoir forecast exceeded its {_FORECAST_TIMEOUT_S}-second limit."
                )
            result = worker.connection.recv()
            if not isinstance(result, dict):
                raise RuntimeError("The reservoir forecast worker returned an invalid result.")
            if "error" in result:
                raise RuntimeError(result["error"])
            if not result.get("run_id") or not isinstance(result.get("summary"), dict):
                raise RuntimeError("The reservoir forecast worker returned an invalid result.")
            return ForecastRunResult(run_id=result["run_id"], summary=result["summary"])
        except TimeoutError:
            _discard(worker)
            raise
        except (EOFError, OSError) as error:
            _discard(worker)
            raise RuntimeError("The reservoir forecast worker stopped without a result.") from error
        except BaseException:
            # Never retry automatically: a result may already have been published.
            _discard(worker)
            raise


def _serve(connection: Connection) -> None:
    """Keep every Julia operation on this process's main thread."""
    parent = multiprocessing.parent_process()
    handles = [connection] if parent is None else [connection, parent.sentinel]
    try:
        while True:
            ready = wait(handles)
            if parent is not None and parent.sentinel in ready:
                return
            try:
                request = connection.recv()
            except (EOFError, OSError):
                return
            if request is None:
                return
            result = _execute(*request)
            try:
                connection.send(result)
            except (EOFError, OSError):
                return
            if "error" in result:
                return  # Discard potentially modified Julia state after a failure.
    finally:
        connection.close()


def _execute(
    deck_path,
    months,
    source_fingerprint,
    control_changes,
    result_directory,
    thread_id,
):
    from langchain_core.runnables import RunnableLambda

    from GeoAgent.workflows.reservoir_forecast import execute_forecast

    os.environ["GEOVIEW_RESULT_DIR"] = result_directory
    try:
        result = RunnableLambda(
            lambda _: execute_forecast(deck_path, months, source_fingerprint, control_changes)
        ).invoke(None, config={"configurable": {"thread_id": thread_id}})
        return {"run_id": result.run_id, "summary": dict(result.summary)}
    except Exception:
        return {"error": traceback.format_exc()}
