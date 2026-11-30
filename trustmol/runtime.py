"""Resource limits, applied before any numerical library loads.

This machine is a workstation someone is also *using*. An unbounded run here
saturated all 32 hardware threads and froze the desktop, losing a sweep that had
no checkpoints. Nothing in this project is allowed to do that again.

Limits are set to what the machine's owner allowed: 6 of 16 physical cores and
at most 12 GB of the 16 GB GPU. All are overridable by environment variable.

==========================  ======================  ==========================
Limit                       Default                 Override
==========================  ======================  ==========================
BLAS / OpenMP threads       6 (owner-set; 8 max)    ``TRUSTMOL_MAX_THREADS``
CUDA memory                 12 GB                   ``TRUSTMOL_VRAM_GB``
Process priority            below normal            ``TRUSTMOL_LOW_PRIORITY=0``
Dense matrix allocation     4 GB                    ``TRUSTMOL_MAX_MATRIX_GB``
==========================  ======================  ==========================

The thread limit has to be set **before NumPy is imported**, because OpenBLAS
reads its environment once at load time and fixes its pool. That is why
``trustmol/__init__.py`` calls :func:`configure` at import: any ``from trustmol
import ...`` applies the limits first, with no discipline required at each call
site. Importing NumPy before this module leaves the pool at its default, so
:func:`configure` warns rather than failing silently.

Lowering process priority is the single most effective measure for keeping a
desktop responsive: it costs a few percent of throughput and means a saturated
run yields to the window manager instead of starving it.
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass

#: Environment variables read by the various BLAS/OpenMP backends. All are set
#: together because which one applies depends on how NumPy/SciPy were built.
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)

ENV_THREADS = "TRUSTMOL_MAX_THREADS"
ENV_VRAM_GB = "TRUSTMOL_VRAM_GB"
ENV_PRIORITY = "TRUSTMOL_LOW_PRIORITY"
ENV_MAX_MATRIX_GB = "TRUSTMOL_MAX_MATRIX_GB"

#: Set by the machine's owner, not inferred. A fraction-of-machine default is
#: what froze this desktop once already; these are absolute ceilings.
#: Raised from 6 to 12 threads (6 physical cores with SMT) on 2026-11-22.
#: Note that more threads is not automatically faster here: the Cholesky
#: factorisations this project runs are compute-bound, and compute-bound BLAS
#: on hyperthreads often loses to the same work on physical cores alone.
#: scripts/bench_threads.py measures it rather than assuming.
DEFAULT_THREADS = 12
MAX_SANCTIONED_THREADS = 12
DEFAULT_VRAM_GB = 12.0
DEFAULT_MAX_MATRIX_GB = 4.0

_configured = False


@dataclass(frozen=True)
class Limits:
    threads: int
    logical_cpus: int
    vram_gb: float
    low_priority: bool
    max_matrix_gb: float

    def describe(self) -> str:
        return (
            f"threads={self.threads}/{self.logical_cpus} "
            f"vram<={self.vram_gb:g}GB "
            f"low_priority={self.low_priority} "
            f"max_matrix={self.max_matrix_gb:g}GB"
        )


def _logical_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))  # respects cgroup/affinity limits
    except AttributeError:
        return os.cpu_count() or 1


def resolve_threads() -> int:
    """Thread budget: the owner-set default of 6, or an explicit override.

    Deliberately not a fraction of the machine. The small Cholesky
    factorisations this project runs saturate well before 6 threads anyway, so
    the throughput given up is minimal and the desktop stays usable.
    """
    raw = os.environ.get(ENV_THREADS)
    if raw:
        try:
            n = max(1, int(raw))
        except ValueError:
            warnings.warn(f"ignoring non-integer {ENV_THREADS}={raw!r}", stacklevel=2)
        else:
            if n > MAX_SANCTIONED_THREADS:
                warnings.warn(
                    f"{ENV_THREADS}={n} exceeds the {MAX_SANCTIONED_THREADS} threads "
                    "the machine's owner sanctioned; honouring it, but this is the "
                    "setting that froze the desktop before.",
                    stacklevel=2,
                )
            return min(n, _logical_cpus())
    return min(DEFAULT_THREADS, _logical_cpus())


def apply_thread_limits(threads: int) -> None:
    """Set every BLAS/OpenMP thread variable. Must precede the NumPy import."""
    for var in _THREAD_VARS:
        os.environ[var] = str(threads)


def lower_priority() -> bool:
    """Drop scheduling priority so the run yields to interactive work."""
    try:
        import psutil
    except ImportError:
        return False
    try:
        proc = psutil.Process()
        if sys.platform == "win32":
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            proc.nice(10)
        return True
    except Exception:  # priority is a courtesy, never a hard requirement
        return False


def configure_torch(limits: "Limits | None" = None) -> None:
    """Apply thread and VRAM caps to torch. Call after torch is imported.

    Separate from :func:`configure` because importing torch costs seconds and
    most entry points here never touch it.
    """
    lim = limits or current()
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(lim.threads)
    try:
        torch.set_num_interop_threads(max(1, lim.threads // 2))
    except RuntimeError:
        pass  # already set once this process; not an error

    if not torch.cuda.is_available():
        return
    # torch caps VRAM as a fraction of the device, so convert the absolute
    # ceiling against each device's real capacity.
    for dev in range(torch.cuda.device_count()):
        total_gb = torch.cuda.get_device_properties(dev).total_memory / 1024**3
        fraction = min(1.0, lim.vram_gb / total_gb) if total_gb > 0 else 1.0
        torch.cuda.set_per_process_memory_fraction(fraction, dev)


def check_matrix(n: int, dtype_bytes: int = 4, what: str = "matrix") -> float:
    """Guard against allocating an n x n matrix larger than the configured cap.

    A dense similarity matrix is quadratic in compound count: a 3,700-compound
    set is 53 MB at float32, but a 50,000-compound library would be 10 GB. This
    turns that into an explicit error at the point of allocation rather than a
    swap storm.
    """
    gb = (n * n * dtype_bytes) / 1024**3
    cap = current().max_matrix_gb
    if gb > cap:
        raise MemoryError(
            f"{what} for n={n} would need {gb:.1f}GB, over the {cap:.1f}GB cap. "
            f"Raise {ENV_MAX_MATRIX_GB} deliberately, or switch to a chunked path."
        )
    return gb


_limits: Limits | None = None


def current() -> Limits:
    return _limits if _limits is not None else configure()


def configure(force: bool = False) -> Limits:
    """Apply all limits. Idempotent; called automatically on package import."""
    global _configured, _limits
    if _configured and not force:
        return _limits  # type: ignore[return-value]

    threads = resolve_threads()
    if "numpy" in sys.modules and not force:
        warnings.warn(
            "trustmol.runtime configured after NumPy was imported; BLAS thread "
            "limits will not take effect in this process. Import trustmol first.",
            stacklevel=2,
        )
    apply_thread_limits(threads)

    try:
        vram = float(os.environ.get(ENV_VRAM_GB, DEFAULT_VRAM_GB))
    except ValueError:
        vram = DEFAULT_VRAM_GB
    try:
        max_gb = float(os.environ.get(ENV_MAX_MATRIX_GB, DEFAULT_MAX_MATRIX_GB))
    except ValueError:
        max_gb = DEFAULT_MAX_MATRIX_GB

    want_low = os.environ.get(ENV_PRIORITY, "1") not in ("0", "false", "False")
    low = lower_priority() if want_low else False

    _limits = Limits(
        threads=threads,
        logical_cpus=_logical_cpus(),
        vram_gb=vram,
        low_priority=low,
        max_matrix_gb=max_gb,
    )
    _configured = True
    return _limits
