"""A communicator that compares the collective calls of all processes before each one.

Different calls raise Mismatch on every process, where MPI would wait for ever. A test can
then try every point of failure in one run.
"""

from mpi4py import MPI

SIDE = MPI.COMM_WORLD.Dup()
NAMES = """allgather Allgather Allgatherv allreduce Allreduce alltoall Alltoall Alltoallv barrier
Barrier bcast Bcast Dup exscan Exscan gather Gather Gatherv reduce Reduce scatter Scatter Scatterv
Split""".split()


class Mismatch(BaseException):
    """Not an Exception, so that no error handling catches it."""


def compare(call):
    calls = SIDE.allgather(call)
    if len(set(calls)) > 1:
        raise Mismatch(", ".join(calls))


class Guard(MPI.Intracomm):
    """COMM_WORLD, or a duplicate of it, with compared calls."""


def _compared(name):
    plain = getattr(MPI.Intracomm, name)

    def call(self, *args, **kwargs):
        compare(name)
        return plain(self, *args, **kwargs)

    return call


for _name in NAMES:
    setattr(Guard, _name, _compared(_name))


def together(func):
    """Return func() and the messages of the exceptions of all processes, None without one.

    All processes have to leave func after the same collective calls, by an exception on all of
    them or on none.
    """
    result = error = None
    try:
        result = func()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    compare("end")
    errors = SIDE.allgather(error)
    assert all(errors) or not any(errors), errors
    return result, errors if errors[0] else None
