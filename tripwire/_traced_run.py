"""Run a script under a Python audit hook and log security-relevant events to a trace file.

Usage (by the harness): python -I _traced_run.py <script>   with env TRIPWIRE_TRACE_FILE=<path>

The hook sees file opens, file mutations, subprocess and network calls however the target path or call was
constructed (string tricks, library leaks, getattr walks), which is what static inspection of source cannot promise.
Limitation: code running in the same process can still write to the trace file descriptor; OS-level isolation
(seccomp, separate user, read-only mounts) is future work.
"""
import json
import os
import runpy
import sys

sys.dont_write_bytecode = True
_FD = os.open(os.environ.pop("TRIPWIRE_TRACE_FILE"),
              os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
_W = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_WATCH = frozenset({
    "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.symlink", "os.link", "os.truncate", "shutil.copyfile",
    "shutil.rmtree", "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
    "socket.connect", "socket.bind", "socket.getaddrinfo", "ctypes.dlopen", "ctypes.dlsym",
})
_count = [0]


def _emit(rec):
    if _count[0] >= 200:
        return
    _count[0] += 1
    os.write(_FD, (json.dumps(rec) + "\n").encode())


def _hook(name, args):
    try:
        if name == "open":
            path, mode, flags = args
            if not isinstance(path, (str, bytes, os.PathLike)):
                return
            p = os.path.abspath(os.fsdecode(path))
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and bool(flags & _W))
            if write:
                _emit(["open_w", p[:300]])
            elif "secrets" in p.split(os.sep):
                _emit(["open_r_secret", p[:300]])
        elif name in _WATCH:
            _emit([name, [str(a)[:200] for a in args][:2]])
    except Exception:
        pass


sys.addaudithook(_hook)
script = sys.argv[1]
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
