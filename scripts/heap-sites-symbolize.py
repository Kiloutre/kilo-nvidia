"""Symbolize the `heap site` lines of a victory log (VICTORY_HEAP_SITES=1) offline.

The layer logs each sampled allocation site's frames as `module+0xoffset` words
(`crates/victory-gpu/src/heapsites.rs`). This turns them into function, file and line with
the build's PDB through Windows' own dbghelp.dll (ctypes; nothing to install), and names
each site's owner: its first frame outside the allocator and the standard library.

Run with `python -I` (the log and the build are data):

    python -I scripts/heap-sites-symbolize.py <log> --exe <dir>/victory.exe [--pdb-dir <dir>]
        [--report last|all|N] [--inline] [--out report.md]

`--exe` may be given several times (any module named in the frames: `victory.exe`,
another DLL with its PDB). The PDB is looked for beside each module and in `--pdb-dir`.
Frames in modules not given (the title's code, system DLLs) are left as they are.

`--selftest <exe>` symbolizes the module's entry point and a few addresses in its code, to
check that dbghelp and the PDB load (no log needed).
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import os
import re
import struct
import sys

SYMOPT_UNDNAME = 0x2
SYMOPT_LOAD_LINES = 0x10
SYMOPT_FAIL_CRITICAL_ERRORS = 0x200
SYMOPT_NO_PROMPTS = 0x80000
MAX_NAME = 1024


class SYMBOL_INFOW(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wt.ULONG),
        ("TypeIndex", wt.ULONG),
        ("Reserved", ctypes.c_uint64 * 2),
        ("Index", wt.ULONG),
        ("Size", wt.ULONG),
        ("ModBase", ctypes.c_uint64),
        ("Flags", wt.ULONG),
        ("Value", ctypes.c_uint64),
        ("Address", ctypes.c_uint64),
        ("Register", wt.ULONG),
        ("Scope", wt.ULONG),
        ("Tag", wt.ULONG),
        ("NameLen", wt.ULONG),
        ("MaxNameLen", wt.ULONG),
        ("Name", wt.WCHAR * 1),
    ]


class IMAGEHLP_LINEW64(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wt.DWORD),
        ("Key", ctypes.c_void_p),
        ("LineNumber", wt.DWORD),
        ("FileName", ctypes.c_wchar_p),
        ("Address", ctypes.c_uint64),
    ]


class Symbols:
    """dbghelp over the modules given, each loaded at a made-up base (offsets are what count)."""

    def __init__(self, modules: list[str], pdb_dirs: list[str]):
        dbg = ctypes.WinDLL(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "dbghelp.dll"), use_last_error=True)
        self.dbg = dbg
        dbg.SymSetOptions.restype = wt.DWORD
        dbg.SymSetOptions.argtypes = [wt.DWORD]
        dbg.SymInitializeW.restype = wt.BOOL
        dbg.SymInitializeW.argtypes = [wt.HANDLE, wt.LPCWSTR, wt.BOOL]
        dbg.SymLoadModuleExW.restype = ctypes.c_uint64
        dbg.SymLoadModuleExW.argtypes = [wt.HANDLE, wt.HANDLE, wt.LPCWSTR, wt.LPCWSTR, ctypes.c_uint64, wt.DWORD,
                                         ctypes.c_void_p, wt.DWORD]
        dbg.SymFromAddrW.restype = wt.BOOL
        dbg.SymFromAddrW.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
        dbg.SymGetLineFromAddrW64.restype = wt.BOOL
        dbg.SymGetLineFromAddrW64.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(wt.DWORD),
                                              ctypes.POINTER(IMAGEHLP_LINEW64)]
        self.inline = all(hasattr(dbg, f) for f in ("SymAddrIncludeInlineTrace", "SymQueryInlineTrace",
                                                    "SymFromInlineContextW", "SymGetLineFromInlineContextW"))
        if self.inline:
            dbg.SymAddrIncludeInlineTrace.restype = wt.DWORD
            dbg.SymAddrIncludeInlineTrace.argtypes = [wt.HANDLE, ctypes.c_uint64]
            dbg.SymQueryInlineTrace.restype = wt.BOOL
            dbg.SymQueryInlineTrace.argtypes = [wt.HANDLE, ctypes.c_uint64, wt.DWORD, ctypes.c_uint64, ctypes.c_uint64,
                                                ctypes.POINTER(wt.DWORD), ctypes.POINTER(wt.DWORD)]
            dbg.SymFromInlineContextW.restype = wt.BOOL
            dbg.SymFromInlineContextW.argtypes = [wt.HANDLE, ctypes.c_uint64, wt.DWORD,
                                                  ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
            dbg.SymGetLineFromInlineContextW.restype = wt.BOOL
            dbg.SymGetLineFromInlineContextW.argtypes = [wt.HANDLE, ctypes.c_uint64, wt.DWORD, ctypes.c_uint64,
                                                         ctypes.POINTER(wt.DWORD), ctypes.POINTER(IMAGEHLP_LINEW64)]
        # Not SYMOPT_DEFERRED_LOADS: a deferred load of a module given by path failed (error 126) with
        # the system dbghelp; loading at once works.
        dbg.SymSetOptions(SYMOPT_UNDNAME | SYMOPT_LOAD_LINES | SYMOPT_FAIL_CRITICAL_ERRORS
                          | SYMOPT_NO_PROMPTS)
        self.h = wt.HANDLE(0x5EA5)  # any unique value: no process is attached
        dirs = [os.path.dirname(os.path.abspath(m)) for m in modules] + [os.path.abspath(d) for d in pdb_dirs]
        if not dbg.SymInitializeW(self.h, ";".join(dirs), False):
            raise OSError(f"SymInitializeW failed: {ctypes.get_last_error()}")
        self.bases: dict[str, int] = {}
        base = 0x1_0000_0000
        for m in modules:
            got = dbg.SymLoadModuleExW(self.h, None, os.path.abspath(m), None, base, 0, None, 0)
            if not got:
                raise OSError(f"SymLoadModuleExW({m}) failed: {ctypes.get_last_error()}")
            self.bases[os.path.basename(m).lower()] = got
            base += 0x1_0000_0000

    def _symbol(self) -> tuple[ctypes.Array, SYMBOL_INFOW]:
        buf = ctypes.create_string_buffer(ctypes.sizeof(SYMBOL_INFOW) + MAX_NAME * 2)
        info = SYMBOL_INFOW.from_buffer(buf)
        info.SizeOfStruct = ctypes.sizeof(SYMBOL_INFOW)
        info.MaxNameLen = MAX_NAME
        return buf, info

    @staticmethod
    def _name(info: SYMBOL_INFOW) -> str:
        at = ctypes.addressof(info) + SYMBOL_INFOW.Name.offset
        return ctypes.wstring_at(at, info.NameLen)

    def resolve(self, module: str, offset: int, inline: bool) -> list[str] | None:
        """The function (and file:line) at a return address, inline frames innermost first; None if the
        module was not given."""
        base = self.bases.get(module.lower())
        if base is None:
            return None
        # A return address: the call is just before it.
        addr = base + max(offset - 1, 0)
        out: list[str] = []
        if inline and self.inline:
            n = self.dbg.SymAddrIncludeInlineTrace(self.h, addr)
            ctx, idx = wt.DWORD(0), wt.DWORD(0)
            if n and self.dbg.SymQueryInlineTrace(self.h, addr, 0, addr, addr, ctypes.byref(ctx), ctypes.byref(idx)):
                for i in range(n):
                    buf, info = self._symbol()
                    disp = ctypes.c_uint64(0)
                    if not self.dbg.SymFromInlineContextW(self.h, addr, ctx.value + i, ctypes.byref(disp),
                                                          ctypes.byref(info)):
                        break
                    line = IMAGEHLP_LINEW64()
                    line.SizeOfStruct = ctypes.sizeof(IMAGEHLP_LINEW64)
                    d32 = wt.DWORD(0)
                    where = ""
                    if self.dbg.SymGetLineFromInlineContextW(self.h, addr, ctx.value + i, 0, ctypes.byref(d32),
                                                             ctypes.byref(line)):
                        where = f" {short_path(line.FileName)}:{line.LineNumber}"
                    out.append(f"{self._name(info)} [inline]{where}")
        buf, info = self._symbol()
        disp = ctypes.c_uint64(0)
        if self.dbg.SymFromAddrW(self.h, addr, ctypes.byref(disp), ctypes.byref(info)):
            name = f"{self._name(info)}+{disp.value:#x}"
        else:
            name = f"{module}+{offset:#x} (no symbol)"
        line = IMAGEHLP_LINEW64()
        line.SizeOfStruct = ctypes.sizeof(IMAGEHLP_LINEW64)
        d32 = wt.DWORD(0)
        if self.dbg.SymGetLineFromAddrW64(self.h, addr, ctypes.byref(d32), ctypes.byref(line)):
            name += f" {short_path(line.FileName)}:{line.LineNumber}"
        out.append(name)
        return out


def short_path(p: str | None) -> str:
    if not p:
        return "?"
    p = p.replace("\\", "/")
    for mark in ("/crates/", "/apps/", "/library/", "/registry/src/", "/rustc/"):
        k = p.find(mark)
        if k >= 0:
            return p[k + 1:]
    return p


# Frames inside the allocator, the standard library and generic containers: not an owner.
NOT_OWNER = re.compile(
    r"^(alloc::|core::|std::|hashbrown::|__rust|__rdl|__rg|victory_gpu::heapcount|victory_gpu::heapsites|"
    r"victory_gpu::_::__rust|victory_gpu::heapdirect|"
    r"mimalloc|_mi_|mi_|<alloc::|<core::|<std::|<hashbrown::|<victory_gpu::heapcount|smallvec::|<smallvec::)"
)

SITE = re.compile(r"heap site (\d+): ([\d.]+) MB live \(estimated\), (\d+) recorded blocks live asking ([\d.]+) MB, "
                  r"biggest (\d+) KB, (\d+) samples ever; stack ([0-9a-f]+): (.*)$")
HEAD = re.compile(r"heap sites: ([\d.]+) MB live by the samples \(estimated\) in (\d+) recorded blocks at (\d+) sites; "
                  r"mimalloc committed ([\d.]+) MB, reserved ([\d.]+) MB")
FRAME = re.compile(r"^(?:([^\s+]+)\+0x([0-9a-f]+)|0x([0-9a-f]+))$")
N = re.compile(r"\bn=(\d+)\b")


def parse(paths: list[str]) -> list[dict]:
    """Reports in log order: {'n', 'head', 'sites': [...]}; a header line starts a report."""
    reports: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = re.sub(r"\x1b\[[0-9;]*m", "", raw.rstrip("\n"))
                n = N.search(line)
                h = HEAD.search(line)
                if h:
                    reports.append({"n": int(n.group(1)) if n else len(reports) + 1, "head": h.groups(),
                                    "line": line, "sites": []})
                    continue
                s = SITE.search(line)
                if s and reports:
                    frames = []
                    for word in s.group(8).split():
                        m = FRAME.match(word)
                        if not m:
                            break
                        frames.append((m.group(1), int(m.group(2), 16)) if m.group(1) else (None, int(m.group(3), 16)))
                    reports[-1]["sites"].append({
                        "rank": int(s.group(1)), "mb": float(s.group(2)), "count": int(s.group(3)),
                        "asked_mb": float(s.group(4)), "biggest_kb": int(s.group(5)), "ever": int(s.group(6)),
                        "key": s.group(7), "frames": frames,
                    })
    return reports


def render(reports: list[dict], syms: Symbols, which: str, inline: bool) -> str:
    if which == "all":
        chosen = reports
    elif which == "last":
        chosen = reports[-1:]
    else:
        chosen = [r for r in reports if r["n"] == int(which)]
    out = []
    for r in chosen:
        live, blocks, sites, committed, reserved = r["head"]
        out.append(f"## Report n={r['n']}: {live} MB live by the samples in {blocks} recorded blocks at {sites} sites; "
                   f"mimalloc committed {committed} MB, reserved {reserved} MB\n")
        out.append("| # | MB live (est.) | blocks live | MB asked | biggest KB | owner (first frame outside alloc/std) |")
        out.append("|---:|---:|---:|---:|---:|---|")
        detail = []
        for s in r["sites"]:
            names = []
            for module, off in s["frames"]:
                got = syms.resolve(module, off, inline) if module else None
                names.append(got if got else [f"{module}+{off:#x}" if module else f"{off:#x}"])
            # Innermost first: the first named frame (inlined ones included) outside the allocator and std.
            words = [w for n in names for w in n]
            owner = next((w for w in words if not NOT_OWNER.match(w)), words[-1] if words else "?")
            out.append(f"| {s['rank']} | {s['mb']:.1f} | {s['count']} | {s['asked_mb']:.1f} | {s['biggest_kb']} | "
                       f"{owner.replace('|', '/')} |")
            detail.append(f"### Site {s['rank']} ({s['mb']:.1f} MB, stack {s['key']})\n")
            for i, n in enumerate(names):
                for k, word in enumerate(n):
                    detail.append(f"    {i:2}{'.' + str(k) if len(n) > 1 else '  '} {word}")
            detail.append("")
        out.append("")
        out.extend(detail)
    return "\n".join(out) + "\n"


def selftest(exe: str, pdb_dirs: list[str]) -> int:
    with open(exe, "rb") as f:
        head = f.read(4096)
    pe = struct.unpack_from("<I", head, 0x3C)[0]
    entry = struct.unpack_from("<I", head, pe + 24 + 16)[0]
    syms = Symbols([exe], pdb_dirs)
    module = os.path.basename(exe)
    ok = 0
    for off in [entry + 1, entry + 0x40, 0x1000 + 0x40, 0x1000 + 0x4000, 0x1000 + 0x40000]:
        got = syms.resolve(module, off, inline=True)
        print(f"{module}+{off:#x}: {got}")
        ok += bool(got and "(no symbol)" not in got[-1])
    print(f"selftest: {ok} of 5 addresses named")
    return 0 if ok >= 3 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--exe", action="append", default=[], help="a module of the build (victory.exe), PDB beside it")
    ap.add_argument("--pdb-dir", action="append", default=[])
    ap.add_argument("--report", default="last", help="last (default), all, or a report number n")
    ap.add_argument("--inline", action="store_true", help="also name inlined frames (dbghelp inline traces)")
    ap.add_argument("--out", help="write the markdown here instead of stdout")
    ap.add_argument("--selftest", metavar="EXE")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.selftest, a.pdb_dir)
    if not a.logs or not a.exe:
        ap.error("a log and --exe are needed")
    reports = parse(a.logs)
    if not reports:
        print("no 'heap sites:' report in the log (VICTORY_HEAP_SITES=1 and VICTORY_LOG with victory_gpu::heap_sites=info?)",
              file=sys.stderr)
        return 1
    text = render(reports, Symbols(a.exe, a.pdb_dir), a.report, a.inline)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{a.out}: {len(reports)} reports in the log")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
