"""Disposable, memory limited PDF reader. Only JSON crosses back to the bot."""
import json
import logging
import os
import sys

MEMORY = 256 * 1024 * 1024
PAGES = 32
CHARS = 40000


def limit_memory():
    if os.name != "nt":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
        return
    import ctypes as c
    from ctypes import wintypes as w

    class Basic(c.Structure):
        _fields_ = [
            ("times", c.c_longlong * 2), ("flags", w.DWORD),
            ("min", c.c_size_t), ("max", c.c_size_t), ("active", w.DWORD),
            ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD),
        ]

    class Extended(c.Structure):
        _fields_ = [
            ("basic", Basic), ("io", c.c_ulonglong * 6),
            ("process_memory", c.c_size_t), ("remaining", c.c_size_t * 3),
        ]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    job = w.HANDLE(kernel.CreateJobObjectW(None, None))
    limits = Extended()
    limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.process_memory = MEMORY
    if not job or not kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
        raise c.WinError(c.get_last_error())
    if not kernel.AssignProcessToJobObject(job, w.HANDLE(-1)):
        raise c.WinError(c.get_last_error())


def main():
    limit_memory()
    logging.disable(logging.CRITICAL)
    from io import BytesIO
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(sys.stdin.buffer.read()), strict=False)
    remaining = CHARS
    pages = []
    partial = len(reader.pages) > PAGES
    for index in range(min(len(reader.pages), PAGES)):
        text = (reader.pages[index].extract_text() or "").strip()
        pages.append(text[:remaining])
        remaining -= len(text)
        if remaining <= 0:
            partial = True
            break
    title = str((reader.metadata or {}).get("/Title") or "")[:500]
    print(json.dumps([title, pages, partial]))


if __name__ == "__main__":
    main()
