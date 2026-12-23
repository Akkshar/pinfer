"""Bytes of a file that are in the page cache (whole pages), as `fincore` would
print them: the Pi has no `fincore`, and nothing may be installed there.

    python3 m9-cached.py <file>
"""

import ctypes
import mmap
import os
import sys

fd = os.open(sys.argv[1], os.O_RDONLY)
size = os.fstat(fd).st_size
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
pages = ctypes.create_string_buffer((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE)
if addr in (None, ctypes.c_void_p(-1).value) or libc.mincore(addr, size, pages):
    sys.exit("mmap or mincore failed")
print(sum(p & 1 for p in pages.raw[: (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE]) * mmap.PAGESIZE)
