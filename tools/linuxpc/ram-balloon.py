"""Hold N MiB of locked anonymous memory until killed: takes RAM away from the page cache for a test.
python3 ram-balloon.py MIB   (needs a memlock limit of at least MIB)"""
import ctypes, mmap, signal, sys, time
mib = int(sys.argv[1])
n = mib << 20
m = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
for i in range(0, n, 4096):
    m[i] = 1
libc = ctypes.CDLL(None, use_errno=True)
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
buf = ctypes.c_char.from_buffer(m)
if libc.mlock(ctypes.addressof(buf), n) != 0:
    sys.exit(f"mlock failed: errno {ctypes.get_errno()}")
print(f"holding {mib} MiB locked", flush=True)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
while True:
    time.sleep(3600)
