# Build libdlmalloc.so for the ARENA_POOL allocator.
#
# Doug Lea's malloc.c is vendored in this directory (public-domain single
# file, fetched from ftp://gee.cs.oswego.edu/pub/misc/malloc.c).
#
# Flags (see ARENA_POOL_DESIGN.md Appendix B for rationale):
#   ONLY_MSPACES=1     compile only the mspace_* API; no global dlmalloc
#   USE_LOCKS=1        per-mspace internal locking (we drive it from a
#                      single Ray actor process, but the lock is cheap)
#   USE_DL_PREFIX=1    name with `dl` prefix to avoid clashing with libc
#   HAVE_MMAP=0        return NULL when the mspace is full instead of
#                      escalating to system mmap (load-bearing for our
#                      cross-process offset-based addressing scheme)
#   HAVE_MORECORE=0    same, for sbrk
#
# `make` produces libdlmalloc.so in this directory. The .so is committed
# to the repo (precedent: looseleaf_backend/_memo_ext_impl.so).

CFLAGS = -O2 -fPIC -shared \
         -DONLY_MSPACES=1 \
         -DUSE_LOCKS=1 \
         -DUSE_DL_PREFIX=1 \
         -DHAVE_MMAP=0 \
         -DHAVE_MORECORE=0

libdlmalloc.so: malloc.c
	gcc $(CFLAGS) malloc.c -o libdlmalloc.so

.PHONY: clean
clean:
	rm -f libdlmalloc.so

.PHONY: verify
verify: libdlmalloc.so
	@nm -D --defined-only libdlmalloc.so | grep -qE '^[0-9a-f]+ T create_mspace_with_base$$' \
	    && echo "OK: create_mspace_with_base exported" \
	    || (echo "FAIL: create_mspace_with_base missing"; exit 1)
	@nm -D --defined-only libdlmalloc.so | grep -qE '^[0-9a-f]+ T mspace_malloc$$' \
	    && echo "OK: mspace_malloc exported" \
	    || (echo "FAIL: mspace_malloc missing"; exit 1)
	@nm -D --defined-only libdlmalloc.so | grep -qE '^[0-9a-f]+ T mspace_free$$' \
	    && echo "OK: mspace_free exported" \
	    || (echo "FAIL: mspace_free missing"; exit 1)
