# libdlmalloc.so — vendored Doug Lea malloc

This directory holds Doug Lea's `malloc.c` (public domain, single file)
and the `libdlmalloc.so` we link from `_dlmalloc.py`. It backs the
mspace-based byte-level sub-allocator described in
`docs/design/ARENA_POOL_DESIGN.md`.

## Files

- `malloc.c` — vendored as-is from
  `ftp://gee.cs.oswego.edu/pub/misc/malloc.c` (Doug Lea, 2023). Public
  domain, no modification.
- `Makefile` — rebuild rule. `make` produces `libdlmalloc.so` in this
  directory; `make verify` checks the required symbols are exported.
- `libdlmalloc.so` — compiled artifact, committed to the repo so
  installs do not need a build toolchain (precedent:
  `looseleaf_backend/_memo_ext_impl.so`).

## Rebuilding

```
cd looseleaf_backend/arena_pool/_lib
make clean && make verify
```

Use a glibc-based Linux box; the binary is not portable across libcs.
