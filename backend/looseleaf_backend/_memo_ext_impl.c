/*
 * _memo_ext_impl.c — C helpers for the semantic pickler
 *                    (docs/design/08-identity-and-the-pickler.md §3).
 *
 *   Projection          Per-session, worker-resident discovery tables:
 *                         pmap   id(obj) -> (owner_uid, memo_idx)
 *                         xmap   id(obj) -> xid
 *                         amap   xid     -> obj   (one strong ref per row)
 *                       plus the xid allocation counter. Maintained
 *                       incrementally by the Python SegmentRegistry; queried
 *                       in-place by FastPersistentId (no per-dump copy).
 *
 *   FastPersistentId    The C persistent_id bound to one Projection + the
 *                       dumping unit's uid/exclude set. Per object: known-
 *                       root -> RootRef; projection hit (owner not excluded)
 *                       -> get-or-create xid in C, write the row into the
 *                       manifest dict, anchor, emit ObjRef(xid); else the
 *                       parent (torch storage -> SID, skip tier).
 *
 *   batch_unpickler_memo_get  {memo_idx: obj} lookup on an unpickler memo
 *                       without copying it (restore anchors the objects
 *                       behind a unit's xid rows).
 *
 * Build:
 *   gcc -shared -fPIC -O2 -I$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))") \
 *       -o _memo_ext_impl.so _memo_ext_impl.c
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

/* ====================================================================== */
/* IntMap: open-addressing hash, uintptr_t key -> (int64 v0, int64 v1).    */
/* Generic (no ownership of values); callers that store PyObject* in v0    */
/* handle INCREF/DECREF themselves.                                        */
/* ====================================================================== */

typedef struct {
    uintptr_t key;
    int       state;   /* 0 empty, 1 used, 2 tombstone */
    int64_t   v0, v1;
} IMEntry;

typedef struct {
    IMEntry  *tab;
    size_t    mask;    /* size - 1 (size is a power of two) */
    size_t    used;    /* entries in state 1 */
    size_t    fill;    /* used + tombstones */
} IntMap;

static uint64_t
im_hash(uintptr_t key)
{
    uint64_t h = (uint64_t)key;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static int
im_init(IntMap *m, size_t cap)
{
    size_t sz = 8;
    while (sz < cap * 2) sz <<= 1;
    m->tab = (IMEntry *)PyMem_Calloc(sz, sizeof(IMEntry));
    if (!m->tab) return -1;
    m->mask = sz - 1;
    m->used = 0;
    m->fill = 0;
    return 0;
}

static void
im_free(IntMap *m)
{
    PyMem_Free(m->tab);
    m->tab = NULL;
    m->mask = 0;
    m->used = m->fill = 0;
}

/* Find the entry for key, or the slot where it would be inserted.
 * Returns the entry; *found set to 1 if it holds key (state 1). */
static IMEntry *
im_slot(IntMap *m, uintptr_t key, int *found)
{
    uint64_t h = im_hash(key);
    size_t idx = (size_t)h & m->mask;
    uint64_t perturb = h;
    IMEntry *first_tomb = NULL;
    for (;;) {
        IMEntry *e = &m->tab[idx];
        if (e->state == 0) {
            *found = 0;
            return first_tomb ? first_tomb : e;
        }
        if (e->state == 1 && e->key == key) {
            *found = 1;
            return e;
        }
        if (e->state == 2 && !first_tomb) first_tomb = e;
        idx = (idx * 5 + perturb + 1) & m->mask;
        perturb >>= 5;
    }
}

static int im_set(IntMap *m, uintptr_t key, int64_t v0, int64_t v1);

static int
im_grow(IntMap *m)
{
    IMEntry *old = m->tab;
    size_t old_size = m->mask + 1;
    size_t new_cap = m->used + 1;
    IntMap n;
    if (im_init(&n, new_cap < 8 ? 8 : new_cap) < 0) return -1;
    for (size_t i = 0; i < old_size; i++) {
        if (old[i].state == 1) {
            if (im_set(&n, old[i].key, old[i].v0, old[i].v1) < 0) {
                im_free(&n);
                return -1;
            }
        }
    }
    PyMem_Free(old);
    *m = n;
    return 0;
}

static int
im_set(IntMap *m, uintptr_t key, int64_t v0, int64_t v1)
{
    int found;
    IMEntry *e = im_slot(m, key, &found);
    if (found) {
        e->v0 = v0;
        e->v1 = v1;
        return 0;
    }
    /* inserting into an empty/tombstone slot */
    if (e->state == 0) {
        /* would consume a fresh slot; keep load factor < 2/3 */
        if ((m->fill + 1) * 3 >= (m->mask + 1) * 2) {
            if (im_grow(m) < 0) return -1;
            e = im_slot(m, key, &found);
        }
        if (e->state == 0) m->fill++;
    }
    e->key = key;
    e->state = 1;
    e->v0 = v0;
    e->v1 = v1;
    m->used++;
    return 0;
}

/* Returns 1 and fills *v0 and *v1 if key present, else 0. */
static int
im_get(IntMap *m, uintptr_t key, int64_t *v0, int64_t *v1)
{
    int found;
    IMEntry *e = im_slot(m, key, &found);
    if (found) {
        if (v0) *v0 = e->v0;
        if (v1) *v1 = e->v1;
        return 1;
    }
    return 0;
}

/* Delete key. Returns 1 if it was present (fills *v0 and *v1), else 0. */
static int
im_del(IntMap *m, uintptr_t key, int64_t *v0, int64_t *v1)
{
    int found;
    IMEntry *e = im_slot(m, key, &found);
    if (!found) return 0;
    if (v0) *v0 = e->v0;
    if (v1) *v1 = e->v1;
    e->state = 2;
    m->used--;
    return 1;
}

/* ====================================================================== */
/* Projection: the per-session discovery tables + xid allocator.           */
/* ====================================================================== */

typedef struct {
    PyObject_HEAD
    IntMap   pmap;        /* id(obj) -> (owner_uid, memo_idx) */
    IntMap   xmap;        /* id(obj) -> xid                   */
    IntMap   amap;        /* xid     -> (PyObject*)obj        */
    int64_t  alloc_next;  /* next xid to hand out this save   */
} ProjectionObject;

static PyTypeObject ProjectionType;

static int
Projection_traverse(ProjectionObject *self, visitproc visit, void *arg)
{
    IntMap *m = &self->amap;
    for (size_t i = 0; i <= m->mask; i++) {
        if (m->tab[i].state == 1) {
            PyObject *obj = (PyObject *)(uintptr_t)m->tab[i].v0;
            Py_VISIT(obj);
        }
    }
    return 0;
}

static int
Projection_clear(ProjectionObject *self)
{
    IntMap *m = &self->amap;
    if (m->tab) {
        for (size_t i = 0; i <= m->mask; i++) {
            if (m->tab[i].state == 1) {
                PyObject *obj = (PyObject *)(uintptr_t)m->tab[i].v0;
                m->tab[i].state = 2;
                Py_XDECREF(obj);
            }
        }
        m->used = 0;
    }
    return 0;
}

static void
Projection_dealloc(ProjectionObject *self)
{
    PyObject_GC_UnTrack(self);
    Projection_clear(self);
    im_free(&self->pmap);
    im_free(&self->xmap);
    im_free(&self->amap);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int
Projection_init(ProjectionObject *self, PyObject *args, PyObject *kwds)
{
    if (im_init(&self->pmap, 64) < 0) return -1;
    if (im_init(&self->xmap, 16) < 0) return -1;
    if (im_init(&self->amap, 16) < 0) return -1;
    self->alloc_next = 0;
    return 0;
}

/* ---- segment maintenance (called by the Python SegmentRegistry) ---- */

/* Iterate a segment dict {id(obj): (memo_idx, obj)} yielding (ptr, idx). */
#define SEG_FOREACH(seg, PTRVAR, IDXVAR, ...)                                \
    do {                                                                    \
        PyObject *_k, *_v;                                                  \
        Py_ssize_t _pos = 0;                                               \
        while (PyDict_Next((seg), &_pos, &_k, &_v)) {                       \
            uintptr_t PTRVAR = (uintptr_t)PyLong_AsVoidPtr(_k);            \
            if (PTRVAR == 0 && PyErr_Occurred()) return NULL;              \
            int64_t IDXVAR;                                                \
            if (PyTuple_Check(_v) && PyTuple_GET_SIZE(_v) >= 1) {          \
                IDXVAR = PyLong_AsLongLong(PyTuple_GET_ITEM(_v, 0));       \
                if (IDXVAR == -1 && PyErr_Occurred()) return NULL;         \
            } else {                                                       \
                IDXVAR = 0;                                                \
            }                                                              \
            __VA_ARGS__                                                    \
        }                                                                  \
    } while (0)

/* put_segment(uid, seg): pmap[ptr] = (uid, idx) for every entry (most-recent
 * generation wins — unconditional overwrite). */
static PyObject *
Projection_put_segment(ProjectionObject *self, PyObject *args)
{
    long long uid;
    PyObject *seg;
    if (!PyArg_ParseTuple(args, "LO!", &uid, &PyDict_Type, &seg)) return NULL;
    SEG_FOREACH(seg, ptr, idx, {
        if (im_set(&self->pmap, ptr, uid, idx) < 0) return NULL;
    });
    Py_RETURN_NONE;
}

/* del_segment(uid, seg): drop pmap[ptr] iff its owner is uid (an object
 * claimed by another unit is left alone). */
static PyObject *
Projection_del_segment(ProjectionObject *self, PyObject *args)
{
    long long uid;
    PyObject *seg;
    if (!PyArg_ParseTuple(args, "LO!", &uid, &PyDict_Type, &seg)) return NULL;
    SEG_FOREACH(seg, ptr, idx, {
        (void)idx;
        int64_t owner, oidx;
        if (im_get(&self->pmap, ptr, &owner, &oidx) && owner == uid) {
            im_del(&self->pmap, ptr, NULL, NULL);
        }
    });
    Py_RETURN_NONE;
}

/* del_segment_stale(uid, old, new): drop pmap[ptr] for objects in ``old``
 * but not ``new`` whose owner is still uid — the entries left behind when a
 * unit's fresh generation no longer holds an object. The new generation was
 * already put (stage/replace), so shared objects keep their fresh slot. */
static PyObject *
Projection_del_segment_stale(ProjectionObject *self, PyObject *args)
{
    long long uid;
    PyObject *old, *new;
    if (!PyArg_ParseTuple(args, "LO!O!", &uid, &PyDict_Type, &old,
                          &PyDict_Type, &new)) return NULL;
    PyObject *k, *v;
    Py_ssize_t pos = 0;
    while (PyDict_Next(old, &pos, &k, &v)) {
        if (PyDict_Contains(new, k)) continue;
        uintptr_t ptr = (uintptr_t)PyLong_AsVoidPtr(k);
        if (ptr == 0 && PyErr_Occurred()) return NULL;
        int64_t owner, oidx;
        if (im_get(&self->pmap, ptr, &owner, &oidx) && owner == uid)
            im_del(&self->pmap, ptr, NULL, NULL);
    }
    Py_RETURN_NONE;
}

/* del_segment_exact(uid, seg): drop pmap[ptr] iff it equals (uid, idx).
 * Used by unstage to revert a staged generation. */
static PyObject *
Projection_del_segment_exact(ProjectionObject *self, PyObject *args)
{
    long long uid;
    PyObject *seg;
    if (!PyArg_ParseTuple(args, "LO!", &uid, &PyDict_Type, &seg)) return NULL;
    SEG_FOREACH(seg, ptr, idx, {
        int64_t owner, oidx;
        if (im_get(&self->pmap, ptr, &owner, &oidx) && owner == uid && oidx == idx) {
            im_del(&self->pmap, ptr, NULL, NULL);
        }
    });
    Py_RETURN_NONE;
}

/* put_segment_absent(uid, seg): pmap[ptr] = (uid, idx) only where ptr is not
 * already present. Used by unstage to restore the previous live segment. */
static PyObject *
Projection_put_segment_absent(ProjectionObject *self, PyObject *args)
{
    long long uid;
    PyObject *seg;
    if (!PyArg_ParseTuple(args, "LO!", &uid, &PyDict_Type, &seg)) return NULL;
    SEG_FOREACH(seg, ptr, idx, {
        int64_t o, i;
        if (!im_get(&self->pmap, ptr, &o, &i)) {
            if (im_set(&self->pmap, ptr, uid, idx) < 0) return NULL;
        }
    });
    Py_RETURN_NONE;
}

static PyObject *
Projection_locate(ProjectionObject *self, PyObject *arg)
{
    uintptr_t ptr = (uintptr_t)PyLong_AsVoidPtr(arg);
    if (ptr == 0 && PyErr_Occurred()) return NULL;
    int64_t owner, idx;
    if (im_get(&self->pmap, ptr, &owner, &idx))
        return Py_BuildValue("(LL)", (long long)owner, (long long)idx);
    Py_RETURN_NONE;
}

/* pmap_pop(id) -> (owner, idx) or None, removing the entry. Used by escrow
 * to hide the departing object from its own dump so it inlines. */
static PyObject *
Projection_pmap_pop(ProjectionObject *self, PyObject *arg)
{
    uintptr_t ptr = (uintptr_t)PyLong_AsVoidPtr(arg);
    if (ptr == 0 && PyErr_Occurred()) return NULL;
    int64_t owner, idx;
    if (im_del(&self->pmap, ptr, &owner, &idx))
        return Py_BuildValue("(LL)", (long long)owner, (long long)idx);
    Py_RETURN_NONE;
}

/* pmap_set(id, owner, idx): restore a single projection entry. */
static PyObject *
Projection_pmap_set(ProjectionObject *self, PyObject *args)
{
    PyObject *idobj;
    long long owner, idx;
    if (!PyArg_ParseTuple(args, "OLL", &idobj, &owner, &idx)) return NULL;
    uintptr_t ptr = (uintptr_t)PyLong_AsVoidPtr(idobj);
    if (ptr == 0 && PyErr_Occurred()) return NULL;
    if (im_set(&self->pmap, ptr, owner, idx) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *
Projection_anchor(ProjectionObject *self, PyObject *args)
{
    long long xid;
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "LO", &xid, &obj)) return NULL;
    int64_t old;
    if (im_get(&self->amap, (uintptr_t)xid, &old, NULL)) {
        PyObject *prev = (PyObject *)(uintptr_t)old;
        if (prev == obj) { Py_RETURN_NONE; }
        Py_XDECREF(prev);
    }
    Py_INCREF(obj);
    if (im_set(&self->amap, (uintptr_t)xid, (int64_t)(uintptr_t)obj, 0) < 0) {
        Py_DECREF(obj);
        return NULL;
    }
    if (im_set(&self->xmap, (uintptr_t)obj, xid, 0) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *
Projection_release(ProjectionObject *self, PyObject *arg)
{
    long long xid = PyLong_AsLongLong(arg);
    if (xid == -1 && PyErr_Occurred()) return NULL;
    int64_t v;
    if (im_del(&self->amap, (uintptr_t)xid, &v, NULL)) {
        PyObject *obj = (PyObject *)(uintptr_t)v;
        int64_t cur;
        if (im_get(&self->xmap, (uintptr_t)obj, &cur, NULL) && cur == xid)
            im_del(&self->xmap, (uintptr_t)obj, NULL, NULL);
        Py_XDECREF(obj);
    }
    Py_RETURN_NONE;
}

static PyObject *
Projection_anchored(ProjectionObject *self, PyObject *arg)
{
    long long xid = PyLong_AsLongLong(arg);
    if (xid == -1 && PyErr_Occurred()) return NULL;
    int64_t v;
    if (im_get(&self->amap, (uintptr_t)xid, &v, NULL)) {
        PyObject *obj = (PyObject *)(uintptr_t)v;
        Py_INCREF(obj);
        return obj;
    }
    Py_RETURN_NONE;
}

static PyObject *
Projection_xid_of(ProjectionObject *self, PyObject *obj)
{
    int64_t xid;
    if (im_get(&self->xmap, (uintptr_t)obj, &xid, NULL)) {
        int64_t v;
        if (im_get(&self->amap, (uintptr_t)xid, &v, NULL)
            && (PyObject *)(uintptr_t)v == obj) {
            return PyLong_FromLongLong(xid);
        }
    }
    Py_RETURN_NONE;
}

static PyObject *
Projection_begin_save(ProjectionObject *self, PyObject *arg)
{
    long long n = PyLong_AsLongLong(arg);
    if (n == -1 && PyErr_Occurred()) return NULL;
    self->alloc_next = n;
    Py_RETURN_NONE;
}

static PyObject *
Projection_next_xid(ProjectionObject *self, PyObject *Py_UNUSED(x))
{
    return PyLong_FromLongLong(self->alloc_next);
}

static PyObject *
Projection_n_anchors(ProjectionObject *self, PyObject *Py_UNUSED(x))
{
    return PyLong_FromSsize_t((Py_ssize_t)self->amap.used);
}

static PyMethodDef Projection_methods[] = {
    {"put_segment", (PyCFunction)Projection_put_segment, METH_VARARGS,
     "put_segment(uid, seg): pmap[id]=(uid,idx) for every entry."},
    {"del_segment", (PyCFunction)Projection_del_segment, METH_VARARGS,
     "del_segment(uid, seg): drop pmap[id] where owner==uid."},
    {"del_segment_stale", (PyCFunction)Projection_del_segment_stale, METH_VARARGS,
     "del_segment_stale(uid, old, new): drop old-only pmap[id] where owner==uid."},
    {"del_segment_exact", (PyCFunction)Projection_del_segment_exact, METH_VARARGS,
     "del_segment_exact(uid, seg): drop pmap[id] where ==(uid,idx)."},
    {"put_segment_absent", (PyCFunction)Projection_put_segment_absent, METH_VARARGS,
     "put_segment_absent(uid, seg): set pmap[id]=(uid,idx) where absent."},
    {"locate", (PyCFunction)Projection_locate, METH_O,
     "locate(id) -> (owner_uid, memo_idx) or None."},
    {"pmap_pop", (PyCFunction)Projection_pmap_pop, METH_O,
     "pmap_pop(id) -> (owner, idx) or None, removing the entry."},
    {"pmap_set", (PyCFunction)Projection_pmap_set, METH_VARARGS,
     "pmap_set(id, owner, idx): restore a single projection entry."},
    {"anchor", (PyCFunction)Projection_anchor, METH_VARARGS,
     "anchor(xid, obj): amap[xid]=obj, xmap[id(obj)]=xid."},
    {"release", (PyCFunction)Projection_release, METH_O,
     "release(xid): drop the anchor + its xmap entry."},
    {"anchored", (PyCFunction)Projection_anchored, METH_O,
     "anchored(xid) -> obj or None."},
    {"xid_of", (PyCFunction)Projection_xid_of, METH_O,
     "xid_of(obj) -> xid or None (confirmed against the anchor)."},
    {"begin_save", (PyCFunction)Projection_begin_save, METH_O,
     "begin_save(next_xid): seed the allocation counter."},
    {"next_xid", (PyCFunction)Projection_next_xid, METH_NOARGS,
     "next_xid() -> the counter after this save."},
    {"n_anchors", (PyCFunction)Projection_n_anchors, METH_NOARGS,
     "n_anchors() -> number of live xid rows anchored here."},
    {NULL}
};

static PyTypeObject ProjectionType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_memo_ext_impl.Projection",
    .tp_basicsize = sizeof(ProjectionObject),
    .tp_dealloc = (destructor)Projection_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "Per-session discovery tables (pmap/xmap/amap) + xid allocator.",
    .tp_traverse = (traverseproc)Projection_traverse,
    .tp_clear = (inquiry)Projection_clear,
    .tp_methods = Projection_methods,
    .tp_init = (initproc)Projection_init,
    .tp_new = PyType_GenericNew,
};

/* ====================================================================== */
/* FastPersistentId: the per-dump C persistent_id.                         */
/* ====================================================================== */

#define MAX_SKIP_TYPES 16
#define MAX_DELEGATE_TYPES 8

typedef struct {
    int         action;   /* 1=root_ref, 2=objref */
    PyObject   *data;     /* root_ref: borrowed (unit_id, name); objref: NULL */
    Py_ssize_t  xid;      /* objref: the xid */
    void       *obj_ptr;  /* raw pointer = id(obj) */
} PidHit;

typedef struct {
    PyObject_HEAD
    ProjectionObject *proj;        /* borrowed-owned: the session's tables */
    long long         uid;         /* the unit being dumped */
    long long        *exclude;     /* dynamically sized — silently capping
                                      this array once truncated wide saves'
                                      exclusion sets (review 16·D6) */
    int               n_exclude;
    /* known_roots: raw-pointer table -> index into kr_tuples */
    IntMap            kr;
    PyObject         *kr_tuples;   /* list of (unit_id, name) tuples */
    PyObject         *rows;        /* manifest.xids dict (owned) */
    PyTypeObject     *skip_types[MAX_SKIP_TYPES];
    int               n_skip_types;
    PyTypeObject     *delegate_types[MAX_DELEGATE_TYPES];
    int               n_delegate_types;
    PyObject         *delegate_callback;
    PyObject         *no_xid_types;
    PyObject         *tag_root_ref;
    PyObject         *tag_objref;
    PyObject         *tag_skip;
    PidHit           *hits;
    int               n_hits;
    int               hits_capacity;
} FastPersistentIdObject;

static int
FastPersistentId_traverse(FastPersistentIdObject *self, visitproc visit, void *arg)
{
    Py_VISIT(self->proj);
    Py_VISIT(self->kr_tuples);
    Py_VISIT(self->rows);
    Py_VISIT(self->delegate_callback);
    Py_VISIT(self->no_xid_types);
    Py_VISIT(self->tag_root_ref);
    Py_VISIT(self->tag_objref);
    Py_VISIT(self->tag_skip);
    return 0;
}

static int
FastPersistentId_clear(FastPersistentIdObject *self)
{
    Py_CLEAR(self->proj);
    Py_CLEAR(self->kr_tuples);
    Py_CLEAR(self->rows);
    Py_CLEAR(self->delegate_callback);
    Py_CLEAR(self->no_xid_types);
    Py_CLEAR(self->tag_root_ref);
    Py_CLEAR(self->tag_objref);
    Py_CLEAR(self->tag_skip);
    return 0;
}

static void
FastPersistentId_dealloc(FastPersistentIdObject *self)
{
    PyObject_GC_UnTrack(self);
    im_free(&self->kr);
    PyMem_Free(self->exclude);
    PyMem_Free(self->hits);
    FastPersistentId_clear(self);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

/* __init__(known_roots, projection, uid, exclude_uids, skip_types,
 *          delegate_types, delegate_callback, no_xid_types, rows) */
static int
FastPersistentId_init(FastPersistentIdObject *self, PyObject *args, PyObject *kwargs)
{
    PyObject *kr = NULL, *proj = NULL, *excl = NULL, *ut = NULL;
    PyObject *dt = NULL, *cb = NULL, *nxt = NULL, *rows = NULL;
    long long uid = 0;
    if (!PyArg_ParseTuple(args, "OOLOO|OOOO",
                          &kr, &proj, &uid, &excl, &ut, &dt, &cb, &nxt, &rows))
        return -1;

    if (im_init(&self->kr, 16) < 0) return -1;
    self->kr_tuples = PyList_New(0);
    if (!self->kr_tuples) return -1;
    if (kr && kr != Py_None) {
        PyObject *k, *v;
        Py_ssize_t pos = 0;
        while (PyDict_Next(kr, &pos, &k, &v)) {
            void *ptr = PyLong_AsVoidPtr(k);
            if (ptr == NULL && PyErr_Occurred()) return -1;
            Py_ssize_t idx = PyList_GET_SIZE(self->kr_tuples);
            if (PyList_Append(self->kr_tuples, v) < 0) return -1;
            if (im_set(&self->kr, (uintptr_t)ptr, (int64_t)idx, 0) < 0) return -1;
        }
    }

    if (proj && proj != Py_None) {
        if (!PyObject_TypeCheck(proj, &ProjectionType)) {
            PyErr_SetString(PyExc_TypeError, "projection must be a Projection");
            return -1;
        }
        Py_INCREF(proj);
        self->proj = (ProjectionObject *)proj;
    } else {
        self->proj = NULL;
    }
    self->uid = uid;

    self->exclude = NULL;
    self->n_exclude = 0;
    if (excl && excl != Py_None) {
        Py_ssize_t cap = PyObject_Length(excl);
        if (cap < 0) return -1;
        if (cap < 1) cap = 1;
        self->exclude = (long long *)PyMem_Malloc((size_t)cap * sizeof(long long));
        if (!self->exclude) { PyErr_NoMemory(); return -1; }
        PyObject *it = PyObject_GetIter(excl);
        if (!it) return -1;
        PyObject *item;
        while ((item = PyIter_Next(it))) {
            if (self->n_exclude == cap) {
                /* iterable yielded more than len() promised — grow */
                cap *= 2;
                long long *grown = (long long *)PyMem_Realloc(
                    self->exclude, (size_t)cap * sizeof(long long));
                if (!grown) { Py_DECREF(item); Py_DECREF(it); PyErr_NoMemory(); return -1; }
                self->exclude = grown;
            }
            long long x = PyLong_AsLongLong(item);
            if (x == -1 && PyErr_Occurred()) { Py_DECREF(item); Py_DECREF(it); return -1; }
            self->exclude[self->n_exclude++] = x;
            Py_DECREF(item);
        }
        Py_DECREF(it);
        if (PyErr_Occurred()) return -1;
    }

    self->n_skip_types = 0;
    if (ut && PyTuple_Check(ut)) {
        Py_ssize_t n = PyTuple_GET_SIZE(ut);
        if (n > MAX_SKIP_TYPES) n = MAX_SKIP_TYPES;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *t = PyTuple_GET_ITEM(ut, i);
            if (PyType_Check(t)) self->skip_types[self->n_skip_types++] = (PyTypeObject *)t;
        }
    }
    self->n_delegate_types = 0;
    if (dt && PyTuple_Check(dt)) {
        Py_ssize_t n = PyTuple_GET_SIZE(dt);
        if (n > MAX_DELEGATE_TYPES) n = MAX_DELEGATE_TYPES;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *t = PyTuple_GET_ITEM(dt, i);
            if (PyType_Check(t)) self->delegate_types[self->n_delegate_types++] = (PyTypeObject *)t;
        }
    }
    if (cb && cb != Py_None) { Py_INCREF(cb); self->delegate_callback = cb; }
    else self->delegate_callback = NULL;
    if (nxt && nxt != Py_None) { Py_INCREF(nxt); self->no_xid_types = nxt; }
    else self->no_xid_types = NULL;
    if (rows && rows != Py_None) { Py_INCREF(rows); self->rows = rows; }
    else self->rows = NULL;

    self->hits_capacity = 256;
    self->hits = (PidHit *)PyMem_Malloc((size_t)self->hits_capacity * sizeof(PidHit));
    if (!self->hits) { PyErr_NoMemory(); return -1; }
    self->n_hits = 0;

    self->tag_root_ref = PyUnicode_InternFromString("root_ref");
    self->tag_objref = PyUnicode_InternFromString("objref");
    self->tag_skip = PyUnicode_InternFromString("skip");
    return 0;
}

static int
push_hit(FastPersistentIdObject *self, int action, PyObject *data, Py_ssize_t xid, void *obj)
{
    if (self->n_hits == self->hits_capacity) {
        int cap = self->hits_capacity * 2;
        PidHit *grown = (PidHit *)PyMem_Realloc(self->hits, (size_t)cap * sizeof(PidHit));
        if (!grown) { PyErr_NoMemory(); return -1; }
        self->hits = grown;
        self->hits_capacity = cap;
    }
    PidHit *h = &self->hits[self->n_hits++];
    h->action = action;
    h->data = data;
    h->xid = xid;
    h->obj_ptr = obj;
    return 0;
}

static int
fpid_excluded(FastPersistentIdObject *self, long long owner)
{
    for (int i = 0; i < self->n_exclude; i++)
        if (self->exclude[i] == owner) return 1;
    return 0;
}

static PyObject *
FastPersistentId_call(FastPersistentIdObject *self, PyObject *args, PyObject *kwargs)
{
    if (PyTuple_GET_SIZE(args) != 1) {
        PyErr_SetString(PyExc_TypeError,
                        "FastPersistentId expects exactly one argument");
        return NULL;
    }
    PyObject *obj = PyTuple_GET_ITEM(args, 0);
    uintptr_t ptr = (uintptr_t)obj;

    /* 1. known roots */
    int64_t kridx, _u;
    if (im_get(&self->kr, ptr, &kridx, &_u)) {
        PyObject *tup = PyList_GET_ITEM(self->kr_tuples, (Py_ssize_t)kridx);
        if (push_hit(self, 1, tup, -1, (void *)ptr) < 0) return NULL;
        return PyTuple_Pack(3, self->tag_root_ref,
                            PyTuple_GET_ITEM(tup, 0), PyTuple_GET_ITEM(tup, 1));
    }

    /* 2. projection */
    if (self->proj) {
        ProjectionObject *P = self->proj;
        int64_t owner, idx;
        if (im_get(&P->pmap, ptr, &owner, &idx)) {
            if (fpid_excluded(self, owner)) goto parent;  /* my own / pending sibling */
            int64_t xid;
            if (im_get(&P->xmap, ptr, &xid, NULL)) {
                if (push_hit(self, 2, NULL, (Py_ssize_t)xid, (void *)ptr) < 0) return NULL;
                return Py_BuildValue("(On)", self->tag_objref, (Py_ssize_t)xid);
            }
            /* first share of this object: get-or-create its xid */
            if (self->no_xid_types) {
                int r = PyObject_IsInstance(obj, self->no_xid_types);
                if (r < 0) return NULL;
                if (r > 0) goto parent;   /* copy == ref */
            }
            int64_t new_xid = P->alloc_next++;
            if (self->rows) {
                PyObject *k = PyLong_FromLongLong(new_xid);
                PyObject *v = Py_BuildValue("(LLi)", owner, idx, 0);
                if (!k || !v) { Py_XDECREF(k); Py_XDECREF(v); return NULL; }
                int rc = PyDict_SetItem(self->rows, k, v);
                Py_DECREF(k); Py_DECREF(v);
                if (rc < 0) return NULL;
            }
            Py_INCREF(obj);
            if (im_set(&P->amap, (uintptr_t)new_xid, (int64_t)(uintptr_t)obj, 0) < 0) {
                Py_DECREF(obj); return NULL;
            }
            if (im_set(&P->xmap, ptr, new_xid, 0) < 0) return NULL;
            if (push_hit(self, 2, NULL, (Py_ssize_t)new_xid, (void *)ptr) < 0) return NULL;
            return Py_BuildValue("(On)", self->tag_objref, (Py_ssize_t)new_xid);
        }
    }

parent:;
    PyTypeObject *tp = Py_TYPE(obj);
    for (int i = 0; i < self->n_skip_types; i++) {
        if (tp == self->skip_types[i]) {
            PyObject *qn = PyObject_GetAttrString((PyObject *)tp, "__qualname__");
            if (!qn) { PyErr_Clear(); qn = PyUnicode_FromString("?"); }
            PyObject *result = PyTuple_Pack(2, self->tag_skip, qn);
            Py_DECREF(qn);
            return result;
        }
    }
    for (int i = 0; i < self->n_delegate_types; i++) {
        if (tp == self->delegate_types[i]) {
            if (self->delegate_callback)
                return PyObject_CallOneArg(self->delegate_callback, obj);
            Py_RETURN_NONE;
        }
    }
    Py_RETURN_NONE;
}

static PyObject *
FastPersistentId_get_hits(FastPersistentIdObject *self, PyObject *Py_UNUSED(ignored))
{
    PyObject *result = PyList_New(self->n_hits);
    if (!result) return NULL;
    for (int i = 0; i < self->n_hits; i++) {
        PidHit *h = &self->hits[i];
        PyObject *entry;
        if (h->action == 1)
            entry = Py_BuildValue("(iOn)", 1, h->data, (Py_ssize_t)h->obj_ptr);
        else
            entry = Py_BuildValue("(inn)", 2, h->xid, (Py_ssize_t)h->obj_ptr);
        if (!entry) { Py_DECREF(result); return NULL; }
        PyList_SET_ITEM(result, i, entry);
    }
    return result;
}

static PyMethodDef FastPersistentId_methods[] = {
    {"get_hits", (PyCFunction)FastPersistentId_get_hits, METH_NOARGS,
     "Return list of (action, data_or_xid, obj_id) for root_ref/objref hits."},
    {NULL}
};

static PyTypeObject FastPersistentIdType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_memo_ext_impl.FastPersistentId",
    .tp_basicsize = sizeof(FastPersistentIdObject),
    .tp_dealloc = (destructor)FastPersistentId_dealloc,
    .tp_call = (ternaryfunc)FastPersistentId_call,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_doc = "C persistent_id bound to a Projection + the dumping unit.",
    .tp_traverse = (traverseproc)FastPersistentId_traverse,
    .tp_clear = (inquiry)FastPersistentId_clear,
    .tp_methods = FastPersistentId_methods,
    .tp_init = (initproc)FastPersistentId_init,
    .tp_new = PyType_GenericNew,
};

/* ====================================================================== */
/* Unpickler memo direct access (restore anchors xid rows without a copy). */
/* ====================================================================== */

#define UP_PROXY_UNPICKLER_OFF  (2 * sizeof(void *))
#define UP_MEMO_OFF             (2 * sizeof(void *) + sizeof(void *))
#define UP_MEMO_SIZE_OFF        (UP_MEMO_OFF + sizeof(void *))

static int _up_offsets_ok = 0;  /* 0=untested, 1=valid, -1=invalid */

static int
_validate_unpickler_offsets(PyObject *proxy)
{
    char *proxy_raw = (char *)proxy;
    PyObject *unpickler = *(PyObject **)(proxy_raw + UP_PROXY_UNPICKLER_OFF);
    if (!unpickler) return 0;

    char *up_raw = (char *)unpickler;
    PyObject **memo = *(PyObject ***)(up_raw + UP_MEMO_OFF);
    Py_ssize_t memo_size = *(Py_ssize_t *)(up_raw + UP_MEMO_SIZE_OFF);
    if (!memo || memo_size <= 0) return 0;

    PyObject *memo_dict = PyObject_CallMethod(proxy, "copy", NULL);
    if (!memo_dict) { PyErr_Clear(); return 0; }

    PyObject *key, *value;
    Py_ssize_t pos = 0;
    int valid = 1;
    while (PyDict_Next(memo_dict, &pos, &key, &value)) {
        Py_ssize_t idx = PyLong_AsSsize_t(key);
        if (idx < 0 || idx >= memo_size || memo[idx] != value) { valid = 0; break; }
    }
    Py_DECREF(memo_dict);
    return valid;
}

/* batch_unpickler_memo_get(proxy, idx_list) -> {int: obj} */
static PyObject *
batch_unpickler_memo_get(PyObject *self, PyObject *args)
{
    PyObject *proxy, *idx_list;
    if (!PyArg_ParseTuple(args, "OO", &proxy, &idx_list)) return NULL;

    if (_up_offsets_ok == 0)
        _up_offsets_ok = _validate_unpickler_offsets(proxy) ? 1 : -1;

    if (_up_offsets_ok == 1) {
        char *proxy_raw = (char *)proxy;
        PyObject *unpickler = *(PyObject **)(proxy_raw + UP_PROXY_UNPICKLER_OFF);
        char *up_raw = (char *)unpickler;
        PyObject **memo = *(PyObject ***)(up_raw + UP_MEMO_OFF);
        Py_ssize_t memo_size = *(Py_ssize_t *)(up_raw + UP_MEMO_SIZE_OFF);

        PyObject *fast = PySequence_Fast(idx_list, "idx_list must be iterable");
        if (!fast) return NULL;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        PyObject *result = PyDict_New();
        if (!result) { Py_DECREF(fast); return NULL; }
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *idx_obj = PySequence_Fast_GET_ITEM(fast, i);
            Py_ssize_t idx = PyLong_AsSsize_t(idx_obj);
            if (idx >= 0 && idx < memo_size) {
                PyObject *obj = memo[idx];
                if (obj) { Py_INCREF(obj); PyDict_SetItem(result, idx_obj, obj); Py_DECREF(obj); }
            }
        }
        Py_DECREF(fast);
        return result;
    }

    PyObject *memo_dict = PyObject_CallMethod(proxy, "copy", NULL);
    if (!memo_dict) return NULL;
    PyObject *fast = PySequence_Fast(idx_list, "idx_list must be iterable");
    if (!fast) { Py_DECREF(memo_dict); return NULL; }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    PyObject *result = PyDict_New();
    if (!result) { Py_DECREF(fast); Py_DECREF(memo_dict); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *idx_obj = PySequence_Fast_GET_ITEM(fast, i);
        PyObject *obj = PyDict_GetItem(memo_dict, idx_obj);
        if (obj) { Py_INCREF(obj); PyDict_SetItem(result, idx_obj, obj); Py_DECREF(obj); }
    }
    Py_DECREF(fast);
    Py_DECREF(memo_dict);
    return result;
}

/* ---- Module definition ---- */
static PyMethodDef MemoExtMethods[] = {
    {"batch_unpickler_memo_get", batch_unpickler_memo_get, METH_VARARGS,
     "Batch lookup memo_idx -> obj in unpickler memo."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef memo_ext_module = {
    PyModuleDef_HEAD_INIT,
    "_memo_ext_impl",
    "C helpers for the semantic pickler (Projection, FastPersistentId, memo lookup).",
    -1,
    MemoExtMethods
};

PyMODINIT_FUNC
PyInit__memo_ext_impl(void)
{
    if (PyType_Ready(&ProjectionType) < 0) return NULL;
    if (PyType_Ready(&FastPersistentIdType) < 0) return NULL;

    PyObject *m = PyModule_Create(&memo_ext_module);
    if (m == NULL) return NULL;

    Py_INCREF(&ProjectionType);
    if (PyModule_AddObject(m, "Projection", (PyObject *)&ProjectionType) < 0) {
        Py_DECREF(&ProjectionType); Py_DECREF(m); return NULL;
    }
    Py_INCREF(&FastPersistentIdType);
    if (PyModule_AddObject(m, "FastPersistentId", (PyObject *)&FastPersistentIdType) < 0) {
        Py_DECREF(&FastPersistentIdType); Py_DECREF(m); return NULL;
    }
    return m;
}
