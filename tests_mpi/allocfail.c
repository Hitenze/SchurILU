/* NumPy allocations of at least `threshold` bytes, of which the limit-th fails. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_22_API_VERSION
#define NPY_TARGET_VERSION NPY_1_22_API_VERSION
#include <numpy/arrayobject.h>
#include <stdlib.h>

static size_t threshold = (size_t)-1;
static long count, limit;

static int hit(size_t n) { return n >= threshold && ++count == limit; }
static void *get(void *ctx, size_t n) { return hit(n) ? NULL : malloc(n ? n : 1); }
static void *zeros(void *ctx, size_t k, size_t n) {
    return hit(k * n) ? NULL : calloc(k ? k : 1, n ? n : 1);
}
static void *resize(void *ctx, void *p, size_t n) { return hit(n) ? NULL : realloc(p, n ? n : 1); }
static void release(void *ctx, void *p, size_t n) { free(p); }

static PyDataMem_Handler handler = {"allocfail", 1, {NULL, get, zeros, resize, release}};

static PyObject *arm(PyObject *self, PyObject *args) {
    Py_ssize_t bytes;
    if (!PyArg_ParseTuple(args, "nl", &bytes, &limit)) return NULL;
    threshold = (size_t)bytes;
    count = 0;
    Py_RETURN_NONE;
}

static PyObject *disarm(PyObject *self, PyObject *args) {
    threshold = (size_t)-1;
    return PyLong_FromLong(count);
}

static PyMethodDef methods[] = {{"arm", arm, METH_VARARGS, ""}, {"disarm", disarm, METH_NOARGS, ""}, {0}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "allocfail", 0, -1, methods};

PyMODINIT_FUNC PyInit_allocfail(void) {
    import_array();
    PyObject *capsule = PyCapsule_New(&handler, "mem_handler", NULL);
    PyObject *old = PyDataMem_SetHandler(capsule);
    Py_XDECREF(old);
    Py_XDECREF(capsule);
    return old ? PyModule_Create(&module) : NULL;
}
