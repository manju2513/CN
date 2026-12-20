"""Stream a pickled list of DataFrames one run at a time with a restricted unpickler.

Uses the pure-Python unpickler so each top-level list item can be handed to a callback and
dropped (with its memo entries) instead of holding the whole 7.8 GB list in memory.
"""
import pickle, importlib, sys
import numpy as np, pandas as pd
from pickle import _Unpickler
BASE_ALLOWED = {
    ("builtins", "slice"), ("collections", "Counter"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("pandas._libs.internals", "_unpickle_block"), ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"), ("pandas.core.internals.managers", "BlockManager"),
}
class Stop(Exception):
    pass
class StreamUnpickler(_Unpickler):
    def __init__(self, f, callback, allowed=BASE_ALLOWED):
        super().__init__(f)
        self.callback = callback; self.allowed = allowed; self.top = None; self.n = 0
        self.dispatch = dict(_Unpickler.dispatch)
        self.dispatch[pickle.EMPTY_LIST[0]] = StreamUnpickler.load_empty_list
        self.dispatch[pickle.APPEND[0]] = StreamUnpickler.load_append
        self.dispatch[pickle.APPENDS[0]] = StreamUnpickler.load_appends
    def find_class(self, module, name):
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        if module.startswith("numpy.core."):
            module = module.replace("numpy.core.", "numpy._core.", 1)
        return getattr(importlib.import_module(module), name)
    def persistent_load(self, pid):
        raise pickle.UnpicklingError("persistent ids not allowed")
    def load_empty_list(self):
        lst = []
        if self.top is None:
            self.top = lst
        self.append(lst)
    def _emit(self, item):
        self.callback(self.n, item); self.n += 1
        # Drop memo references to this run's big objects so memory stays flat. Small arrays
        # and Index objects are kept because later runs may reference them (shared memo).
        def droppable(v):
            if isinstance(v, pd.DataFrame) or type(v).__name__ in ("BlockManager",):
                return True
            return isinstance(v, np.ndarray) and v.nbytes > (1 << 16)
        for k in [k for k, v in self.memo.items() if droppable(v)]:
            del self.memo[k]
    def load_append(self):
        value = self.stack.pop(); lst = self.stack[-1]
        if lst is self.top: self._emit(value)
        else: lst.append(value)
    def load_appends(self):
        items = self.pop_mark(); lst = self.stack[-1]
        if lst is self.top:
            for it in items: self._emit(it)
        else: lst.extend(items)

def stream(path, callback):
    with open(path, "rb", buffering=1 << 22) as f:
        u = StreamUnpickler(f, callback)

        try:
            u.load()
        except Stop:
            pass
    return u.n
