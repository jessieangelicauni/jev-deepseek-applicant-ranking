import contextvars

import pytest

from parallel import pmap

_var = contextvars.ContextVar("v", default="none")


def test_order_preserved():
    assert pmap(lambda x: x * 2, range(20), workers=4) == [x * 2 for x in range(20)]


def test_sequential_when_one_worker():
    assert pmap(lambda x: x + 1, [1, 2, 3], workers=1) == [2, 3, 4]


def test_context_is_propagated_to_workers():
    _var.set("parent")
    assert pmap(lambda _: _var.get(), range(6), workers=3) == ["parent"] * 6


def test_exception_propagates():
    def boom(x):
        if x == 3:
            raise ValueError("x")
        return x

    with pytest.raises(ValueError):
        pmap(boom, range(6), workers=3)
