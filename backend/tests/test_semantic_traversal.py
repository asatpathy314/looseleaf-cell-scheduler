# Copyright 2026 The LooseLeaf Authors. Apache-2.0 licensed; see LICENSE.
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
import torch.nn as nn

from looseleaf_backend.semantic_traversal import (
    semantic_children,
    semantic_traverse,
)


class TestSemanticChildren:
    def test_dict(self) -> None:
        data = {"a": 1, "b": [2, 3]}
        children = semantic_children(data)
        assert "a" in children
        assert "b" in children
        assert 1 in children
        assert [2, 3] in children

    def test_list_tuple_set(self) -> None:
        assert semantic_children([1, 2, 3]) == [1, 2, 3]
        assert semantic_children((1, 2)) == [1, 2]
        assert set(semantic_children({1, 2})) == {1, 2}

    def test_tensor_is_leaf(self) -> None:
        assert semantic_children(torch.randn(3, 3)) == []

    def test_ndarray_no_base(self) -> None:
        assert semantic_children(np.array([1, 2, 3])) == []

    def test_ndarray_with_base(self) -> None:
        base = np.array([1, 2, 3, 4])
        view = base[1:3]
        children = semantic_children(view)
        assert len(children) == 1
        assert children[0] is base

    def test_module_dict(self) -> None:
        assert semantic_children(nn.Linear(4, 2))

    @pytest.mark.parametrize("obj", [42, 3.14, "hello", b"bytes", True, None])
    def test_scalars_are_leaf(self, obj: object) -> None:
        assert semantic_children(obj) == []

    def test_function_is_leaf(self) -> None:
        def func(x: int) -> int:
            return x

        assert semantic_children(func) == []


class TestSemanticTraverse:
    def test_basic_dict_traversal(self) -> None:
        inner = {"x": 1}
        outer = {"inner": inner}
        result = semantic_traverse([outer])
        assert id(outer) in result.visited_ids
        assert id(inner) in result.visited_ids

    def test_stop_at_ids(self) -> None:
        inner = {"x": torch.randn(3)}
        outer = {"inner": inner}
        result = semantic_traverse([outer], stop_at_ids={id(inner)})
        assert id(outer) in result.visited_ids
        assert id(inner) not in result.visited_ids
        assert id(inner) in result.boundary_hits

    def test_cycle_handling(self) -> None:
        a: dict[str, object] = {}
        b: dict[str, object] = {"a": a}
        a["b"] = b
        result = semantic_traverse([a])
        assert id(a) in result.visited_ids
        assert id(b) in result.visited_ids

    def test_tensor_sid_collection(self) -> None:
        tensor = torch.randn(
            10,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        storage = tensor.untyped_storage()
        device_idx = storage.device.index if storage.device.type == "cuda" else -1
        if device_idx is None:
            device_idx = 0
        sid_lookup = {(storage.data_ptr(), device_idx): 42}
        result = semantic_traverse([{"tensor": tensor}], sid_lookup=sid_lookup)
        assert 42 in result.storage_sids

    def test_module_traversal(self) -> None:
        model = nn.Linear(4, 2)
        result = semantic_traverse([model])
        assert id(model) in result.visited_ids
        assert id(model.weight) in result.visited_ids
        assert id(model.bias) in result.visited_ids

    def test_empty_roots(self) -> None:
        result = semantic_traverse([])
        assert result.visited_ids == set()

    def test_sid_consistency_with_gc(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("No CUDA")

        model = nn.Linear(8, 4).cuda()
        sid_lookup: dict[tuple[int, int], int] = {}
        sid = 0
        for param in model.parameters():
            storage = param.untyped_storage()
            key = (storage.data_ptr(), storage.device.index or 0)
            if key not in sid_lookup:
                sid_lookup[key] = sid
                sid += 1

        result = semantic_traverse([model], sid_lookup=sid_lookup)
        assert len(result.storage_sids) == 2

    def test_slots_traversal(self) -> None:
        class Slotted:
            __slots__ = ("x", "y")

            def __init__(self) -> None:
                self.x = [1, 2]
                self.y = {"a": 3}

        obj = Slotted()
        result = semantic_traverse([obj])
        assert id(obj) in result.visited_ids
        assert id(obj.x) in result.visited_ids
        assert id(obj.y) in result.visited_ids
