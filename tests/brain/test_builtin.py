# Licensed under the LGPL: https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# For details: https://github.com/pylint-dev/astroid/blob/main/LICENSE
# Copyright (c) https://github.com/pylint-dev/astroid/blob/main/CONTRIBUTORS.txt

"""Unit Tests for the builtins brain module."""

import unittest

import pytest

from astroid import nodes, objects, util
from astroid.builder import _extract_single_node, extract_node


class BuiltinsTest(unittest.TestCase):
    def test_infer_property(self):
        property_assign = _extract_single_node("""
        class Something:
            def getter():
                return 5
            asd = property(getter) #@
        """)
        inferred_property = next(iter(property_assign.value.infer()))
        self.assertTrue(isinstance(inferred_property, objects.Property))
        class_parent = property_assign.scope()
        self.assertIsInstance(class_parent, nodes.ClassDef)
        self.assertFalse(
            any(
                isinstance(def_, objects.Property)
                for def_list in class_parent.locals.values()
                for def_ in def_list
            )
        )
        self.assertTrue(hasattr(inferred_property, "args"))


class TestStringNodes:
    @pytest.mark.parametrize(
        "format_string",
        [
            pytest.param(
                """"My name is {}, I'm {}".format("Daniel", 12)""", id="empty-indexes"
            ),
            pytest.param(
                """"My name is {0}, I'm {1}".format("Daniel", 12)""",
                id="numbered-indexes",
            ),
            pytest.param(
                """"My name is {fname}, I'm {age}".format(fname = "Daniel", age = 12)""",
                id="named-indexes",
            ),
            pytest.param(
                """
        name = "Daniel"
        age = 12
        "My name is {0}, I'm {1}".format(name, age)
        """,
                id="numbered-indexes-from-positional",
            ),
            pytest.param(
                """
        name = "Daniel"
        age = 12
        "My name is {fname}, I'm {age}".format(fname = name, age = age)
        """,
                id="named-indexes-from-keyword",
            ),
            pytest.param(
                """
        name = "Daniel"
        age = 12
        "My name is {0}, I'm {age}".format(name, age = age)
        """,
                id="mixed-indexes-from-mixed",
            ),
            pytest.param(
                """
        string = "My name is {}, I'm {}"
        string.format("Daniel", 12)
        """,
                id="empty-indexes-on-variable",
            ),
        ],
    )
    def test_string_format(self, format_string: str) -> None:
        node: nodes.Call = _extract_single_node(format_string)
        inferred = next(node.infer())
        assert isinstance(inferred, nodes.Const)
        assert inferred.value == "My name is Daniel, I'm 12"

    @pytest.mark.parametrize(
        "format_string",
        [
            """
            from missing import Unknown
            name = Unknown
            age = 12
            "My name is {fname}, I'm {age}".format(fname = name, age = age)
            """,
            """
            from missing import Unknown
            age = 12
            "My name is {fname}, I'm {age}".format(fname = Unknown, age = age)
            """,
            """
            from missing import Unknown
            "My name is {}, I'm {}".format(Unknown, 12)
            """,
            """"I am {}".format()""",
            """
            "My name is {fname}, I'm {age}".format(fsname = "Daniel", age = 12)
            """,
            """
            "My unicode character is {:c}".format(None)
            """,
            """
            "My hex format is {:4x}".format('1')
            """,
            """
            daniel_age = 12
            "My name is {0.name}".format(daniel_age)
            """,
            pytest.param(""""{:>2000000000}".format("x")""", id="oversized-width"),
            pytest.param(""""{:.2000000000f}".format(1.0)""", id="oversized-precision"),
            pytest.param(
                """"{:>{}}".format("x", 2000000000)""", id="oversized-nested-width"
            ),
        ],
    )
    def test_string_format_uninferable(self, format_string: str) -> None:
        node: nodes.Call = _extract_single_node(format_string)
        inferred = next(node.infer())
        assert inferred is util.Uninferable

    def test_string_format_with_specs(self) -> None:
        node: nodes.Call = _extract_single_node(
            """"My name is {}, I'm {:.2f}".format("Daniel", 12)"""
        )
        inferred = next(node.infer())
        assert isinstance(inferred, nodes.Const)
        assert inferred.value == "My name is Daniel, I'm 12.00"

    def test_string_format_in_dataclass_pylint8109(self) -> None:
        """https://github.com/pylint-dev/pylint/issues/8109"""
        function_def = extract_node("""
from dataclasses import dataclass

@dataclass
class Number:
    amount: int | float
    round: int = 2

    def __str__(self): #@
        number_format = "{:,.%sf}" % self.round
        return number_format.format(self.amount).rstrip("0").rstrip(".")
""")
        inferit = function_def.infer_call_result(function_def, context=None)
        assert [a.name for a in inferit] == [util.Uninferable]


class TestJsonLoadsInference:
    """https://github.com/pylint-dev/astroid/issues/75"""

    @pytest.mark.parametrize(
        "code,expected",
        [
            pytest.param("""import json\njson.loads('"test"')""", "test", id="str"),
            pytest.param("""import json\njson.loads('42')""", 42, id="int"),
            pytest.param("""import json\njson.loads('3.14')""", 3.14, id="float"),
            pytest.param("""import json\njson.loads('true')""", True, id="bool-true"),
            pytest.param("""import json\njson.loads('null')""", None, id="null"),
            pytest.param(
                """import json as j\nj.loads('"test"')""", "test", id="aliased-import"
            ),
            pytest.param(
                """
                import json
                s = '"test"'
                json.loads(s)
                """,
                "test",
                id="via-variable",
            ),
        ],
    )
    def test_json_loads_literal(self, code, expected):
        node: nodes.Call = _extract_single_node(code)
        inferred = next(node.infer())
        assert isinstance(inferred, nodes.Const)
        assert inferred.value == expected

    def test_json_loads_dict(self):
        node: nodes.Call = _extract_single_node(
            """import json\njson.loads('{"a": 1, "b": [1, 2, "c"]}')"""
        )
        inferred = next(node.infer())
        assert isinstance(inferred, nodes.Dict)
        as_dict = {k.value: v for k, v in inferred.items}
        assert as_dict["a"].value == 1
        assert [v.value for v in as_dict["b"].elts] == [1, 2, "c"]

    @pytest.mark.parametrize(
        "code",
        [
            pytest.param(
                """
                import json
                def get(): ...
                json.loads(get())
                """,
                id="non-literal-argument",
            ),
            pytest.param(
                """import json\njson.loads('not valid json')""", id="invalid-json"
            ),
            pytest.param(
                """import json\njson.loads('"test"', object_hook=dict)""",
                id="object-hook-kwarg",
            ),
            pytest.param(
                """import json\njson.loads()""",
                id="no-arguments",
            ),
        ],
    )
    def test_json_loads_uninferable(self, code):
        node: nodes.Call = _extract_single_node(code)
        inferred = next(node.infer())
        assert inferred is util.Uninferable

    def test_json_loads_unrelated_loads_method_unaffected(self):
        """A ``.loads()`` call on an unrelated class must not be hijacked."""
        node: nodes.Call = _extract_single_node(
            """
            class Foo:
                def loads(self, x):
                    return 1
            Foo().loads('"test"') #@
            """
        )
        inferred = next(node.infer())
        assert isinstance(inferred, nodes.Const)
        assert inferred.value == 1
