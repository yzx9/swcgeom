import inspect
import io
import warnings

import pandas as pd
import pytest
from swcgeom.core.swc_utils.base import SWCNames
from swcgeom.core.swc_utils.io import read_swc, read_swc_components, to_swc


class TestReadSWC:
    def test_line(self):
        LINE_SWC = inspect.cleandoc("""
            # A comment line
            1 1 0 0 0 1 -1
            2 1 1 0 0 1 1
            3 1 2 0 0 1 2
            4 1 3 0 0 1 3
        """)
        swc_content = io.StringIO(LINE_SWC)
        df, comments = read_swc(swc_content)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4
        assert comments == ["A comment line"]

    def test_negative_type_warns_and_preserves_value(self):
        swc_text = inspect.cleandoc("""
            # Negative type
            1 -1 0 0 0 1 -1
            2 1 1 0 0 1 1
        """)
        with pytest.warns(UserWarning, match=r"Negative type \(-1\) detected in row 2"):
            df, comments = read_swc(io.StringIO(swc_text))

        assert list(df["type"]) == [-1, 1]
        assert comments == ["Negative type"]
        round_trip = "".join(to_swc(lambda k: df[k].to_numpy(), comments=comments))
        assert "1 -1 0.0000 0.0000 0.0000 1.0000 -1\n" in round_trip
        with pytest.warns(UserWarning, match=r"Negative type \(-1\)"):
            round_trip_df, _ = read_swc(io.StringIO(round_trip))
        assert list(round_trip_df["type"]) == list(df["type"])

    def test_multiple_negative_types_warn_once(self):
        swc_text = inspect.cleandoc("""
            1 -1 0 0 0 1 -1
            2 -2 1 0 0 1 1
            3 -3 2 0 0 1 2
        """)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            df, _ = read_swc(io.StringIO(swc_text))

        assert len(caught) == 1
        assert issubclass(caught[0].category, UserWarning)
        message = str(caught[0].message)
        assert "Negative type (-1)" in message
        assert "row 1" in message
        assert list(df["type"]) == [-1, -2, -3]

    def test_non_negative_types_do_not_warn(self):
        swc_text = inspect.cleandoc("""
            1 0 0 0 0 1 -1
            2 1 1 0 0 1 1
            3 7 2 0 0 1 2
        """)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            df, _ = read_swc(io.StringIO(swc_text))

        assert list(df["type"]) == [0, 1, 7]

    def test_negative_zero_type_converts_to_zero_without_warning(self):
        swc_text = inspect.cleandoc("""
            1 -0 0 0 0 1 -1
            2 1 1 0 0 1 1
        """)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            df, _ = read_swc(io.StringIO(swc_text))

        assert list(df["type"]) == [0, 1]

    def test_int32_min_negative_type_warns_once_and_preserves_value(self):
        swc_text = inspect.cleandoc("""
            1 -2147483648 0 0 0 1 -1
            2 1 1 0 0 1 1
        """)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            df, _ = read_swc(io.StringIO(swc_text))

        assert len(caught) == 1
        assert issubclass(caught[0].category, UserWarning)
        message = str(caught[0].message)
        assert "Negative type (-2147483648)" in message
        assert "row 1" in message
        assert list(df["type"]) == [-2147483648, 1]

    def test_negative_type_below_int32_min_raises_value_error(self):
        swc_text = inspect.cleandoc("""
            1 -2147483649 0 0 0 1 -1
            2 1 1 0 0 1 1
        """)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match=r"type out of int32 range in row 1"):
                read_swc(io.StringIO(swc_text))

    def test_negative_type_below_int32_min_after_valid_negative_raises_value_error(
        self,
    ):
        swc_text = inspect.cleandoc("""
            1 -1 0 0 0 1 -1
            2 -2147483649 1 0 0 1 1
        """)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=r"type out of int32 range in row 2"):
                read_swc(io.StringIO(swc_text))

        assert len(caught) == 1
        assert issubclass(caught[0].category, UserWarning)
        assert "Negative type (-1)" in str(caught[0].message)

    @pytest.mark.parametrize("bad_type", ["1.5", "abc", "--1", "+1", "-1.5"])
    def test_invalid_type_raises_value_error(self, bad_type):
        swc_text = inspect.cleandoc(f"""
            1 {bad_type} 0 0 0 1 -1
            2 1 1 0 0 1 1
        """)
        with pytest.raises(ValueError, match="Invalid SWC data format in row 1"):
            read_swc(io.StringIO(swc_text))

    def test_negative_type_custom_column_name(self):
        swc_text = inspect.cleandoc("""
            1 -5 0 0 0 1 -1
            2 1 1 0 0 1 1
        """)
        names = SWCNames(type="node_type")
        with pytest.warns(
            UserWarning, match=r"Negative node_type \(-5\) detected in row 1"
        ):
            df, _ = read_swc(io.StringIO(swc_text), names=names)

        assert list(df["node_type"]) == [-5, 1]


class TestReadSWCComponents:
    def test_single_root(self):
        SINGLE_ROOT_SWC = inspect.cleandoc("""
            # A comment line
            1 1 0 0 0 1 -1
            2 1 1 0 0 1 1
            3 1 0 1 0 1 1
            4 1 2 1 0 1 2
        """)
        swc_content = io.StringIO(SINGLE_ROOT_SWC)
        with pytest.warns(UserWarning, match="has only one root"):
            dfs, comments = read_swc_components(swc_content)

        assert isinstance(dfs, list)
        assert len(dfs) == 1
        assert isinstance(dfs[0], pd.DataFrame)
        assert len(dfs[0]) == 4
        assert comments == ["A comment line"]

    MULTI_ROOT_SWC = inspect.cleandoc("""
        # Tree 1
        1 1 0 0 0 1 -1
        2 1 1 0 0 1 1
        # Tree 2
        10 1 10 0 0 1 -1
        11 1 11 0 0 1 10
        12 1 10 1 0 1 10
    """)

    def test_multi_root_reset_index(self):
        swc_content = io.StringIO(self.MULTI_ROOT_SWC)
        # Should not warn for multi-root files
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Treat warnings as errors
            dfs, comments = read_swc_components(
                swc_content, reset_index_per_subtree=True
            )

        assert isinstance(dfs, list)
        assert len(dfs) == 2
        assert comments == ["Tree 1", "Tree 2"]

        # Check df 1 (original IDs 1, 2)
        df1 = dfs[0] if len(dfs[0]) == 2 else dfs[1]
        assert isinstance(df1, pd.DataFrame)
        assert len(df1) == 2
        assert list(df1["id"]) == [0, 1]  # IDs reset
        assert list(df1["pid"]) == [-1, 0]  # PIDs reset

        # Check df 2 (original IDs 10, 11, 12)
        df2 = dfs[0] if len(dfs[0]) == 3 else dfs[1]
        assert isinstance(df2, pd.DataFrame)
        assert len(df2) == 3
        assert list(df2["id"]) == [0, 1, 2]  # IDs reset
        assert list(df2["pid"]) == [-1, 0, 0]  # PIDs reset

    def test_multi_root_no_reset_index(self):
        swc_content = io.StringIO(self.MULTI_ROOT_SWC)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dfs, comments = read_swc_components(
                swc_content, reset_index_per_subtree=False
            )

        assert isinstance(dfs, list)
        assert len(dfs) == 2
        assert comments == ["Tree 1", "Tree 2"]

        # Check df 1 (original IDs 1, 2)
        df1 = dfs[0] if len(dfs[0]) == 2 else dfs[1]
        assert isinstance(df1, pd.DataFrame)
        assert len(df1) == 2
        assert list(df1["id"]) == [1, 2]  # IDs preserved
        assert list(df1["pid"]) == [-1, 1]  # PIDs preserved

        # Check df 2 (original IDs 10, 11, 12)
        df2 = dfs[0] if len(dfs[0]) == 3 else dfs[1]
        assert isinstance(df2, pd.DataFrame)
        assert len(df2) == 3
        assert list(df2["id"]) == [10, 11, 12]  # IDs preserved
        assert list(df2["pid"]) == [-1, 10, 10]  # PIDs preserved

    def test_empty_file(self):
        EMPTY_SWC = inspect.cleandoc("""
            # Just comments
        """)
        swc_content = io.StringIO(EMPTY_SWC)
        with pytest.warns(UserWarning, match="is empty or contains no valid nodes"):
            dfs, comments = read_swc_components(swc_content)

        assert isinstance(dfs, list)
        assert len(dfs) == 0
        assert comments == ["Just comments"]

    def test_dangling_node(self):
        DANGLING_NODE_SWC = inspect.cleandoc("""
            # Root 1
            1 1 0 0 0 1 -1
            2 1 1 0 0 1 1
            # Root 2 (dangling node refers to non-existent parent 99)
            10 1 10 0 0 1 -1
            11 1 11 0 0 1 99 # Parent 99 does not exist
            12 1 10 1 0 1 10
        """)
        swc_content = io.StringIO(DANGLING_NODE_SWC)
        # The warning about the dangling node should be emitted
        with pytest.raises(Exception):  # FIXME: We should handle this better
            read_swc_components(swc_content)

    def test_multi_root_negative_type(self):
        swc_text = inspect.cleandoc("""
            # Tree 1
            1 -1 0 0 0 1 -1
            2 1 1 0 0 1 1
            # Tree 2
            10 -2 10 0 0 1 -1
            11 3 11 0 0 1 10
        """)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dfs, comments = read_swc_components(
                io.StringIO(swc_text), reset_index_per_subtree=True
            )

        assert len(caught) == 1
        assert issubclass(caught[0].category, UserWarning)
        message = str(caught[0].message)
        assert "Negative type (-1)" in message
        assert "row 2" in message
        assert len(dfs) == 2
        assert comments == ["Tree 1", "Tree 2"]
        assert sorted(tuple(df["type"]) for df in dfs) == [(-2, 3), (-1, 1)]
