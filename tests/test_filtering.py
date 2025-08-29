from stack_v2_sync.analysis import ast_dynamic_code_guard
from stack_v2_sync.filtering import (
    basic_filters,
    compute_stats,
    should_keep_file,
)


def test_basic_filters_text():
    text = "hello world\n" * 10
    stats = compute_stats(text, "README.md")
    assert basic_filters(text, stats) is True


def test_long_line_filter():
    text = "A" * 2000
    stats = compute_stats(text, "file.py")
    assert basic_filters(text, stats) is False


def test_alpha_filter():
    text = "1234 5678 90" * 100
    assert should_keep_file("file.py", text) is False


def test_encoded_data_filter():
    # very long base64-like
    text = "a" * 2000
    assert should_keep_file("file.py", text) is False


def test_language_specific_text_file():
    # Text file must match name filters
    text = "just some notes\n" * 10
    # not matching allowed basenames -> should drop
    assert should_keep_file("random.txt", text) is False
    assert should_keep_file("README.txt", text) is True


def test_ast_guard_blocks_eval():
    bad = "x = eval('1+2')\n"
    assert ast_dynamic_code_guard(bad) is False
    good = "x = 1 + 2\n"
    assert ast_dynamic_code_guard(good) is True
