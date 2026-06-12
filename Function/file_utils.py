"""安全的文件读取工具（自动检测编码，兼容中文 GBK/UTF-8）。

本模块独立于 llm_eval，不依赖任何外部项目代码。
"""
from typing import Iterator, TextIO

try:
    import chardet  # 可选依赖，用于自动检测编码
except ImportError:  # pragma: no cover - 退化为 utf-8
    chardet = None


def read_file_with_fallback(file_path: str) -> TextIO:
    """安全读取可能编码异常的文件，返回文件对象。"""
    encoding = "utf-8"
    if chardet is not None:
        with open(file_path, "rb") as f:
            raw_data = f.read(10000)
        encoding = chardet.detect(raw_data)["encoding"] or "utf-8"

    try:
        return open(file_path, "r", encoding=encoding, errors="replace")
    except (UnicodeDecodeError, LookupError):
        for enc in ["utf-8", "gb18030", "latin1"]:
            try:
                return open(file_path, "r", encoding=enc, errors="replace")
            except (UnicodeDecodeError, LookupError):
                continue
        raise ValueError(f"无法解码文件 {file_path}")


def iter_lines_safely(file_path: str) -> Iterator[str]:
    """安全逐行读取文件（自动处理编码），返回行迭代器。"""
    with read_file_with_fallback(file_path) as f:
        yield from f
