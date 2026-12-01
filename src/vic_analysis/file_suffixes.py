from typing import Literal, TypeGuard

type FileSuffix = Literal[".bin", ".bsq", ".bil", ".bip", ".json", ".fits"]

file_suffix_list: list[FileSuffix] = [".bin", ".bsq", ".bil", ".bip", ".json", ".fits"]


def is_valid_file_suffix(val: str) -> TypeGuard[FileSuffix]:
    return val in file_suffix_list
