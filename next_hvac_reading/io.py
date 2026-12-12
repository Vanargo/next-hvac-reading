"""Input errors and publication of complete results."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


class InputError(ValueError):
    """An input does not match the documented contract."""


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def read_json(path):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise InputError("JSON object contains duplicate keys")
        return result

    def reject_constant(value):
        raise InputError(f"Nonfinite JSON value: {value}")

    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def write_json(path, value):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


@contextmanager
def staging(destination, *, directory=False):
    """Stage results on the destination volume and publish only on success."""
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}. Choose a new output path.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".next-hvac-", dir=destination.parent) as temp:
        result = Path(temp) / "result"
        if directory:
            result.mkdir()
        yield result
        if directory:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Output already exists: {destination}")
            result.rename(destination)
        else:
            # Linking publishes the complete file without replacing a concurrent result.
            os.link(result, destination)


def save_json(path, value):
    with staging(path) as result:
        write_json(result, value)
