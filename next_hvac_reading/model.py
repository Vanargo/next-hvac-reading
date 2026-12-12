"""Pure-Python use of versioned parameters and the two-step input contract.

Model and input contracts: docs/experiment-protocol.md and docs/development-handoff.md.
"""

import math
from dataclasses import dataclass

from . import PROTOCOL_VERSION, __version__
from .data import ARCHIVE_SHA256, CLASSES, EXTRA, UNITS, features, read_base, read_extra
from .io import InputError, fingerprint, read_json

MODEL_FORMAT = 1
TIE_TOLERANCE = 1e-12


def best_index(values, tolerance=0.0):
    largest = max(values)
    return next(i for i, value in enumerate(values) if largest - value <= tolerance)


def selector_inputs(probabilities, base):
    return (*probabilities, abs(base[0] - base[2]))


def numeric_vector(values, size, name):
    if not isinstance(values, list) or len(values) != size:
        raise InputError(f"Invalid parameter vector: {name} must have {size} entries")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise InputError(f"Invalid nonfinite or nonnumeric parameter in {name}")
    return tuple(values)


@dataclass(frozen=True)
class Linear:
    center: tuple
    scale: tuple
    coefficients: tuple
    intercepts: tuple

    @classmethod
    def from_json(cls, row, inputs, outputs, name):
        if not isinstance(row, dict) or set(row) != {"center", "scale", "coefficients", "intercepts"}:
            raise InputError(f"Invalid parameter fields in {name}")
        center = numeric_vector(row["center"], inputs, f"{name}.center")
        scale = numeric_vector(row["scale"], inputs, f"{name}.scale")
        intercepts = numeric_vector(row["intercepts"], outputs, f"{name}.intercepts")
        if any(value <= 0 for value in scale):
            raise InputError(f"Model scale must be positive in {name}")
        coefficients = row["coefficients"]
        if not isinstance(coefficients, list) or len(coefficients) != outputs:
            raise InputError(f"Invalid number of coefficient rows in {name}")
        return cls(center, scale, tuple(numeric_vector(item, inputs, name) for item in coefficients), intercepts)

    def json(self):
        return {
            "center": list(self.center),
            "scale": list(self.scale),
            "coefficients": [list(row) for row in self.coefficients],
            "intercepts": list(self.intercepts),
        }

    def predict(self, inputs):
        standardized = tuple(
            (value - center) / scale
            for value, center, scale in zip(inputs, self.center, self.scale, strict=True)
        )
        scores = tuple(
            math.fsum([offset, *(coef * value for coef, value in zip(row, standardized, strict=True))])
            for row, offset in zip(self.coefficients, self.intercepts, strict=True)
        )
        if not all(map(math.isfinite, scores)):
            raise InputError("Measurement range produces a nonfinite model score")
        return scores

    def probabilities(self, inputs):
        scores = self.predict(inputs)
        top = max(scores)
        unscaled = tuple(math.exp(score - top) for score in scores)
        total = math.fsum(unscaled)
        return tuple(value / total for value in unscaled)


@dataclass(frozen=True)
class Model:
    original: Linear
    diagnostics: tuple
    selectors: tuple

    def recommend(self, base):
        probabilities = self.original.probabilities(base)
        inputs = selector_inputs(probabilities, base)
        gains = tuple(selector.predict(inputs)[0] for selector in self.selectors)
        return best_index(gains, TIE_TOLERANCE), gains, probabilities

    def diagnose(self, base, channel_index, extra):
        return self.diagnostics[channel_index].probabilities((*base, *extra))

    def json(self):
        content = {
            "format_version": MODEL_FORMAT, "protocol_version": PROTOCOL_VERSION,
            "program_version": __version__, "data_sha256": ARCHIVE_SHA256,
            "classes": list(CLASSES), "channels": list(EXTRA),
            "original": self.original.json(),
            "diagnostics": [item.json() for item in self.diagnostics],
            "selectors": [item.json() for item in self.selectors],
        }
        return dict(content, model_id=fingerprint(content))


def load_model(path):
    data = read_json(path)
    expected = {
        "format_version": MODEL_FORMAT, "protocol_version": PROTOCOL_VERSION,
        "program_version": __version__, "data_sha256": ARCHIVE_SHA256,
        "classes": list(CLASSES), "channels": list(EXTRA),
    }
    fields = expected.keys() | {"original", "diagnostics", "selectors", "model_id"}
    if (
        not isinstance(data, dict) or data.keys() != fields
        or type(data["format_version"]) is not int
        or any(data[key] != value for key, value in expected.items())
    ):
        raise InputError("Incompatible model format, protocol, data, classes or channels")
    original = Linear.from_json(data["original"], 6, 4, "original")
    for group in ("diagnostics", "selectors"):
        if not isinstance(data[group], list) or len(data[group]) != len(EXTRA):
            raise InputError(f"Model must have one {group} entry per additional channel")
    diagnostics = tuple(Linear.from_json(row, 8, 4, "diagnostics") for row in data["diagnostics"])
    selectors = tuple(Linear.from_json(row, 5, 1, "selectors") for row in data["selectors"])
    model = Model(original, diagnostics, selectors)
    if data["model_id"] != model.json()["model_id"]:
        raise InputError("Model parameters do not match model_id")
    return model, data["model_id"]


def recommendation(model, model_id, start, base_values):
    index, _, _ = model.recommend(features(zip(*base_values, strict=True)))
    return {
        "model_id": model_id,
        "start": start.isoformat(),
        "base_id": fingerprint([start.isoformat(), base_values]),
        "channel": EXTRA[index],
        "unit": UNITS[index],
    }


def recommend_file(model_path, base_path):
    model, model_id = load_model(model_path)
    return recommendation(model, model_id, *read_base(base_path))


def diagnose_file(model_path, base_path, request_path, extra_path):
    model, model_id = load_model(model_path)
    start, values = read_base(base_path)
    requested = recommendation(model, model_id, start, values)
    if read_json(request_path) != requested:
        raise InputError("Request does not match the model, base data, interval or recommended channel")
    index = EXTRA.index(requested["channel"])
    additional = read_extra(extra_path, EXTRA[index], start)
    scores = model.diagnose(features(zip(*values, strict=True)), index, additional)
    return dict(
        requested, diagnosis=CLASSES[best_index(scores)], scores=dict(zip(CLASSES, scores, strict=True)),
        scope="Laboratory demonstration for one Oak Ridge rooftop unit and four recorded classes.",
    )
