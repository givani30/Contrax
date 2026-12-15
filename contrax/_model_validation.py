"""Shared validation of sample periods and static model dimensions."""

import math
import operator

import jax
import jax.numpy as jnp


def dimension(value, name, *, minimum=0):
    if value is None:
        return None
    try:
        if isinstance(value, (bool, jnp.bool_)):
            raise TypeError
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a static integer >= {minimum}") from error
    if result < minimum:
        raise ValueError(f"{name} must be a static integer >= {minimum}")
    return result


def sample_period(dt, dtype=None):
    if (
        isinstance(dt, (int, float))
        and not isinstance(dt, bool)
        and not isinstance(dt, (jax.Array, jax.core.Tracer))
    ):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        target_dtype = jnp.result_type(dt, 1.0) if dtype is None else dtype
        return jnp.asarray(dt, dtype=target_dtype), False

    raw = jnp.asarray(dt)
    if raw.ndim != 0 or jnp.iscomplexobj(raw) or jnp.issubdtype(raw.dtype, jnp.bool_):
        raise ValueError("dt must be a real scalar")
    dt = raw.astype(jnp.result_type(raw, 1.0) if dtype is None else dtype)
    invalid = ~jnp.isfinite(dt) | (dt <= 0)
    if not isinstance(invalid, jax.core.Tracer):
        if bool(invalid):
            raise ValueError("dt must be finite and positive")
        return dt, False
    return dt, invalid
