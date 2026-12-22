"""Resolve one configured method at a time without importing its optional SDKs."""

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
import inspect
import math
from typing import Any
from urllib.parse import urlsplit

from pydantic import ConfigDict, ValidationError

from eval.types import FrozenModel

from .models import ModelSettings


class MethodSettings(FrozenModel):
    """Public, JSON-serializable method options. Store credential names only."""

    model_config = ConfigDict(allow_inf_nan=False, hide_input_in_errors=True, validate_default=True)


def validation_errors(exc: ValidationError) -> list[str]:
    """Report field names and constraints without echoing values or validator exceptions."""
    errors = []
    for error in exc.errors(include_input=False):
        location = ".".join(
            str(part) if isinstance(part, int) or part.isidentifier() else "<field>"
            for part in error["loc"]
        ) or "configuration"
        reason = error["type"]
        if reason == "extra_forbidden":
            reason = "unknown parameter"
        errors.append(f"{location}: {reason}")
    return errors


class _UnsafeOption(ValueError):
    """A credential-free message suitable for the public check result."""


_CREDENTIAL_SUFFIXES = tuple(
    family + ending
    for family in (
        "apikey", "accesskey", "authorization", "password", "secret", "secretkey", "privatekey", "cookie",
        "authtoken", "accesstoken", "refreshtoken", "sessiontoken", "securitytoken", "bearertoken", "apitoken",
        "azureadtoken", "idtoken", "bottoken",
        "openaitoken", "anthropictoken", "githubtoken", "gitlabtoken", "huggingfacetoken", "hftoken",
    )
    for ending in ("", "s")
)


def validate_public_options(value: Any, path: str = "settings") -> None:
    """Reject inline credentials and non-finite values before reporting method options."""
    if isinstance(value, dict):
        for key, item in value.items():
            field = "".join(char for char in key.casefold() if char.isalnum())
            name = key if key.replace("-", "_").isidentifier() else "<field>"
            location = f"{path}.{name}"
            credential = field.removesuffix("env")
            if credential in {"token", "tokens"} or credential.endswith(_CREDENTIAL_SUFFIXES):
                if field == credential:
                    raise _UnsafeOption(f"{location}: inline credentials are not allowed")
                if not isinstance(item, str) or not item.isidentifier():
                    raise _UnsafeOption(f"{location}: expected an environment variable name")
            validate_public_options(item, location)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            validate_public_options(item, f"{path}[{index}]")
    elif isinstance(value, str) and "://" in value:
        try:
            url = urlsplit(value)
        except ValueError:
            raise _UnsafeOption(f"{path}: invalid URL") from None
        if url.username is not None or url.password is not None or url.query or url.fragment:
            raise _UnsafeOption(f"{path}: URL must omit credentials, query and fragment")
    elif isinstance(value, float) and not math.isfinite(value):
        raise _UnsafeOption(f"{path}: non-finite number")


@dataclass(frozen=True)
class CheckedMethod:
    entry: str
    version: str | None = None
    settings: MethodSettings | None = None
    requires: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    implementation: type | None = None

    async def init(self, resources: Any) -> Any:
        """Initialize a fresh learner with just its own options and resources."""
        if self.errors or self.implementation is None or self.settings is None:
            raise ValueError(f"{self.entry} is unavailable")
        return await self.implementation.init(self.settings.model_copy(deep=True), resources)


def check_method(name: str, options: dict[str, Any], *, model: ModelSettings | None = None) -> CheckedMethod:
    """Check a declaration and its optional offline hooks for settings and the method model."""
    params = options.copy()
    entry = params.pop("entry", f"dreamskill_eval.methods.{name}:Method")
    if not isinstance(entry, str):
        return CheckedMethod("", errors=("entry must be module:Class",))
    module, _, attribute = entry.partition(":")
    if not attribute.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        return CheckedMethod("", errors=("entry must be module:Class",))

    try:
        definition = getattr(import_module(module), attribute, None)
    except ModuleNotFoundError as exc:
        if exc.name == module or module.startswith(f"{exc.name}."):
            definition = None
        else:
            return CheckedMethod(entry, errors=(f"missing dependency {exc.name}",))
    except Exception as exc:
        return CheckedMethod(entry, errors=(f"cannot import {entry} ({type(exc).__name__})",))

    if definition is None:
        errors = [f"missing method {entry}"]
        if params:
            keys = [key if key.isidentifier() else "<field>" for key in params]
            errors.append(f"cannot validate parameters without a declaration: {', '.join(keys)}")
        return CheckedMethod(entry, errors=tuple(errors))
    schema = getattr(definition, "Settings", None)
    if not isinstance(definition, type) or not isinstance(schema, type) or not issubclass(schema, MethodSettings):
        return CheckedMethod(entry, errors=(f"{entry} must declare a MethodSettings subclass as Settings",))

    errors = []
    settings = None
    try:
        validated = schema.model_validate(params, strict=True, extra="forbid")
        validate_public_options(params)
        validate_public_options(validated.model_dump(mode="json"))
        settings = validated
    except ValidationError as exc:
        errors.extend(validation_errors(exc))
    except _UnsafeOption as exc:
        errors.append(str(exc))
    except Exception as exc:
        errors.append(f"invalid public settings ({type(exc).__name__})")

    version = getattr(definition, "version", None)
    requires = getattr(definition, "requires", ())
    if not isinstance(requires, tuple) or not all(isinstance(dep, str) and dep.isidentifier() for dep in requires):
        errors.append("requires must be a tuple of top-level module names")
        requires = ()
    for dependency in requires:
        try:
            found = find_spec(dependency)
        except (ImportError, ValueError):
            found = None
        if found is None:
            errors.append(f"missing dependency {dependency}")

    for hook_name, argument in (("preflight", settings), ("preflight_model", model)):
        if argument is None or errors or not hasattr(definition, hook_name):
            continue
        hook = getattr(definition, hook_name)
        if (not isinstance(inspect.getattr_static(definition, hook_name), (classmethod, staticmethod))
                or not callable(hook) or inspect.iscoroutinefunction(hook)):
            errors.append(f"{entry}.{hook_name} must be a synchronous staticmethod or classmethod")
        else:
            try:
                problems = hook(argument.model_copy(deep=True))
                if not isinstance(problems, tuple) or not all(isinstance(p, str) and p.strip() for p in problems):
                    errors.append(f"{entry}.{hook_name} must return a tuple of public error strings")
                else:
                    errors.extend(problems)
            except Exception as exc:
                errors.append(f"{entry}.{hook_name} failed ({type(exc).__name__})")

    init = getattr(definition, "init", None)
    if not inspect.iscoroutinefunction(init) or inspect.isabstract(definition):
        errors.append(f"missing method implementation {entry}.init")
    elif not isinstance(inspect.getattr_static(definition, "init"), (staticmethod, classmethod)):
        errors.append(f"{entry}.init must be a staticmethod or classmethod")
    else:
        try:
            inspect.signature(init).bind(settings, None)
        except (TypeError, ValueError):
            errors.append(f"{entry}.init must accept (settings, resources)")
    if not isinstance(version, str) or not version.strip():
        version = None
        if init is not None:
            errors.append(f"missing method version for {entry}")
    return CheckedMethod(entry, version, settings, requires, tuple(errors), definition)
