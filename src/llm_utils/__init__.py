"""
LLM utility module for working with various language models.
"""

# Version — READ FROM THE INSTALLED DISTRIBUTION, never hardcoded here.
#
# A literal string in this file is a second source of truth next to
# pyproject.toml, and it drifts silently: releases v6.0.0 and v6.1.0 both
# shipped with this line still reading "5.2.0". That is not cosmetic — a
# consumer whose job log prints `llm_utils.__version__` for provenance then
# records a version that was never installed, which is exactly the failure the
# provenance line exists to prevent (caught 2026-08-07 by a consumer's
# run-identity print reporting 5.2.0 against a verified 5.3.0 install).
from importlib.metadata import PackageNotFoundError, version as _dist_version

try:
    __version__ = _dist_version("llm_utils")
except PackageNotFoundError:      # source tree with no install (e.g. `python -c` in-repo)
    __version__ = "0.0.0+unknown"

# Core components
from .llm_model import LLMModel, Provider, ModelQuirk
from .account_status import AccountStatus, burn_rate, days_to_empty
from .base_llm_service import (
    BaseLLMService,
    UsageStats,
    is_mechanism_error,
    make_mechanism_error,
    strip_mechanism_error,
    EmptyOutput,
    is_empty_output,
    empty_output_reason,
    TruncatedOutput,
    is_truncated_output,
    truncation_reason,
)
from .llm_service_factory import LLMServiceFactory
from .claude_api_policy import (
    ALLOW_ENV as CLAUDE_API_ALLOW_ENV,
    ClaudeAPINotAllowed,
    claude_api_allowed,
    is_claude_model,
)
from .prc_endpoint_policy import (
    ALLOW_ENV as PRC_ENDPOINTS_ALLOW_ENV,
    PRCEndpointNotAllowed,
    is_prc_route,
    prc_endpoints_allowed,
)
# Default usage record: one dict per call to a caller-registered callback
from . import usage_callback
from .usage_callback import set_usage_callback
# Package configuration (packaged YAML defaults + per-project override)
from . import config
# Run spend cap on paid API calls (config spend_cap.max_usd_per_run)
from .spend import SpendStatus, spend_status, max_usd_per_run, reset_run_spend
# Route availability: logical model -> serving routes, usable here or not
from .routes import (
    RouteStatus,
    RegistryRouteResolver,
    logical_models,
    route_models,
    routes_for,
    route_status,
    route_statuses,
    usable_routes,
)
from .exceptions import (
    FatalModelError,
    AccountFatalError,
    InvalidCredentialError,
    CreditsExhaustedError,
    SpendCapExceededError,
    RetentionPolicyError,
)

# Concrete service implementations — ALL serving routes are part of the
# public seam (heavy deps stay lazy: importing these classes needs no
# torch/boto3; only INSTANTIATING LocalLMService/BedrockService does).
from .llm_services import (
    OpenAIService,
    DeepSeekService,
    ZAIService,
    XAIService,
    MoonshotService,
    OpenRouterService,
    ClaudeService,
    GoogleService,
    LocalLMService,
    SlurmClusterService,
    BedrockService,
    TypeSafeService,
)
# Typed evaluation (TypeSafe Jev): question builders and answer types
from .llm_services.typesafe_service import (
    Evaluation, NoulAnswer, ChoiceAnswer, ScoreAnswer,
    noul_question, choice_question, score_question,
)
# An ordered user message (text and image parts in a fixed order, every route)
from .llm_services import OrderedParts

# Define what's exported
__all__ = [
    "CLAUDE_API_ALLOW_ENV",
    "ClaudeAPINotAllowed",
    "claude_api_allowed",
    "is_claude_model",
    "PRC_ENDPOINTS_ALLOW_ENV",
    "PRCEndpointNotAllowed",
    "is_prc_route",
    "prc_endpoints_allowed",
    # Default usage record (caller-registered callback)
    'usage_callback',
    'set_usage_callback',
    # Configuration (YAML defaults + per-project override)
    'config',
    # Run spend cap
    'SpendStatus',
    'spend_status',
    'max_usd_per_run',
    'reset_run_spend',
    'SpendCapExceededError',
    # Route availability
    'RouteStatus',
    'RegistryRouteResolver',
    'logical_models',
    'route_models',
    'routes_for',
    'route_status',
    'route_statuses',
    'usable_routes',
    # Models and enums
    'LLMModel',
    'Provider',
    'ModelQuirk',

    # Base and factory
    'BaseLLMService',
    'UsageStats',
    'LLMServiceFactory',

    # Account status (credit balance) + pure spend math
    'AccountStatus',
    'burn_rate',
    'days_to_empty',

    # Mechanism-error helpers (transport-failure sentinel strings)
    'is_mechanism_error',
    'make_mechanism_error',
    'strip_mechanism_error',

    # Empty output (a successful call with no visible text, reason attached)
    'EmptyOutput',
    'is_empty_output',
    'empty_output_reason',
    'TruncatedOutput',
    'is_truncated_output',
    'truncation_reason',

    # Exceptions
    'FatalModelError',
    'AccountFatalError',
    'InvalidCredentialError',
    'CreditsExhaustedError',

    # Concrete services (one per serving route)
    'OpenAIService',
    'DeepSeekService',
    'ZAIService',
    'XAIService',
    'MoonshotService',
    'OpenRouterService',
    'ClaudeService',
    'GoogleService',
    'LocalLMService',
    'SlurmClusterService',
    'BedrockService',
    'TypeSafeService',

    # Typed evaluation (TypeSafe Jev)
    'Evaluation',
    'NoulAnswer',
    'ChoiceAnswer',
    'ScoreAnswer',
    'noul_question',
    'choice_question',
    'score_question',
    'RetentionPolicyError',

    # Ordered user message (message slot of a conversation)
    'OrderedParts',

    # Version
    '__version__'
]
