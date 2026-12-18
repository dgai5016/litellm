import asyncio
import contextlib
import json
import logging
import math
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from functools import lru_cache
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    TypeVar,
    overload,
    runtime_checkable,
)
from urllib.parse import urlparse

import anyio
import httpx
import orjson
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette.types import Receive, Scope, Send

import litellm
from litellm._logging import redact_internal_details_from_client_message, verbose_proxy_logger
from litellm._uuid import uuid
from litellm.anthropic_interface.exceptions import AnthropicErrorSseFrame, anthropic_error_sse_frame
from litellm.constants import (
    DD_TRACER_STREAMING_CHUNK_YIELD_RESOURCE,
    DEFAULT_MAX_RECURSE_DEPTH,
    LITELLM_DETAILED_TIMING,
    LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
    MAX_LITELLM_CALL_ID_LENGTH,
    MAX_PAYLOAD_SIZE_FOR_DEBUG_LOG,
    NON_INFERENCE_CALL_TYPES,
    RETURN_RAW_MODEL_NAME_METADATA_KEY,
    STREAM_SSE_DATA_PREFIX,
    STREAM_SSE_KEEPALIVE_PING_BYTES,
    UNSAFE_PROXY_RESPONSE_HEADERS,
)
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.bug_report import (
    allowlisted,
    bug_report_notice,
    should_report_bug,
    strip_bug_report_notice,
)
from litellm.litellm_core_utils.core_helpers import (
    get_or_create_metadata_bucket,
    independent_snapshot,
    is_expected_client_error,
    redact_nested_match_and_regex_keys,
)
from litellm.litellm_core_utils.dd_tracing import NullTracer, tracer
from litellm.litellm_core_utils.get_supported_openai_params import (
    get_supported_openai_params,
)
from litellm.litellm_core_utils.internal_call_metadata import is_unbilled_non_inference_call_from_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import guardrail_information_cost
from litellm.litellm_core_utils.llm_response_utils.get_headers import (
    get_response_headers,
)
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.served_output_texts import (
    record_served_output_texts,
    served_output_texts,
)
from litellm.litellm_core_utils.streaming_handler import (
    backfill_missing_cache_usage_fields,
)
from litellm.proxy._types import LiteLLMRoutes, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    can_key_call_resolved_model,
    request_skips_budget_checks,
    tag_max_budget_check_for_tags,
)
from litellm.proxy.auth.auth_utils import check_response_size_is_safe, get_request_route
from litellm.proxy.bug_report_config import build_proxy_bug_report
from litellm.proxy.common_utils.callback_utils import (
    get_logging_caching_headers,
    get_remaining_tokens_and_requests_from_request_data,
)
from litellm.proxy.common_utils.error_body_call_id import JSON_OBJECT, error_body_call_id, with_call_id
from litellm.proxy.common_utils.http_parsing_utils import (
    get_client_requested_model,
    get_tags_from_request_body,
)
from litellm.proxy.common_utils.openai_error_payload import (
    LITELLM_CALL_ID_HEADER,
    attribute_of,
    error_status_code,
    openai_error_param,
    openai_error_type,
)
from litellm.proxy.common_utils.sse_keepalive import (
    SSE_COMMENT_PING_BYTES,
    SSE_STREAM_START_TAIL,
    advance_sse_tail,
    coerce_keepalive_interval,
    resolve_ttft_keepalive_interval,
    seal_open_sse_frame,
    wrap_sse_stream_with_keepalive_pings,
)
from litellm.proxy.dd_span_tagger import DDSpanTagger
from litellm.proxy.guardrails.auto_router_compression import arm_pre_call as _arm_auto_router_compression
from litellm.proxy.native_compaction import with_proxy_compaction_executor
from litellm.proxy.route_llm_request import route_request
from litellm.proxy.utils import ProxyLogging, _check_and_merge_model_level_guardrails
from litellm.router import Router
from litellm.router_utils.add_retry_fallback_headers import get_hidden_params_dict
from litellm.router_utils.common_utils import resolve_model_group_alias
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.router import RouterRateLimitError
from litellm.types.router_weights import validate_router_weights

_LateResponseT = TypeVar("_LateResponseT", bound=Response)
_LlmCallT = TypeVar("_LlmCallT")

KNOWN_PROXY_ROUTES: Final = frozenset(
    route for member in LiteLLMRoutes for route in member.value if route.startswith("/")
)

ProxyRouteType: TypeAlias = Literal[
    "acompletion",
    "aembedding",
    "aresponses",
    "_arealtime",
    "_aresponses_websocket",
    "acreate_realtime_client_secret",
    "arealtime_calls",
    "aget_responses",
    "adelete_responses",
    "acancel_responses",
    "acompact_responses",
    "acreate_batch",
    "aretrieve_batch",
    "alist_batches",
    "acancel_batch",
    "afile_content",
    "afile_retrieve",
    "afile_delete",
    "atext_completion",
    "acreate_fine_tuning_job",
    "acancel_fine_tuning_job",
    "alist_fine_tuning_jobs",
    "aretrieve_fine_tuning_job",
    "alist_input_items",
    "aimage_edit",
    "agenerate_content",
    "agenerate_content_stream",
    "allm_passthrough_route",
    "avector_store_search",
    "avector_store_create",
    "avector_store_retrieve",
    "avector_store_list",
    "avector_store_update",
    "avector_store_delete",
    "avector_store_file_create",
    "avector_store_file_list",
    "avector_store_file_retrieve",
    "avector_store_file_content",
    "avector_store_file_update",
    "avector_store_file_delete",
    "aocr",
    "asearch",
    "avideo_generation",
    "avideo_list",
    "avideo_status",
    "avideo_content",
    "avideo_remix",
    "avideo_create_character",
    "avideo_get_character",
    "avideo_edit",
    "avideo_extension",
    "acreate_container",
    "alist_containers",
    "aingest",
    "aretrieve_container",
    "adelete_container",
    "aupload_container_file",
    "alist_container_files",
    "aretrieve_container_file",
    "adelete_container_file",
    "aretrieve_container_file_content",
    "acreate_skill",
    "alist_skills",
    "aget_skill",
    "adelete_skill",
    "anthropic_messages",
    "acreate_interaction",
    "aget_interaction",
    "adelete_interaction",
    "acancel_interaction",
    "acreate_agent",
    "alist_agents",
    "aget_agent",
    "adelete_agent",
    "alist_agent_versions",
    "asend_message",
    "call_mcp_tool",
    "acreate_eval",
    "alist_evals",
    "aget_eval",
    "aupdate_eval",
    "adelete_eval",
    "acancel_eval",
    "acreate_run",
    "alist_runs",
    "aget_run",
    "acancel_run",
    "adelete_run",
]
from litellm.llms.anthropic.chat.transformation import AnthropicConfig

# Type alias for streaming chunk serializer (chunk after hooks + cost injection -> wire format)
StreamChunkSerializer = Callable[[object], str]
# Type alias for streaming error serializer (ProxyException -> wire format)
StreamErrorSerializer = Callable[[ProxyException], str]

if TYPE_CHECKING:
    from litellm.proxy.proxy_server import ProxyConfig as _ProxyConfig

    ProxyConfig = _ProxyConfig
else:
    ProxyConfig = Any
from litellm.proxy.anthropic_endpoints.streaming_model_restamp import (
    AnthropicStreamModelRestamper,
)
from litellm.proxy.litellm_pre_call_utils import (
    add_litellm_data_to_request,
    refresh_proxy_server_request_body_snapshot,
    reject_url_valued_destination,
)
from litellm.proxy.policy_engine.response_retrieval import attach_post_call_pipelines_to_retrieval
from litellm.types.utils import (
    ModelResponse,
    ModelResponseStream,
    StandardLoggingPayloadErrorInformation,
    Usage,
)

# Datadog streaming spans are a no-op when ddtrace is not enabled, but the
# ``with tracer.trace(...)`` context manager still allocates a NullSpan and
# runs __enter__/__exit__ for every streamed chunk. Resolve once at import so
# the per-chunk hot path can skip the context manager entirely when tracing
# is off (the default).
_DD_STREAMING_TRACE_ENABLED: Final = not isinstance(tracer, NullTracer)


_CLIENT_DISCONNECTED_ERROR_INFORMATION: Final[StandardLoggingPayloadErrorInformation] = {
    "error_code": str(LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED),
    "error_message": "Client disconnected the request",
    "error_class": "ClientDisconnected",
}


def _withheld_provider_output(response: object) -> bool:
    return getattr(response, "has_buffered_provider_output", False) is True


def resolve_litellm_call_id(client_call_id: str | None) -> str:
    if client_call_id is not None and 0 < len(client_call_id) <= MAX_LITELLM_CALL_ID_LENGTH:
        return client_call_id
    return str(uuid.uuid4())


def _should_return_raw_model_name(request_data: dict[str, object]) -> bool:
    return any(
        isinstance(metadata, dict) and metadata.get(RETURN_RAW_MODEL_NAME_METADATA_KEY) is True
        for metadata in (request_data.get("metadata"), request_data.get("litellm_metadata"))
    )


def _apply_client_disconnect_metadata(target_metadata: dict[str, object] | None) -> None:
    if target_metadata is None:
        return
    target_metadata["client_disconnected"] = True
    target_metadata["error_information"] = dict(_CLIENT_DISCONNECTED_ERROR_INFORMATION)


async def _record_streaming_client_disconnect_if_needed(
    request: Request | None,
    request_data: dict,
    client_disconnected: bool = False,
) -> bool:
    if not client_disconnected:
        if request is None:
            return False
        try:
            disconnected: Final = await request.is_disconnected()
        except Exception:  # noqa: BLE001
            return False
        if not disconnected:
            return False

    logging_obj: Final = request_data.get("litellm_logging_obj")
    if logging_obj is not None:
        litellm_params: Final = logging_obj.model_call_details.setdefault("litellm_params", {})
        _lp_metadata = litellm_params.get("metadata")
        if _lp_metadata is None:
            _lp_metadata = {}
            litellm_params["metadata"] = _lp_metadata
        _apply_client_disconnect_metadata(_lp_metadata)

        _mcd_metadata = logging_obj.model_call_details.get("metadata")
        if _mcd_metadata is None:
            _mcd_metadata = {}
            logging_obj.model_call_details["metadata"] = _mcd_metadata
        _apply_client_disconnect_metadata(_mcd_metadata)

    _rd_metadata = request_data.get("metadata")
    if _rd_metadata is None:
        _rd_metadata = {}
        request_data["metadata"] = _rd_metadata
    _apply_client_disconnect_metadata(_rd_metadata)

    _rd_litellm_params = request_data.get("litellm_params")
    if _rd_litellm_params is None:
        _rd_litellm_params = {}
        request_data["litellm_params"] = _rd_litellm_params
    _rd_lp_metadata = _rd_litellm_params.get("metadata")
    if _rd_lp_metadata is None:
        _rd_lp_metadata = {}
        _rd_litellm_params["metadata"] = _rd_lp_metadata
    _apply_client_disconnect_metadata(_rd_lp_metadata)

    verbose_proxy_logger.debug(
        "Recorded streaming client disconnect with error_code=499 for litellm_call_id=%s",
        request_data.get("litellm_call_id"),
    )
    return True


def _deferred_stream_logging_is_armed(request_data: dict) -> bool:
    logging_obj: Final = request_data.get("litellm_logging_obj")
    if logging_obj is None:
        return False
    return (
        getattr(logging_obj, "_on_deferred_stream_complete", None) is not None
        and getattr(logging_obj, "_deferred_stream_complete_args", None) is not None
    )


def _assembled_model_came_from_a_later_chunk(chunks: Sequence[object], assembled_model: object) -> bool:
    """Report whether stream_chunk_builder picked a model the first chunk did not carry.

    Azure Model Router puts the routed model on the chunks after the first one, and the
    proxy deliberately leaves those chunks unrestamped so the builder can recover it.

    A stored chunk that carries usage is a pre-restamp copy of the one the proxy saw, so
    an alias-restamped stream reaches the builder with the same shape: a first chunk that
    disagrees with the rest. Those two are only told apart by what the client asked for.
    """
    first_chunk: Final = chunks[0]
    first_chunk_model: Final = (
        first_chunk.get("model") if isinstance(first_chunk, dict) else getattr(first_chunk, "model", None)
    )
    return (
        isinstance(first_chunk_model, str)
        and isinstance(assembled_model, str)
        and bool(assembled_model)
        and assembled_model != first_chunk_model
    )


def _assembled_model_is_the_name_the_client_asked_for(
    request_data: Mapping[str, object],
    assembled_model: object,
) -> bool:
    """Report whether the assembled model is the public name the proxy stamps onto chunks.

    That stamp is what leaves an unpriced alias on the partial response, so the deployment's
    own model has to go back on before the row is costed. Pre-call processing rewrites
    `request_data["model"]` for aliasing and routing, so the client's own name wins when it
    is there, in the same order the proxy picks the name it stamps.
    """
    client_requested_model: Final = request_data.get("_litellm_client_requested_model")
    stamped_model: Final = (
        client_requested_model if isinstance(client_requested_model, str) else request_data.get("model")
    )
    return isinstance(stamped_model, str) and assembled_model == stamped_model


async def _bill_partial_streamed_spend_on_disconnect(request_data: dict, response: object) -> bool:
    """
    A client disconnect throws GeneratorExit/CancelledError into the streaming
    generator, so neither the success nor the failure logging callback fires
    and the chunks already streamed (plus any sub-call cost folded into the
    logging object) would never reach spend tracking. Assemble the partial
    response from the wrapper's collected chunks and dispatch success logging
    for it; dispatch_success_handlers dedups against a natural end-of-stream
    dispatch via has_dispatched_final_stream_success.

    Awaited directly by the shielded cleanup rather than scheduled with
    create_task: the client is already gone so the extra latency is harmless,
    and an unrooted task could be garbage-collected before it bills.

    Returns True when a disconnect-time success event owns the request's
    max_parallel_requests slot release (one was dispatched here, or one had
    already been dispatched for this stream), so the caller can skip the
    explicit slot release and avoid a double release. Returns False when no
    success event fired (logging disabled, nothing streamed, or assembly
    failed) and the caller must release the slot itself.
    """
    if litellm.disable_streaming_logging is True:
        return False
    logging_obj: Final = request_data.get("litellm_logging_obj")
    if not isinstance(logging_obj, LiteLLMLoggingObj):
        return False
    if logging_obj.model_call_details.get("has_dispatched_final_stream_success"):
        # A natural end-of-stream success event already fired and released the
        # slot; do not bill again, and let the caller skip the slot release.
        return True
    chunks: Final[object] = getattr(response, "chunks", None)
    if not isinstance(chunks, list) or not chunks:
        return False
    verbose_proxy_logger.debug(
        "Billing partial streamed spend for %s chunks after client disconnect, litellm_call_id=%s",
        len(chunks),
        request_data.get("litellm_call_id"),
    )
    messages: Final[object] = getattr(response, "messages", None)
    try:
        partial_response: Final = litellm.stream_chunk_builder(
            chunks=chunks,
            messages=messages if isinstance(messages, list) else None,
            logging_obj=logging_obj,
        )
    except Exception as e:  # noqa: BLE001  # partial billing is best-effort; never break stream teardown
        verbose_proxy_logger.debug("Failed to assemble partial streamed response for disconnect billing: %s", e)
        return False
    if partial_response is None:
        return False
    wrapper_model: Final = getattr(response, "model", None)
    builder_recovered_the_routed_model: Final = _assembled_model_came_from_a_later_chunk(
        chunks, partial_response.model
    ) and not _assembled_model_is_the_name_the_client_asked_for(request_data, partial_response.model)
    if isinstance(wrapper_model, str) and wrapper_model and not builder_recovered_the_routed_model:
        partial_response.model = wrapper_model
    partial_usage: Final = getattr(partial_response, "usage", None)
    if isinstance(partial_usage, Usage):
        backfill_missing_cache_usage_fields(partial_usage)
    try:
        await logging_obj.dispatch_success_handlers(
            partial_response,
            cache_hit=False,
            start_time=None,
            end_time=None,
            prefer_async_handlers=True,
        )
    except Exception as e:  # noqa: BLE001  # partial billing is best-effort; never break stream teardown
        verbose_proxy_logger.debug("Failed to dispatch disconnect billing event: %s", e)
        return False
    return True


async def _cancel_pending_gather_tasks(tasks: Sequence["asyncio.Task[object]"]) -> None:
    pending_tasks: Final = [task for task in tasks if not task.done()]
    for task in pending_tasks:
        task.cancel()
    for task in pending_tasks:
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass


@lru_cache(maxsize=512)
def _litellm_model_supports_stream_options(litellm_model: str) -> bool:
    try:
        supported_params: Final = get_supported_openai_params(model=litellm_model)
    except Exception:  # noqa: BLE001  # unmapped or malformed model strings must disable injection, not fail the request
        return False
    return supported_params is not None and "stream_options" in supported_params


def _model_deployments_support_stream_options(
    model: object,
    llm_router: Router | None,
    team_id: str | None,
) -> bool:
    if not isinstance(model, str):
        return False
    deployment_models: Final = (
        llm_router.resolved_litellm_models(model, team_id=team_id) if llm_router is not None else ()
    )
    candidate_models: Final = deployment_models if deployment_models else (model,)
    return all(_litellm_model_supports_stream_options(m) for m in candidate_models)


def _stream_usage_tracking_updates(
    data: Mapping[str, object],
    general_settings: Mapping[str, object],
    route_type: str,
    supports_stream_options: Callable[[], bool],
) -> Mapping[str, object]:
    scrub: Final = {"_litellm_strip_stream_usage": False} if "_litellm_strip_stream_usage" in data else {}
    if data.get("stream", False) is not True:
        return scrub
    always_include: Final = general_settings.get("always_include_stream_usage")
    stream_options: Final = data.get("stream_options")
    if always_include is True:
        if "stream_options" not in data:
            return {**scrub, "stream_options": {"include_usage": True}}
        if isinstance(stream_options, dict) and "include_usage" not in stream_options:
            return {**scrub, "stream_options": {**stream_options, "include_usage": True}}
        return scrub
    if always_include is False or route_type != "acompletion":
        return scrub
    if isinstance(stream_options, dict) and stream_options.get("include_usage") is True:
        return scrub
    if not supports_stream_options():
        return scrub
    merged_stream_options: Final = {**stream_options} if isinstance(stream_options, dict) else {}
    return {
        "stream_options": {**merged_stream_options, "include_usage": True},
        "_litellm_strip_stream_usage": True,
    }


class _UpstreamHttpResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> httpx.Headers: ...

    async def aread(self) -> bytes: ...


def _as_upstream_response(response: _UpstreamHttpResponse) -> _UpstreamHttpResponse:
    return response


class _ReadsHeaderValues(Protocol):
    def get(self, key: str, default: str = "") -> str: ...


def _as_header_reader(headers: _ReadsHeaderValues) -> _ReadsHeaderValues:
    return headers


class _DispatchesSuccessHandlers(Protocol):
    async def dispatch_success_handlers(
        self,
        result: object = None,
        start_time: object = None,
        end_time: object = None,
        cache_hit: object = None,
        prefer_async_handlers: bool = False,
    ) -> None: ...


def _as_success_dispatcher(logging_obj: _DispatchesSuccessHandlers) -> _DispatchesSuccessHandlers:
    return logging_obj


def serialize_http_exception_detail(
    detail: object,
) -> tuple[str, dict | None]:
    """
    Convert an HTTPException.detail value into (message, structured_fields)
    for ProxyException / SSE error frames.

    Dict-detail HTTPExceptions raised by guardrails were previously str()-mangled
    into a Python repr blob, producing unparseable error responses on both the
    streaming and non-streaming proxy surfaces. This helper extracts a clean
    human-readable message while preserving the full payload as structured
    fields, so the dominant guardrail shapes (`{"error": "..."}` flat and
    `{"error": {"message": "..."}}` nested) both round-trip cleanly.
    """
    if isinstance(detail, str):
        return detail, None
    if isinstance(detail, dict):
        err: Final = detail.get("error")
        if isinstance(err, str):
            return err, detail
        if isinstance(err, dict):
            nested_msg: Final = err.get("message")
            if isinstance(nested_msg, str):
                return nested_msg, detail
        msg: Final = detail.get("message")
        if isinstance(msg, str):
            return msg, detail
        return json.dumps(detail), detail
    return str(detail), None


def proxy_exception_from_http_exception(exc: HTTPException, headers: dict[str, str]) -> ProxyException:
    raw_detail: Final = attribute_of(exc, "detail", str(exc))
    message, structured_fields = serialize_http_exception_detail(raw_detail)
    existing_fields: Final = getattr(exc, "provider_specific_fields", None) or {}
    merged_fields: Final = {**existing_fields, **structured_fields} if structured_fields else (existing_fields or None)
    error_status: Final = error_status_code(exc, status.HTTP_400_BAD_REQUEST)
    return ProxyException(
        message=message,
        type=openai_error_type(exc, error_status),
        param=openai_error_param(exc),
        code=error_status,
        provider_specific_fields=merged_fields,
        headers=headers,
    )


def _collect_response_file_search_vector_store_ids(data: Mapping[str, object]) -> set[str]:
    vector_store_ids: Final[set[str]] = set()
    tools: Final = data.get("tools")
    if not isinstance(tools, list):
        return vector_store_ids

    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "file_search":
            continue
        ids = tool.get("vector_store_ids") or []
        if not isinstance(ids, list):
            raise HTTPException(
                status_code=400,
                detail={"error": "file_search.vector_store_ids must be a list of strings"},
            )
        for vector_store_id in ids:
            if not isinstance(vector_store_id, str) or not vector_store_id:
                raise HTTPException(
                    status_code=400,
                    detail={"error": "file_search.vector_store_ids must be a list of strings"},
                )
            vector_store_ids.add(vector_store_id)

    return vector_store_ids


async def _authorize_response_file_search_vector_stores(
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    vector_store_ids: Final = _collect_response_file_search_vector_store_ids(data)
    if not vector_store_ids:
        return

    from litellm.proxy.vector_store_endpoints.utils import (
        assert_user_can_access_vector_store_id,
    )

    for vector_store_id in sorted(vector_store_ids):
        await assert_user_can_access_vector_store_id(
            vector_store_id=vector_store_id,
            user_api_key_dict=user_api_key_dict,
        )


async def _resolve_per_request_model_group_alias(
    requested_model: object,
    router_settings: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router,
) -> str | None:
    """
    Resolve ``router_settings.model_group_alias`` coming from a key or team.

    The Router only ever resolves aliases from its own instance attribute, which
    holds the global config map and is shared across requests, so a per-request
    map has to be applied here instead of being forwarded to the Router.

    Auth already rewrote the body through this map for LLM API routes, so this is
    a fallback for callers that skipped it; the target is authorized in its own
    right before the rewrite, so a key that may not call it gets the usual 403.

    Returns the target model group, or None when no alias applies.
    """
    if not isinstance(requested_model, str):
        return None
    target: Final = resolve_model_group_alias(router_settings.get("model_group_alias"), requested_model)
    if target is None or target == requested_model:
        return None
    await can_key_call_resolved_model(
        model=target,
        llm_model_list=llm_router.model_list,
        valid_token=user_api_key_dict,
        llm_router=llm_router,
    )
    return target


_REQUEST_MODEL: Final[TypeAdapter[str | list[str] | None]] = TypeAdapter(str | list[str] | None)


def _request_model(data: Mapping[str, object]) -> str | list[str] | None:
    try:
        return _REQUEST_MODEL.validate_python(data.get("model"), strict=True)
    except ValidationError:
        return None


async def _enforce_guardrail_added_tag_budgets(
    data: Mapping[str, object],
    tags_before_guardrails: frozenset[str],
    route: str,
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
) -> None:
    added_tags: Final = tuple(
        tag for tag in get_tags_from_request_body(request_body=data) if tag not in tags_before_guardrails
    )
    if not added_tags or request_skips_budget_checks(route=route, model=_request_model(data), llm_router=llm_router):
        return
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    try:
        await tag_max_budget_check_for_tags(
            tags=added_tags,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            valid_token=user_api_key_dict,
        )
    except litellm.BudgetExceededError as e:
        raise ProxyException(
            message=e.message,
            type=ProxyErrorTypes.budget_exceeded,
            param=None,
            code=e.status_code,
        ) from e


async def _parse_event_data_for_error(event_line: str | bytes) -> int | None:
    """Parses an event line and returns an error code if present, else None."""
    event_line = event_line.decode("utf-8") if isinstance(event_line, bytes) else event_line
    if event_line.startswith("data: "):
        json_str: Final = event_line[len("data: ") :].strip()
        if not json_str or json_str == "[DONE]":  # handle empty data or [DONE] message
            return None
        try:
            data: Final[object] = orjson.loads(json_str)
            if isinstance(data, dict) and "error" in data and isinstance(data["error"], dict):
                error_code_raw: Final = data["error"].get("code")
                error_code: int | None = None

                if isinstance(error_code_raw, int):
                    error_code = error_code_raw
                elif isinstance(error_code_raw, str):
                    try:
                        error_code = int(error_code_raw)
                    except ValueError:
                        verbose_proxy_logger.warning(
                            "Error code is a string but not a valid integer: %s", error_code_raw
                        )
                        # Not a valid integer string, treat as if no valid code was found for this check

                # Ensure error_code is a valid HTTP status code
                if error_code is not None and 100 <= error_code <= 599:
                    return error_code
                elif error_code_raw is not None:  # Log if original code was present but not valid
                    verbose_proxy_logger.warning("Error has invalid or non-convertible code: %s", error_code_raw)
        except (orjson.JSONDecodeError, json.JSONDecodeError):
            # not a known error chunk
            pass
    return None


def _extract_error_from_sse_chunk(event_line: str | bytes) -> dict:
    """
    Extract error dictionary from SSE format chunk.

    Args:
        event_line: SSE format event line, e.g. "data: {"error": {...}}\n\n"

    Returns:
        Error dictionary in OpenAI API format
    """
    event_line = event_line.decode("utf-8") if isinstance(event_line, bytes) else event_line

    # Default error format
    default_error: Final = {
        "message": "Unknown error",
        "type": "internal_server_error",
        "param": None,
        "code": "500",
    }

    if event_line.startswith("data: "):
        json_str: Final = event_line[len("data: ") :].strip()
        if not json_str or json_str == "[DONE]":
            return default_error

        try:
            data: Final[object] = orjson.loads(json_str)
            if isinstance(data, dict) and "error" in data:
                error_obj: Final = data["error"]
                if isinstance(error_obj, dict):
                    return error_obj
        except (orjson.JSONDecodeError, json.JSONDecodeError):
            pass

    return default_error


class _UpstreamClosingStreamingResponse(StreamingResponse):
    """StreamingResponse that always closes its body iterator and the wrapped
    upstream generator.

    When the client disconnects mid-stream, Starlette abandons the body
    iterator without calling aclose(), leaving the upstream LLM connection
    open until garbage collection; the backend (e.g. vLLM) keeps generating
    into a dead pipe. The upstream generator is closed directly (not via the
    body iterator) because aclose() on a never-started generator skips its
    body, so a cascade through it would be a no-op if the client disconnects
    before the first chunk is sent.
    """

    def __init__(
        self,
        content: AsyncGenerator[str, None],
        *,
        media_type: str | None = None,
        headers: Mapping[str, str] | None = None,
        status_code: int = status.HTTP_200_OK,
        upstream_generator: AsyncGenerator[str, None] | None = None,
    ) -> None:
        super().__init__(content, status_code=status_code, headers=headers, media_type=media_type)
        self._upstream_generator = upstream_generator

    @property
    def upstream_generator(self) -> AsyncGenerator[str, None] | None:
        """The upstream LLM stream, for a caller that has to run this response's cleanup itself."""
        return self._upstream_generator

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                for target in (self.body_iterator, self._upstream_generator):
                    aclose = getattr(target, "aclose", None)
                    if aclose is None:
                        continue
                    try:
                        await aclose()
                    except BaseException as e:
                        verbose_proxy_logger.debug("error closing streaming generator: %s", e)


class _ClientDisconnectedBeforeFirstChunk(Exception):
    """Client went away during create_response's first-chunk buffering window.

    The upstream LLM stream has already been closed by the time this is raised.
    """


async def _wait_for_http_disconnect(request: Request) -> None:
    try:
        while True:
            message = await request.receive()
            if message.get("type") == "http.disconnect":
                return
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        verbose_proxy_logger.warning(
            "create_response: request.receive() raised %s; first-chunk disconnect monitoring disabled for this request",
            exc,
        )
        # A receive() failure must not masquerade as a disconnect.
        await asyncio.Event().wait()


async def _buffer_first_chunk_honoring_disconnect(
    generator: AsyncGenerator[str, None],
    request: Request | None,
) -> str:
    """Fetch the first streamed chunk, cancelling the upstream LLM call if the
    client disconnects before it arrives.

    create_response buffers the first chunk to detect error-only streams before
    handing the StreamingResponse to Starlette, which only begins listening for
    client disconnects once it is serving that response. A disconnect during a
    long time-to-first-token would otherwise leave the upstream call running
    until the request timeout (LIT-3568). Cancelling the fetch propagates into
    async_streaming_data_generator, whose finally block records the 499 and
    closes the upstream stream.
    """
    if request is None:
        return await generator.__anext__()

    chunk_task: Final[asyncio.Task[str]] = asyncio.ensure_future(generator.__anext__())
    disconnect_task: Final[asyncio.Task[None]] = asyncio.ensure_future(_wait_for_http_disconnect(request))
    try:
        await asyncio.wait({chunk_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED)
        # A completed disconnect_task has already consumed the http.disconnect
        # message, so Starlette's later listen_for_disconnect would never see it.
        # Take the cancellation path whenever a disconnect was observed, even if
        # the first chunk landed in the same scheduler turn.
        disconnect_observed: Final = disconnect_task.done()
    finally:
        disconnect_task.cancel()
        try:
            await disconnect_task
        except BaseException:  # noqa: BLE001
            pass

    if not disconnect_observed and chunk_task.done() and not chunk_task.cancelled():
        return chunk_task.result()

    chunk_task.cancel()
    with anyio.CancelScope(shield=True):
        try:
            await chunk_task
        except BaseException:  # noqa: BLE001
            pass
        try:
            await generator.aclose()
        except BaseException as exc:  # noqa: BLE001
            verbose_proxy_logger.debug("create_response: error closing generator on disconnect: %s", exc)
    verbose_proxy_logger.info("create_response: client disconnected before first chunk, upstream LLM request cancelled")
    raise _ClientDisconnectedBeforeFirstChunk()


def sse_error_payload(exc: BaseException) -> tuple[int, Mapping[str, object]]:
    """Build the ProxyException-shaped ``{"error": ...}`` body used in SSE error frames.

    Matches ``ProxyException.to_dict()`` so streaming and non-streaming error frames
    are byte-identical.
    """
    # Preserve status code from HTTPException (e.g. guardrail blocks)
    error_status: Final = error_status_code(exc, status.HTTP_500_INTERNAL_SERVER_ERROR)
    raw_detail: Final = attribute_of(exc, "detail", "Error processing stream start")
    message, structured_fields = serialize_http_exception_detail(raw_detail)

    existing_fields: Final = getattr(exc, "provider_specific_fields", None) or {}
    merged_fields: Final = {**existing_fields, **structured_fields} if structured_fields else (existing_fields or None)

    error_obj: Final = {
        "message": message,
        "type": openai_error_type(exc, error_status),
        "param": openai_error_param(exc),
        "code": str(error_status),
    }
    if not merged_fields:
        return error_status, error_obj
    return error_status, {**error_obj, "provider_specific_fields": merged_fields}


def _sse_error_frames(error_obj: Mapping[str, object]) -> tuple[str, str]:
    """The two frames an SSE stream ends with once it can no longer raise."""
    return f"data: {json.dumps({'error': error_obj})}\n\n", "data: [DONE]\n\n"


def _sse_stream_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    """`headers` plus the two that stop reverse proxies from buffering SSE (issue #28384)."""
    return MappingProxyType({**headers, **_TTFT_KEEPALIVE_HEADERS})


async def _resolve_stream_headers(
    headers: Mapping[str, str], refresh_headers: Callable[[], Awaitable[Mapping[str, str]]] | None
) -> Mapping[str, str]:
    if refresh_headers is None:
        return headers
    try:
        return await refresh_headers()
    except Exception as e:  # noqa: BLE001  # a stream whose first chunk is already paid for must not fail over its headers
        verbose_proxy_logger.exception("Error refreshing streaming response headers: %s", e)
        return headers


_NO_GENERAL_SETTINGS: Final[Mapping[str, object]] = MappingProxyType({})


async def create_response(
    generator: AsyncGenerator[str, None],
    media_type: str,
    headers: Mapping[str, str],
    default_status_code: int = status.HTTP_200_OK,
    request: Request | None = None,
    refresh_headers: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
    general_settings: Mapping[str, object] = _NO_GENERAL_SETTINGS,
) -> StreamingResponse | JSONResponse:
    """
    Create streaming response, checking if the first chunk is an error.
    If the first chunk is an error, return a standard JSON error response.
    Otherwise, return StreamingResponse and stream all content.

    ``refresh_headers`` is consulted once the first chunk has been buffered, for
    callers whose headers can only be known then. ``general_settings`` decides whether
    the first-chunk error body also carries the ``x-litellm-call-id`` header's value.
    """
    first_chunk_value: str | None = None
    final_status_code = default_status_code

    try:
        # Handle coroutine that returns a generator
        if asyncio.iscoroutine(generator):
            generator = await generator

        # Now get the first chunk from the actual generator
        first_chunk_value = await _buffer_first_chunk_honoring_disconnect(generator, request)
        resolved_headers: Final = await _resolve_stream_headers(headers, refresh_headers)

        if isinstance(first_chunk_value, AnthropicErrorSseFrame):
            with contextlib.suppress(Exception):
                await generator.aclose()
            return JSONResponse(
                status_code=first_chunk_value.status_code,
                content=first_chunk_value.json_body(
                    error_body_call_id(general_settings, resolved_headers.get(LITELLM_CALL_ID_HEADER))
                ),
                headers=resolved_headers,
            )

        if first_chunk_value is not None:
            try:
                error_code_from_chunk: Final = await _parse_event_data_for_error(first_chunk_value)
                if error_code_from_chunk is not None:
                    # First chunk is an error, stream hasn't really started yet
                    # Should return standard JSON error response instead of SSE format
                    final_status_code = error_code_from_chunk
                    verbose_proxy_logger.debug(
                        "Error detected in first stream chunk. Returning JSON error response with status code: %s",
                        final_status_code,
                    )

                    # Parse error content
                    error_dict: Final = with_call_id(
                        JSON_OBJECT.validate_python(_extract_error_from_sse_chunk(first_chunk_value)),
                        error_body_call_id(general_settings, resolved_headers.get(LITELLM_CALL_ID_HEADER)),
                    )

                    # Consume and close generator (avoid resource leak)
                    try:
                        await generator.aclose()
                    except Exception:
                        pass

                    # Return JSON format error response
                    return JSONResponse(
                        status_code=final_status_code,
                        content={"error": error_dict},
                        headers=resolved_headers,
                    )
            except Exception as e:
                verbose_proxy_logger.debug("Error parsing first chunk value: %s", e)

    except _ClientDisconnectedBeforeFirstChunk:
        # Client vanished during the time-to-first-token wait; the upstream
        # stream is already closed. Return a 499 the (now-gone) client never reads.
        return JSONResponse(
            status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
            content={
                "error": {
                    "message": _CLIENT_DISCONNECT_DETAIL,
                    "type": "client_disconnect",
                    "param": None,
                    "code": str(LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED),
                }
            },
            headers=headers,
        )
    except StopAsyncIteration:
        # Generator was empty. Default status
        async def empty_gen() -> AsyncGenerator[str, None]:
            if False:
                yield

        return StreamingResponse(
            empty_gen(),
            media_type=media_type,
            headers=_sse_stream_headers(await _resolve_stream_headers(headers, refresh_headers)),
            status_code=default_status_code,
        )
    except Exception as e:
        # Unexpected error consuming first chunk.
        verbose_proxy_logger.exception("Error consuming first chunk from generator: %s", e)

        error_status, error_obj = sse_error_payload(e)

        async def error_gen_message() -> AsyncGenerator[str, None]:
            for frame in _sse_error_frames(error_obj):
                yield frame

        return StreamingResponse(
            error_gen_message(),
            media_type=media_type,
            headers=_sse_stream_headers(await _resolve_stream_headers(headers, refresh_headers)),
            status_code=error_status,
        )

    async def combined_generator() -> AsyncGenerator[str, None]:
        if not _DD_STREAMING_TRACE_ENABLED:
            # Fast path: no per-chunk span object / context-manager overhead.
            if first_chunk_value is not None:
                yield first_chunk_value
            async for chunk in generator:
                yield chunk
            return
        if first_chunk_value is not None:
            with tracer.trace(DD_TRACER_STREAMING_CHUNK_YIELD_RESOURCE):
                yield first_chunk_value
        async for chunk in generator:
            with tracer.trace(DD_TRACER_STREAMING_CHUNK_YIELD_RESOURCE):
                yield chunk

    return _UpstreamClosingStreamingResponse(
        combined_generator(),
        media_type=media_type,
        headers=_sse_stream_headers(resolved_headers),
        status_code=final_status_code,
        upstream_generator=generator,
    )


_TTFT_KEEPALIVE_HEADERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
)


def ttft_keepalive_interval(request_data: Mapping[str, object], llm_router: Router | None = None) -> float | None:
    """The operator's keepalive interval, but only for a request that asked to stream.

    Resolved through the deployments the request could land on, so a deployment's
    `keepalive_seconds: 0` stays the hard disable it is documented to be rather
    than being switched back on by the global default.
    """
    if request_data.get("stream") is not True:
        return None
    requested_model: Final = request_data.get("model")
    deployments: Final = (
        llm_router.get_model_list(model_name=requested_model) or ()
        if llm_router is not None and isinstance(requested_model, str)
        else ()
    )
    return resolve_ttft_keepalive_interval(deployments, litellm.sse_keepalive_ping_interval_seconds)


async def _aclose_late_response(produced: Response) -> None:
    """Run the cleanup Starlette would have run, for a response it never called.

    Closing an already-closed async generator is a no-op, so this is safe to call
    from both the relay's own teardown and the outer one.
    """
    if not isinstance(produced, StreamingResponse):
        return
    targets: Final = (
        (produced.body_iterator, produced.upstream_generator)
        if isinstance(produced, _UpstreamClosingStreamingResponse)
        else (produced.body_iterator,)
    )
    for target in targets:
        aclose = getattr(target, "aclose", None)
        if aclose is None:
            continue
        try:
            await aclose()
        except BaseException as exc:  # noqa: BLE001  # teardown must not mask why the stream ended
            verbose_proxy_logger.debug("error closing relayed streaming generator: %s", exc)


async def _relay_late_response(produced: Response) -> AsyncGenerator[bytes, None]:
    """Replay a Response that was built after a keepalive had already opened the wire."""
    if not isinstance(produced, StreamingResponse):
        # The status line is already on the wire, so a non-streaming body, an error
        # body included, can only reach the client as an SSE frame.
        yield b"data: " + (bytes(produced.body) or b"{}") + b"\n\n"
        yield b"data: [DONE]\n\n"
        return

    try:
        async for chunk in produced.body_iterator:
            yield chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)
    finally:
        # Starlette never called this response, so the cleanup its __call__ would
        # have run has to happen here or the upstream LLM connection leaks.
        with anyio.CancelScope(shield=True):
            await _aclose_late_response(produced)


async def _sanitized_late_failure(
    exc: Exception,
    on_late_failure: "Callable[[Exception], Awaitable[HTTPException | None]] | None",
) -> Exception:
    """Report a late failure and return whatever should reach the client.

    ``post_call_failure_hook`` lets a callback replace the client-facing error, by
    returning a replacement or by raising one, and both are used elsewhere in this
    module. Serializing the original would leak provider detail a deployment had
    configured away, so the hook's answer wins. A callback that fails some other
    way is a bug in the callback, not a reason to lose the real error.
    """
    if on_late_failure is None:
        return exc
    try:
        replacement: Final = await on_late_failure(exc)
    except HTTPException as raised_replacement:
        return raised_replacement
    except Exception as hook_failure:  # noqa: BLE001  # a broken callback must not replace the real error
        verbose_proxy_logger.exception("post_call_failure_hook raised while reporting a late failure: %s", hook_failure)
        return exc
    return replacement if replacement is not None else exc


async def open_sse_before_first_byte(
    produce_response: Awaitable[_LateResponseT],
    ping_interval_seconds: float | str | None,
    media_type: str = "text/event-stream",
    on_late_failure: Callable[[Exception], Awaitable[HTTPException | None]] | None = None,
) -> _LateResponseT | StreamingResponse:
    """Write SSE keepalive comments while the upstream LLM call is still in flight.

    The whole time-to-first-token is spent inside `produce_response`: the upstream
    withholds its response headers until it emits its first token, so nothing has
    entered the ASGI response phase yet and the proxy writes zero bytes. An
    intermediary with an idle read timeout (AWS ALB and nginx both default to 60s)
    then drops a connection that is perfectly healthy.

    When `produce_response` does not finish within one interval, the response is
    opened immediately and `: ping` comments, which every conformant SSE client
    ignores, fill the wire until the real response is ready to be replayed onto it.
    Committing the status line that early is the cost: a failure discovered after
    the first ping reaches the client as an SSE error frame under a 200 rather than
    as an HTTP error status, and LiteLLM's own `x-litellm-*` response headers are
    not yet known. Both are why this stays off until an operator sets an interval.
    """
    interval: Final = coerce_keepalive_interval(ping_interval_seconds)
    if interval is None:
        return await produce_response

    produce_task: Final = asyncio.ensure_future(produce_response)
    await asyncio.wait((produce_task,), timeout=interval)
    if produce_task.done():
        # Fast path: the upstream answered inside one interval, so nothing was
        # written early and this is byte-identical to not being wrapped at all.
        return produce_task.result()

    async def keepalive_then_relay() -> AsyncGenerator[bytes, None]:
        try:
            while not produce_task.done():
                yield SSE_COMMENT_PING_BYTES
                await asyncio.wait((produce_task,), timeout=interval)
            try:
                produced: Final = produce_task.result()
            except Exception as exc:  # noqa: BLE001  # the status line is already sent; surface it as a frame
                verbose_proxy_logger.exception(
                    "request failed after its SSE keepalive had opened the response: %s", exc
                )
                # The caller's own `except` never sees this, so its failure hook
                # would never fire and the failure would go unaudited. The hook
                # also gets to sanitize what reaches the client, by returning or
                # raising a replacement, so its answer decides the frame.
                _, error_obj = sse_error_payload(await _sanitized_late_failure(exc, on_late_failure))
                for frame in _sse_error_frames(error_obj):
                    yield frame.encode()
                return
            async for chunk in _relay_late_response(produced):
                yield chunk
        finally:
            if not produce_task.done():
                produce_task.cancel()
                with anyio.CancelScope(shield=True):
                    with contextlib.suppress(BaseException):
                        await produce_task
            elif not produce_task.cancelled():
                # The upstream may have answered while nobody was draining this
                # relay, e.g. the client vanished first. Nothing else holds that
                # response, so its stream only gets closed here.
                with anyio.CancelScope(shield=True):
                    with contextlib.suppress(BaseException):
                        await _aclose_late_response(produce_task.result())

    verbose_proxy_logger.info(
        "no upstream response after %ss, opening the SSE response early and sending keepalives", interval
    )
    return StreamingResponse(
        keepalive_then_relay(),
        media_type=media_type,
        headers=_TTFT_KEEPALIVE_HEADERS,
    )


def _is_azure_model_router_request(model: str, hidden_params: Mapping[str, object] | None = None) -> bool:
    """
    Check if a request went down the Azure Model Router route.

    ``model`` here is what the *client* sent, a model group alias with no ``model_router/``
    prefix, so matching on it alone only works when the operator happened to put "model-router"
    in the alias. Where the response is in hand its stamp answers this outright, so callers
    should pass ``hidden_params``.

    Args:
        model: The requested model name
        hidden_params: ``_hidden_params`` from the response, when the caller has it

    Returns:
        bool: True if this is an Azure Model Router request
    """
    from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo

    return AzureFoundryModelInfo.is_model_router_call(model=model, hidden_params=hidden_params)


def _override_openai_response_model(
    *,
    response_obj: object,
    requested_model: str,
    log_context: str,
    return_raw_model_name: bool = False,
) -> None:
    """
    Force the OpenAI-compatible `model` field in the response to match what the client requested.

    LiteLLM internally prefixes some provider/deployment model identifiers (e.g. `hosted_vllm/...`).
    That internal identifier should not be returned to clients in the OpenAI `model` field.

    Note: This is intentionally verbose at debug level. A model mismatch is a useful signal that an
    internal model identifier is being stamped/preserved somewhere in the request/response pipeline.
    We log mismatches as debug (and then restamp to the client-requested value) so these paths stay
    observable for maintainers without breaking client compatibility or alarming operators.

    Responses that omit an OpenAI-style `model` field are left unchanged (silent return),
    including dict responses with no `model` key.

    Exceptions:
    1. If a fallback occurred (indicated by x-litellm-attempted-fallbacks header),
       we preserve the actual model that was used (the fallback model).
    2. If the request was to an Azure Model Router, we preserve the actual model
       that was used (e.g., gpt-5-nano-2025-08-07) instead of the router model.
    3. If this was a fastest_response batch completion, use the winning model's
       model group name instead of the comma-separated list the client sent.
    """
    if return_raw_model_name or not requested_model:
        return

    hidden_params: Final = get_hidden_params_dict(response_obj)
    if isinstance(hidden_params, dict):
        # Check if a fallback occurred - if so, preserve the actual model used
        fallback_headers: Final = hidden_params.get("additional_headers", {}) or {}
        attempted_fallbacks: Final = fallback_headers.get("x-litellm-attempted-fallbacks", None)
        if attempted_fallbacks is not None and attempted_fallbacks > 0:
            verbose_proxy_logger.debug(
                "%s: fallback detected (attempted_fallbacks=%d), preserving actual model used instead of overriding to requested model.",
                log_context,
                attempted_fallbacks,
            )
            return

        # For fastest_response batch completions, use the winning model's group
        # name rather than the comma-separated list the client sent.
        if hidden_params.get("fastest_response_batch_completion"):
            winning_model: Final = fallback_headers.get("x-litellm-model-group")
            if winning_model:
                verbose_proxy_logger.debug(
                    "%s: fastest_response detected, using winning model group=%r instead of requested=%r.",
                    log_context,
                    winning_model,
                    requested_model,
                )
                requested_model = winning_model
            else:
                verbose_proxy_logger.debug(
                    "%s: fastest_response detected but no model group header found, preserving actual model from response.",
                    log_context,
                )
                return

    # Check if this is an Azure Model Router request - if so, preserve the actual model used
    if _is_azure_model_router_request(requested_model, hidden_params):
        verbose_proxy_logger.debug(
            "%s: Azure Model Router detected - preserving actual model used from response instead of overriding to router model.",
            log_context,
        )
        return

    if isinstance(response_obj, dict):
        if "model" not in response_obj:
            return
        downstream_model = response_obj.get("model")
        if downstream_model != requested_model:
            verbose_proxy_logger.debug(
                "%s: response model mismatch - requested=%r downstream=%r. Overriding response['model'] to requested model.",
                log_context,
                requested_model,
                downstream_model,
            )
        response_obj["model"] = requested_model
        return

    if not hasattr(response_obj, "model"):
        return

    downstream_model = getattr(response_obj, "model", None)
    if downstream_model != requested_model:
        verbose_proxy_logger.debug(
            "%s: response model mismatch - requested=%r downstream=%r. Overriding response.model to requested model.",
            log_context,
            requested_model,
            downstream_model,
        )

    try:
        setattr(response_obj, "model", requested_model)
    except Exception as e:
        verbose_proxy_logger.debug(
            "%s: failed to override response.model=%r on response_type=%s. error=%s",
            log_context,
            requested_model,
            type(response_obj),
            str(e),
            exc_info=True,
        )


_METADATA_BUCKET_KEYS: Final = ("metadata", "litellm_metadata")
_RESPONSE_REDACTED_KEYS: Final = ("keyword", "snippet", "match", "regex")


def _request_metadata_buckets(request_data: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return tuple(bucket for key in _METADATA_BUCKET_KEYS if isinstance(bucket := request_data.get(key), Mapping))


def include_guardrail_response_requested(request_data: Mapping[str, object]) -> bool:
    return any(bucket.get("include_guardrail_response") is True for bucket in _request_metadata_buckets(request_data))


def attach_guardrail_information(response: object, request_data: Mapping[str, object]) -> object:
    recorded: Final[Sequence[object]] = next(
        (
            entries
            for bucket in _request_metadata_buckets(request_data)
            if isinstance(
                entries := bucket.get("standard_logging_guardrail_information"),
                list,
            )
        ),
        (),
    )
    guardrail_information: Final = [  # mutable-ok: response list contract
        redact_nested_match_and_regex_keys(entry, keys=_RESPONSE_REDACTED_KEYS)
        for entry in recorded
        if isinstance(entry, dict)
    ]
    if isinstance(response, dict):
        return response | MappingProxyType({"guardrail_information": guardrail_information})
    if isinstance(response, BaseModel) and response.model_config.get("extra") == "allow":
        return response.model_copy(update=MappingProxyType({"guardrail_information": guardrail_information}))
    return response


class CostBreakdownHeaderValues(NamedTuple):
    original_cost: float | None = None
    discount_amount: float | None = None
    margin_total_amount: float | None = None
    margin_percent: float | None = None
    input_cost: float | None = None
    output_cost: float | None = None
    cache_read_cost: float | None = None
    cache_creation_cost: float | None = None
    reasoning_cost: float | None = None
    tool_usage_cost: float | None = None


def _uncached_input_cost(
    input_cost: float | None,
    cache_read_cost: float | None,
    cache_creation_cost: float | None,
) -> float | None:
    """The stored input cost nests the cache costs inside it; headers advertise the additive split instead."""
    if input_cost is None:
        return None
    return input_cost - (cache_read_cost or 0.0) - (cache_creation_cost or 0.0)


_ZERO_COST_BREAKDOWN: Final = CostBreakdownHeaderValues(
    original_cost=0.0,
    discount_amount=0.0,
    margin_total_amount=0.0,
    margin_percent=0.0,
    input_cost=0.0,
    output_cost=0.0,
    tool_usage_cost=0.0,
)
"""The component split a call priced at zero advertises, so a client reading the cost headers off a
read or management route still finds the whole family rather than a partially populated one."""


def _totals_to_zero(response_cost: float | str | None) -> bool:
    """Whether the total these headers carry is zero, counting a total no route ever priced as one.

    A component split is only reported as zero alongside a total that agrees with it, so a read
    that did price normally never advertises a real total beside an all-zero split.
    """
    if response_cost is None or response_cost == "":
        return True
    try:
        return float(response_cost) == 0.0
    except (TypeError, ValueError):
        return False


def _get_cost_breakdown_from_logging_obj(
    litellm_logging_obj: LiteLLMLoggingObj | None,
    response_cost: float | str | None = None,
) -> CostBreakdownHeaderValues:
    """Extract discount, margin, and per-component cost information from logging object's cost breakdown.

    A non-inference call that priced at zero never records a breakdown, so its components are
    reported as zero here. Any such call that did price normally (retrieving a background response,
    and the cost poller's read of one) reports the breakdown it stored, or nothing at all when the
    breakdown has not landed yet.
    """
    if not litellm_logging_obj or not hasattr(litellm_logging_obj, "cost_breakdown"):
        return CostBreakdownHeaderValues()

    cost_breakdown: Final = litellm_logging_obj.cost_breakdown
    if not cost_breakdown:
        if litellm_logging_obj.call_type in NON_INFERENCE_CALL_TYPES and _totals_to_zero(response_cost):
            return _ZERO_COST_BREAKDOWN
        return CostBreakdownHeaderValues()

    return CostBreakdownHeaderValues(
        original_cost=cost_breakdown.get("original_cost"),
        discount_amount=cost_breakdown.get("discount_amount"),
        margin_total_amount=cost_breakdown.get("margin_total_amount"),
        margin_percent=cost_breakdown.get("margin_percent"),
        input_cost=_uncached_input_cost(
            input_cost=cost_breakdown.get("input_cost"),
            cache_read_cost=cost_breakdown.get("cache_read_cost"),
            cache_creation_cost=cost_breakdown.get("cache_creation_cost"),
        ),
        output_cost=cost_breakdown.get("output_cost"),
        cache_read_cost=cost_breakdown.get("cache_read_cost"),
        cache_creation_cost=cost_breakdown.get("cache_creation_cost"),
        reasoning_cost=cost_breakdown.get("reasoning_cost"),
        tool_usage_cost=cost_breakdown.get("tool_usage_cost"),
    )


def _classifier_cost_from_request_data(request_data: Mapping[str, object] | None) -> float | None:
    """Cost of the auto-router's LLM classifier call, read from the request's routing_decision.

    The pre-routing hook records the decision in `litellm_metadata` on messages/batch-style
    routes and in `metadata` on chat-style routes, so both buckets are consulted, in the same
    precedence `get_or_create_metadata_bucket` writes them.
    """
    from litellm.proxy.spend_tracking.savings import classifier_cost_from_decision

    data: Final = request_data or {}
    for metadata_key in ("litellm_metadata", "metadata"):
        metadata = data.get(metadata_key)
        if not isinstance(metadata, dict):
            continue
        decision = metadata.get("routing_decision")
        if not isinstance(decision, dict):
            continue
        cost = classifier_cost_from_decision(decision)
        if cost is None:
            continue
        return cost
    return None


def _has_attribute_error_in_chain(exc: Exception) -> bool:
    """Walk the exception chain to find an AttributeError at any depth.

    Checks __cause__, __context__, and the litellm-specific original_exception
    attribute iteratively. Depth is capped at DEFAULT_MAX_RECURSE_DEPTH to
    avoid infinite loops from circular exception references.
    """
    stack: Final[list[BaseException]] = [exc]
    seen: Final[set[int]] = set()
    depth = 0
    while stack and depth < DEFAULT_MAX_RECURSE_DEPTH:
        current = stack.pop()
        exc_id = id(current)
        if exc_id in seen:
            continue
        seen.add(exc_id)
        if isinstance(current, AttributeError):
            return True
        for attr in ("__cause__", "__context__", "original_exception"):
            inner = getattr(current, attr, None)
            if inner is not None and isinstance(inner, BaseException):
                stack.append(inner)
        depth += 1
    return False


_CLIENT_DISCONNECT_DETAIL: Final = "Client disconnected the request"


@runtime_checkable
class _CarriesLitellmCallId(Protocol):
    litellm_call_id: str | None


def request_litellm_call_id(data: Mapping[str, object]) -> str | None:
    logging_obj: Final = data.get("litellm_logging_obj")
    logged_id: Final = logging_obj.litellm_call_id if isinstance(logging_obj, _CarriesLitellmCallId) else None
    call_id: Final = logged_id or data.get("litellm_call_id")
    return call_id if isinstance(call_id, str) else None


def log_llm_api_exception(e: Exception, litellm_call_id: str | None) -> None:
    if getattr(e, "status_code", None) == 499 and getattr(e, "detail", None) == _CLIENT_DISCONNECT_DETAIL:
        verbose_proxy_logger.info(
            "litellm.proxy.proxy_server._handle_llm_api_exception(): client disconnected, "
            "upstream LLM request cancelled - litellm_call_id=%s",
            litellm_call_id,
            extra=MappingProxyType({"litellm_call_id": litellm_call_id}),
        )
        return
    log_fn: Final = (
        verbose_proxy_logger.error
        if is_expected_client_error(e) and not litellm.log_client_error_tracebacks
        else verbose_proxy_logger.exception
    )
    log_fn(
        "litellm.proxy.proxy_server._handle_llm_api_exception(): Exception occured - litellm_call_id=%s - %s",
        litellm_call_id,
        e,
        extra=MappingProxyType({"litellm_call_id": litellm_call_id}),
    )


async def _cancel_llm_call_on_client_disconnect(
    request: Request,
    llm_api_call: "asyncio.Future[_LlmCallT]",
    disconnect_event: asyncio.Event,
) -> None:
    try:
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                disconnect_event.set()
                llm_api_call.cancel()
                return
    except Exception as exc:
        verbose_proxy_logger.warning(
            "cancel_on_disconnect: request.receive() raised %s; upstream LLM call will not be cancelled on disconnect",
            exc,
        )


async def _await_llm_call_cancelling_on_disconnect(
    request: Request,
    llm_api_call: "asyncio.Future[_LlmCallT]",
) -> _LlmCallT:
    disconnect_event: Final = asyncio.Event()
    monitor: Final = asyncio.create_task(_cancel_llm_call_on_client_disconnect(request, llm_api_call, disconnect_event))
    try:
        return await llm_api_call
    except asyncio.CancelledError:
        if disconnect_event.is_set():
            raise HTTPException(
                status_code=499,
                detail=_CLIENT_DISCONNECT_DETAIL,
            )
        raise
    finally:
        monitor.cancel()


def _timing_values(
    *,
    hidden_params: Mapping[str, object],
    logging_obj: LiteLLMLoggingObj | None,
    use_logging_obj: bool,
) -> Mapping[str, object]:
    """Both timing values from one source, so the two headers always describe the same window.

    /v1/messages returns a plain dict and the Anthropic / Responses bridge stream wrappers carry no
    ``_hidden_params``, so ``update_response_metadata`` leaves their timing on the logging object.
    """
    if hidden_params.get("_response_ms") is not None or not use_logging_obj or logging_obj is None:
        return hidden_params
    return getattr(logging_obj, "response_timing_metrics", None) or {}  # mutable-ok: empty fallback


class ProxyBaseLLMRequestProcessing:
    def __init__(self, data: dict):
        self.data = data
        self._tags_before_guardrails: frozenset[str] | None = None

    @property
    def litellm_call_id(self) -> str | None:
        return request_litellm_call_id(self.data)

    @staticmethod
    def _merge_passthrough_streaming_headers(
        response_headers: httpx.Headers | dict | None,
        custom_headers: Mapping[str, str],
    ) -> dict:
        """
        Merge upstream passthrough headers with proxy/custom headers.

        Proxy/custom headers win on key collisions.
        """
        excluded_headers: Final = {  # mutable-ok: set of header names to exclude from forwarding
            "transfer-encoding",
            "content-encoding",
            "set-cookie",
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "upgrade",
        }

        merged_headers: Final = {  # mutable-ok: dict comprehension for merged headers forwarded to httpx
            key: value for key, value in dict(response_headers or {}).items() if key.lower() not in excluded_headers
        }
        merged_headers.update(custom_headers)
        return merged_headers

    @staticmethod
    def get_custom_headers(
        *,
        user_api_key_dict: UserAPIKeyAuth,
        call_id: str | None = None,
        model_id: str | None = None,
        cache_key: str | None = None,
        api_base: str | None = None,
        version: str | None = None,
        model_region: str | None = None,
        response_cost: float | str | None = None,
        hidden_params: Mapping[str, object] | None = None,
        fastest_response_batch_completion: bool | None = None,
        request_data: dict | None = {},
        timeout: float | httpx.Timeout | None = None,
        litellm_logging_obj: LiteLLMLoggingObj | None = None,
        read_timing_from_logging_obj: bool = True,
        **kwargs,
    ) -> dict:
        exclude_values: Final = {"", None, "None"}
        hidden_params = hidden_params or {}
        resolved_call_id: Final = (
            call_id or hidden_params.get("litellm_call_id") or (request_data or {}).get("litellm_call_id")
        )
        timing_values: Final = _timing_values(
            hidden_params=hidden_params,
            logging_obj=litellm_logging_obj,
            use_logging_obj=read_timing_from_logging_obj,
        )

        cost_breakdown: Final = _get_cost_breakdown_from_logging_obj(
            litellm_logging_obj=litellm_logging_obj, response_cost=response_cost
        )

        # Calculate updated spend for header (include current response_cost)
        current_spend: Final = user_api_key_dict.spend or 0.0
        updated_spend = current_spend
        if response_cost is not None:
            try:
                # Convert response_cost to float if it's a string
                cost_value: Final = float(response_cost) if isinstance(response_cost, str) else response_cost
                if cost_value > 0:
                    updated_spend = current_spend + cost_value
            except (ValueError, TypeError):
                # If conversion fails, use original spend
                pass

        model_name: Final = ProxyBaseLLMRequestProcessing._get_deployment_model_name(litellm_logging_obj)
        classifier_cost: Final = _classifier_cost_from_request_data(request_data)

        headers: Final = {
            "x-litellm-call-id": resolved_call_id,
            "x-litellm-model-id": model_id,
            "x-litellm-model-name": model_name,
            "x-litellm-cache-key": cache_key,
            "x-litellm-model-api-base": (
                api_base.split("?")[0] if api_base else None
            ),  # don't include query params, risk of leaking sensitive info
            "x-litellm-version": version,
            "x-litellm-model-region": model_region,
            "x-litellm-response-cost": str(response_cost),
            "x-litellm-response-cost-original": (
                str(cost_breakdown.original_cost) if cost_breakdown.original_cost is not None else None
            ),
            "x-litellm-response-cost-discount-amount": (
                str(cost_breakdown.discount_amount) if cost_breakdown.discount_amount is not None else None
            ),
            "x-litellm-response-cost-margin-amount": (
                str(cost_breakdown.margin_total_amount) if cost_breakdown.margin_total_amount is not None else None
            ),
            "x-litellm-response-cost-margin-percent": (
                str(cost_breakdown.margin_percent) if cost_breakdown.margin_percent is not None else None
            ),
            "x-litellm-response-cost-input": (
                str(cost_breakdown.input_cost) if cost_breakdown.input_cost is not None else None
            ),
            "x-litellm-response-cost-output": (
                str(cost_breakdown.output_cost) if cost_breakdown.output_cost is not None else None
            ),
            "x-litellm-response-cost-cache-read": (
                str(cost_breakdown.cache_read_cost) if cost_breakdown.cache_read_cost is not None else None
            ),
            "x-litellm-response-cost-cache-creation": (
                str(cost_breakdown.cache_creation_cost) if cost_breakdown.cache_creation_cost is not None else None
            ),
            "x-litellm-response-cost-reasoning": (
                str(cost_breakdown.reasoning_cost) if cost_breakdown.reasoning_cost is not None else None
            ),
            "x-litellm-response-cost-tool-usage": (
                str(cost_breakdown.tool_usage_cost) if cost_breakdown.tool_usage_cost is not None else None
            ),
            "x-litellm-classifier-cost": (str(classifier_cost) if classifier_cost is not None else None),
            "x-litellm-key-tpm-limit": str(user_api_key_dict.tpm_limit),
            "x-litellm-key-rpm-limit": str(user_api_key_dict.rpm_limit),
            "x-litellm-key-max-budget": str(user_api_key_dict.max_budget),
            "x-litellm-key-spend": str(updated_spend),
            "x-litellm-response-duration-ms": str(timing_values.get("_response_ms")),
            "x-litellm-overhead-duration-ms": str(timing_values.get("litellm_overhead_time_ms")),
            "x-litellm-callback-duration-ms": str(hidden_params.get("callback_duration_ms", None)),
            **(
                {
                    "x-litellm-timing-pre-processing-ms": str(hidden_params.get("timing_pre_processing_ms", None)),
                    "x-litellm-timing-llm-api-ms": str(hidden_params.get("timing_llm_api_ms", None)),
                    "x-litellm-timing-post-processing-ms": str(hidden_params.get("timing_post_processing_ms", None)),
                    "x-litellm-timing-message-copy-ms": str(hidden_params.get("timing_message_copy_ms", None)),
                }
                if LITELLM_DETAILED_TIMING
                else {}
            ),
            "x-litellm-fastest_response_batch_completion": (
                str(fastest_response_batch_completion) if fastest_response_batch_completion is not None else None
            ),
            "x-litellm-timeout": str(timeout) if timeout is not None else None,
            **{k: str(v) for k, v in kwargs.items()},
        }
        if request_data:
            remaining_tokens_header: Final = get_remaining_tokens_and_requests_from_request_data(request_data)
            headers.update(remaining_tokens_header)

            logging_caching_headers: Final = get_logging_caching_headers(request_data)
            if logging_caching_headers:
                headers.update(logging_caching_headers)

        try:
            return {key: str(value) for key, value in headers.items() if value not in exclude_values}
        except Exception as e:
            verbose_proxy_logger.error("Error setting custom headers: %s", e)
            return {}

    @staticmethod
    async def build_litellm_proxy_success_headers_from_llm_response(
        *,
        response: object,
        request_data: dict,
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
        logging_obj: LiteLLMLoggingObj,
        version: str | None,
        proxy_logging_obj: ProxyLogging,
    ) -> dict[str, str]:
        """
        Build LiteLLM proxy response headers for routes that call the LLM directly
        (e.g. Google native :generateContent) instead of base_process_llm_request.
        """
        if isinstance(response, dict):
            hidden_params = get_hidden_params_dict(response)
        else:
            hidden_params = getattr(response, "_hidden_params", None) or {}
        if not isinstance(hidden_params, dict):
            hidden_params = {}

        model_id: Final = ProxyBaseLLMRequestProcessing._get_model_id_from_response(hidden_params, request_data)

        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""
        response_cost: Final = hidden_params.get("response_cost", None) or ""
        fastest_response_batch_completion: Final = hidden_params.get("fastest_response_batch_completion", None)
        additional_headers: Final = hidden_params.get("additional_headers", {}) or {}

        custom_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=logging_obj.litellm_call_id,
            model_id=model_id,
            cache_key=cache_key,
            api_base=api_base,
            version=version,
            response_cost=response_cost,
            model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
            fastest_response_batch_completion=fastest_response_batch_completion,
            request_data=request_data,
            hidden_params=hidden_params,
            litellm_logging_obj=logging_obj,
            **additional_headers,
        )

        callback_headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
            data=request_data,
            user_api_key_dict=user_api_key_dict,
            response=response,
            request_headers=dict(request.headers),
        )
        if callback_headers:
            custom_headers.update(callback_headers)

        return custom_headers

    async def common_processing_pre_call_logic(
        self,
        request: Request,
        general_settings: dict,
        user_api_key_dict: UserAPIKeyAuth,
        proxy_logging_obj: ProxyLogging,
        proxy_config: ProxyConfig,
        route_type: Literal[
            "acompletion",
            "aembedding",
            "aresponses",
            "_arealtime",
            "_aresponses_websocket",
            "acreate_realtime_client_secret",
            "arealtime_calls",
            "aget_responses",
            "adelete_responses",
            "acancel_responses",
            "acompact_responses",
            "acreate_batch",
            "aretrieve_batch",
            "alist_batches",
            "acancel_batch",
            "afile_content",
            "afile_retrieve",
            "afile_delete",
            "atext_completion",
            "acreate_fine_tuning_job",
            "acancel_fine_tuning_job",
            "alist_fine_tuning_jobs",
            "aretrieve_fine_tuning_job",
            "alist_input_items",
            "aimage_edit",
            "agenerate_content",
            "agenerate_content_stream",
            "allm_passthrough_route",
            "avector_store_search",
            "avector_store_create",
            "avector_store_retrieve",
            "avector_store_list",
            "avector_store_update",
            "avector_store_delete",
            "avector_store_file_create",
            "avector_store_file_list",
            "avector_store_file_retrieve",
            "avector_store_file_content",
            "avector_store_file_update",
            "avector_store_file_delete",
            "aocr",
            "asearch",
            "avideo_generation",
            "avideo_list",
            "avideo_status",
            "avideo_content",
            "avideo_remix",
            "avideo_create_character",
            "avideo_get_character",
            "avideo_edit",
            "avideo_extension",
            "acreate_container",
            "alist_containers",
            "aingest",
            "aretrieve_container",
            "adelete_container",
            "aupload_container_file",
            "alist_container_files",
            "aretrieve_container_file",
            "adelete_container_file",
            "aretrieve_container_file_content",
            "acreate_skill",
            "alist_skills",
            "aget_skill",
            "adelete_skill",
            "anthropic_messages",
            "acreate_interaction",
            "aget_interaction",
            "adelete_interaction",
            "acancel_interaction",
            "acreate_agent",
            "alist_agents",
            "aget_agent",
            "adelete_agent",
            "alist_agent_versions",
            "asend_message",
            "call_mcp_tool",
            "acreate_eval",
            "alist_evals",
            "aget_eval",
            "aupdate_eval",
            "adelete_eval",
            "acancel_eval",
            "acreate_run",
            "alist_runs",
            "aget_run",
            "acancel_run",
            "adelete_run",
            "apply_guardrail",
        ],
        version: str | None = None,
        user_model: str | None = None,
        user_temperature: float | None = None,
        user_request_timeout: float | None = None,
        user_max_tokens: int | None = None,
        user_api_base: str | None = None,
        model: str | None = None,
        llm_router: Router | None = None,
        rate_limited_model: str | None = None,
        skip_guardrails: bool = False,
    ) -> tuple[dict, LiteLLMLoggingObj]:
        start_time: Final = datetime.now()  # start before calling guardrail hooks

        requested_model: Final = self.data.get("model")
        if requested_model is not None and not isinstance(requested_model, str):
            raise ProxyException(
                message="'model' must be a string.",
                type=ProxyErrorTypes.bad_request_error,
                param="model",
                code=status.HTTP_400_BAD_REQUEST,
            )
        self.data = await add_litellm_data_to_request(
            data=self.data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )
        if not general_settings.get("expose_fallback_errors_to_caller"):
            self.data.pop("include_fallback_errors", None)
        if route_type in {"aresponses", "_aresponses_websocket"}:
            await _authorize_response_file_search_vector_stores(
                data=self.data,
                user_api_key_dict=user_api_key_dict,
            )
        # Calculate request queue time after add_litellm_data_to_request
        # which sets arrival_time in proxy_server_request. Ends at start_time
        # (not a freshly captured time.time() here) so this window is exactly
        # [arrival_time, start_time], with zero overlap with the
        # litellm_request_total_latency_metric window of [start_time, end_time] --
        # otherwise the few lines of add_litellm_data_to_request's own work would
        # be double-counted across both metrics.
        proxy_server_request: Final = self.data.get("proxy_server_request", {})
        arrival_time: Final = proxy_server_request.get("arrival_time")
        queue_time_seconds = None
        if arrival_time is not None:
            queue_time_seconds = start_time.timestamp() - arrival_time

        # Store queue time in metadata after add_litellm_data_to_request to ensure it's preserved
        if queue_time_seconds is not None:
            from litellm.proxy.litellm_pre_call_utils import _get_metadata_variable_name

            _metadata_variable_name: Final = _get_metadata_variable_name(request)
            if _metadata_variable_name not in self.data:
                self.data[_metadata_variable_name] = {}
            if not isinstance(self.data[_metadata_variable_name], dict):
                self.data[_metadata_variable_name] = {}
            self.data[_metadata_variable_name]["queue_time_seconds"] = queue_time_seconds

        if isinstance(model, str):
            reject_url_valued_destination("model", model)

        self.data["model"] = (
            general_settings.get("completion_model", None)  # server default
            or user_model  # model name passed via cli args
            or model  # for azure deployments
            or self.data.get("model", None)  # default passed in http request
        )

        # override with user settings, these are params passed via cli
        if user_temperature:
            self.data["temperature"] = user_temperature
        if user_request_timeout:
            self.data["request_timeout"] = user_request_timeout
        if user_max_tokens:
            self.data["max_tokens"] = user_max_tokens
        if user_api_base:
            self.data["api_base"] = user_api_base

        ### MODEL ALIAS MAPPING ###
        # check if model name in model alias map
        # get the actual model name
        if isinstance(self.data["model"], str) and self.data["model"] in litellm.model_alias_map:
            self.data["model"] = litellm.model_alias_map[self.data["model"]]

        # Check key-specific aliases
        if (
            isinstance(self.data["model"], str)
            and user_api_key_dict.aliases
            and isinstance(user_api_key_dict.aliases, dict)
            and self.data["model"] in user_api_key_dict.aliases
        ):
            self.data["model"] = user_api_key_dict.aliases[self.data["model"]]

        # Apply hierarchical router_settings (Key > Team)
        # Global router_settings are already on the Router object itself.
        # This sits with the other alias rewrites, and ahead of the guardrail
        # merge and the pre-call hooks, so everything that keys off the model
        # group -- model-level guardrails, per-model budgets and rate limits,
        # the logging object -- sees the group that will actually serve.
        if llm_router is not None and proxy_config is not None:
            from litellm.proxy.proxy_server import prisma_client

            router_settings: Final = await proxy_config._get_hierarchical_router_settings(
                user_api_key_dict=user_api_key_dict,
                prisma_client=prisma_client,
                proxy_logging_obj=proxy_logging_obj,
            )

            # If router_settings found (from key or team), apply them
            # Pass settings as per-request overrides instead of creating a new Router
            # This avoids expensive Router instantiation on each request
            if router_settings is not None:
                self.data["router_settings_override"] = router_settings
                try:
                    self.data["_router_weights"] = validate_router_weights(router_settings.get("weights"))
                except ValidationError:
                    self.data["_router_weights"] = None
                    verbose_proxy_logger.warning(
                        "Ignoring invalid saved router weights; update team/key router_settings"
                    )
                alias_target: Final = await _resolve_per_request_model_group_alias(
                    requested_model=self.data.get("model"),
                    router_settings=router_settings,
                    user_api_key_dict=user_api_key_dict,
                    llm_router=llm_router,
                )
                if alias_target is not None:
                    self.data["model"] = alias_target

        self.data["litellm_call_id"] = resolve_litellm_call_id(request.headers.get("x-litellm-call-id"))
        DDSpanTagger.tag_call_id(self.data.get("litellm_call_id"))
        DDSpanTagger.tag_request(
            user_api_key_dict=user_api_key_dict,
            requested_model=self.data.get("model"),
        )

        ### AUTO STREAM USAGE TRACKING ###
        self.data.update(
            _stream_usage_tracking_updates(
                data=self.data,
                general_settings=general_settings,
                route_type=route_type,
                supports_stream_options=lambda: _model_deployments_support_stream_options(
                    model=self.data.get("model"),
                    llm_router=llm_router,
                    team_id=user_api_key_dict.team_id,
                ),
            )
        )
        ### CALL HOOKS ### - modify/reject incoming data before calling the model

        ## LOGGING OBJECT ## - initialize logging object for logging success/failure events for call
        ## IMPORTANT Note: - initialize this before running pre-call checks. Ensures we log rejected requests to langfuse.
        logging_obj, self.data = litellm.utils.function_setup(
            original_function=route_type,
            rules_obj=litellm.utils.Rules(),
            start_time=start_time,
            **self.data,
        )

        self.data["litellm_logging_obj"] = logging_obj

        # Merge model-level guardrails before pre_call_hook so DB/UI-configured
        # guardrails actually execute on pre_call. Without this, guardrails set
        # via litellm_params.guardrails are only honored on post_call paths
        # (#29652, partial fix in #23774 covered non-streaming post_call only).
        # trust_client_model_info=False on pre_call: route_request hasn't run
        # and add_litellm_data_to_request preserves client-supplied
        # model_info when allow_client_pricing_override is set, so a caller
        # could otherwise spoof an unguarded model_info.id while requesting
        # a guarded alias and bypass guardrails (veria-ai HIGH on #29654).
        merged_for_requested: Final = (
            self.data
            if rate_limited_model is None
            else _check_and_merge_model_level_guardrails(
                data=self.data, llm_router=llm_router, trust_client_model_info=False, model_alias=rate_limited_model
            )
        )
        self.data = _check_and_merge_model_level_guardrails(
            data=merged_for_requested,
            llm_router=llm_router,
            trust_client_model_info=False,
        )

        # An auto router with its own compression policy is authoritative for this
        # request: suppress every other compression guardrail and arm whichever one
        # the policy names for the model call, before those guardrails get a chance
        # to run below.
        await _arm_auto_router_compression(data=self.data, llm_router=llm_router)

        if self._tags_before_guardrails is None:
            self._tags_before_guardrails = frozenset(get_tags_from_request_body(request_body=self.data))
        self.data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            data=self.data,
            call_type=route_type,
            skip_guardrails=skip_guardrails,
        )
        await _enforce_guardrail_added_tag_budgets(
            data=self.data,
            tags_before_guardrails=self._tags_before_guardrails,
            route=get_request_route(request=request),
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
        )
        if route_type == "aget_responses":
            attach_post_call_pipelines_to_retrieval(
                data=self.data,
                user_api_key_dict=user_api_key_dict,
                llm_router=llm_router,
            )

        # Refresh AFTER pre_call_hook: guardrails (e.g. Presidio PII masking) may
        # have mutated `self.data` in place, and the audit-trail snapshot taken in
        # add_litellm_data_to_request predates that mutation.
        refresh_proxy_server_request_body_snapshot(self.data, guardrails_applied=True)
        verbose_proxy_logger.debug("receiving data: %s", self.data)

        if "messages" in self.data and self.data["messages"]:
            logging_obj.update_messages(self.data["messages"])

        return self.data, logging_obj

    async def _pre_call_with_fallbacks(
        self,
        request: Request,
        general_settings: dict,
        proxy_logging_obj: ProxyLogging,
        user_api_key_dict: UserAPIKeyAuth,
        version: str | None,
        proxy_config: ProxyConfig,
        user_model: str | None,
        user_temperature: float | None,
        user_request_timeout: float | None,
        user_max_tokens: int | None,
        user_api_base: str | None,
        model: str | None,
        route_type: str,
        llm_router: Router | None,
    ) -> tuple[dict, LiteLLMLoggingObj]:
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        configured_fallbacks: Final = (
            self._configured_fallbacks(llm_router=llm_router, user_api_key_dict=user_api_key_dict)
            if llm_router is not None
            else None
        )
        pristine: Final = independent_snapshot(self.data) if configured_fallbacks else None

        try:
            return await self.common_processing_pre_call_logic(
                request=request,
                general_settings=general_settings,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
                version=version,
                proxy_config=proxy_config,
                user_model=user_model,
                user_temperature=user_temperature,
                user_request_timeout=user_request_timeout,
                user_max_tokens=user_max_tokens,
                user_api_base=user_api_base,
                model=model,
                route_type=route_type,
                llm_router=llm_router,
            )
        except ProxyRateLimitError as original_exc:
            rate_limited_data: Final = self.data
            original_model: Final = rate_limited_data.get("model")
            if (
                pristine is None
                or not configured_fallbacks
                or rate_limited_data.get("disable_fallbacks")
                or not isinstance(original_model, str)
            ):
                raise

            fallback_models: Final = self._resolve_fallback_models(
                model=original_model,
                fallbacks=configured_fallbacks,
            )
            if not fallback_models:
                raise

            verbose_proxy_logger.info(
                "Local rate limit hit for model=%s, attempting fallbacks: %s",
                original_model,
                fallback_models,
            )
            try:
                for fallback_model in fallback_models:
                    if fallback_model == original_model:
                        continue
                    self.data = independent_snapshot(pristine)
                    self.data["model"] = fallback_model
                    try:
                        return await self.common_processing_pre_call_logic(
                            request=request,
                            general_settings=general_settings,
                            proxy_logging_obj=proxy_logging_obj,
                            user_api_key_dict=user_api_key_dict,
                            version=version,
                            proxy_config=proxy_config,
                            user_model=user_model,
                            user_temperature=user_temperature,
                            user_request_timeout=user_request_timeout,
                            user_max_tokens=user_max_tokens,
                            user_api_base=user_api_base,
                            model=fallback_model,
                            route_type=route_type,
                            llm_router=llm_router,
                            rate_limited_model=original_model,
                        )
                    except ProxyRateLimitError:
                        continue
            except BaseException:
                self.data = rate_limited_data
                raise

            self.data = rate_limited_data
            raise original_exc

    @staticmethod
    def _configured_fallbacks(llm_router: Router, user_api_key_dict: UserAPIKeyAuth) -> list | None:
        key_router_settings: Final = user_api_key_dict.router_settings
        key_fallbacks: Final = key_router_settings.get("fallbacks") if isinstance(key_router_settings, dict) else None
        fallbacks: Final = key_fallbacks if key_fallbacks is not None else llm_router.fallbacks
        return fallbacks if isinstance(fallbacks, list) and fallbacks else None

    @staticmethod
    def _resolve_fallback_models(model: str, fallbacks: list) -> list[str] | None:
        from litellm.router_utils.fallback_event_handlers import get_fallback_model_group

        fallback_model_group, generic_fallback_idx = get_fallback_model_group(
            fallbacks=fallbacks,
            model_group=model,
        )
        if fallback_model_group is not None:
            return fallback_model_group
        return fallbacks[generic_fallback_idx]["*"] if generic_fallback_idx is not None else None

    @staticmethod
    def _get_model_id_from_response(hidden_params: Mapping[str, object], data: Mapping[str, object]) -> str:
        """Extract model_id from hidden_params with fallback to litellm_metadata."""
        model_id = hidden_params.get("model_id", None) or ""
        if not model_id:
            litellm_metadata: Final = data.get("litellm_metadata")
            model_info: Final = litellm_metadata.get("model_info") if isinstance(litellm_metadata, Mapping) else None
            model_id = (model_info.get("id") or "") if isinstance(model_info, Mapping) else ""
        return str(model_id) if model_id else ""

    def _stream_response_headers(
        self,
        *,
        hidden_params: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        logging_obj: LiteLLMLoggingObj,
        version: str | None,
        callback_headers: Mapping[str, str],
    ) -> Mapping[str, str]:
        """The streaming response headers describing `hidden_params`' deployment."""
        return MappingProxyType(
            {
                **ProxyBaseLLMRequestProcessing.get_custom_headers(
                    user_api_key_dict=user_api_key_dict,
                    call_id=logging_obj.litellm_call_id,
                    model_id=self._get_model_id_from_response(hidden_params, self.data),
                    cache_key=hidden_params.get("cache_key") or "",
                    api_base=hidden_params.get("api_base") or "",
                    version=version,
                    response_cost=hidden_params.get("response_cost") or "",
                    model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                    fastest_response_batch_completion=hidden_params.get("fastest_response_batch_completion"),
                    request_data=self.data,
                    hidden_params=hidden_params,
                    litellm_logging_obj=logging_obj,
                    **(hidden_params.get("additional_headers") or MappingProxyType({})),
                ),
                **callback_headers,
            }
        )

    @staticmethod
    def _get_deployment_model_name(
        litellm_logging_obj: LiteLLMLoggingObj | None,
    ) -> str | None:
        """Extract the underlying deployment model string (e.g. ``azure/gpt-4o``).

        The router rewrites the response ``model`` field to the model-group alias
        the client requested, so neither the response body nor the existing
        headers expose the concrete deployment model. The router records it under
        ``litellm_params`` metadata as ``deployment``, so read it back from there.
        """
        litellm_params: Final = getattr(litellm_logging_obj, "litellm_params", None)
        if not isinstance(litellm_params, dict):
            return None
        for key in ("litellm_metadata", "metadata"):
            metadata = litellm_params.get(key, {}) or {}
            deployment = metadata.get("deployment")
            if deployment:
                return deployment
        return None

    @staticmethod
    def _response_cost_from_logging_obj(
        *,
        response: Any,
        logging_obj: LiteLLMLoggingObj,
    ) -> float | str:
        """
        Recover the response cost when the response never recorded one in its
        ``_hidden_params``: Anthropic /v1/messages returns a TypedDict that cannot
        hold the attribute at all, and Google :generateContent carries
        ``_hidden_params`` but no synchronously-populated ``response_cost``. In both
        cases the cost is read back from the logging object instead, recomputing from
        the same calculator only when it has not been stored yet.
        """
        stored_cost: Final = logging_obj.model_call_details.get("response_cost")
        if isinstance(stored_cost, (int, float)):
            return float(stored_cost)
        recomputed_cost: Final = logging_obj._response_cost_calculator(result=response)
        return recomputed_cost if isinstance(recomputed_cost, (int, float)) else ""

    def _debug_log_request_payload(self) -> None:
        """Log request payload at DEBUG level, truncating if too large."""
        if not verbose_proxy_logger.isEnabledFor(logging.DEBUG):
            return
        _payload_str: Final = json.dumps(self.data, default=str)
        if len(_payload_str) > MAX_PAYLOAD_SIZE_FOR_DEBUG_LOG:
            verbose_proxy_logger.debug(
                "Request received by LiteLLM: payload too large to log (%d bytes, limit %d). Keys: %s",
                len(_payload_str),
                MAX_PAYLOAD_SIZE_FOR_DEBUG_LOG,
                (list(self.data.keys()) if isinstance(self.data, dict) else type(self.data).__name__),
            )
        else:
            verbose_proxy_logger.debug(
                "Request received by LiteLLM:\n%s",
                _payload_str,
            )

    async def base_process_llm_request(
        self,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        route_type: ProxyRouteType,
        proxy_logging_obj: ProxyLogging,
        general_settings: dict[str, object],
        proxy_config: ProxyConfig,
        select_data_generator: Callable[..., object] | None = None,
        llm_router: Router | None = None,
        model: str | None = None,
        user_model: str | None = None,
        user_temperature: float | None = None,
        user_request_timeout: float | None = None,
        user_max_tokens: int | None = None,
        user_api_base: str | None = None,
        version: str | None = None,
        is_streaming_request: bool | None = False,
        contents: list[object] | None = None,
        skip_pre_call_logic: bool = False,
    ) -> Any:
        """Run the request, sending SSE keepalives while the upstream is still silent.

        Everything below this point, the upstream call included, happens before the
        proxy can write a byte, so a slow time-to-first-token leaves the response
        idle. See ``open_sse_before_first_byte``; unwrapped unless an operator sets
        ``litellm_settings.sse_keepalive_ping_interval_seconds``.
        """

        async def _audit_late_failure(exc: Exception) -> HTTPException | None:
            # Once a keepalive is on the wire this can no longer raise, so the
            # caller's `except` never runs its own post_call_failure_hook.
            return await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=exc,
                request_data=self.data,
            )

        return await open_sse_before_first_byte(
            self._process_llm_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type=route_type,
                proxy_logging_obj=proxy_logging_obj,
                general_settings=general_settings,
                proxy_config=proxy_config,
                select_data_generator=select_data_generator,
                llm_router=llm_router,
                model=model,
                user_model=user_model,
                user_temperature=user_temperature,
                user_request_timeout=user_request_timeout,
                user_max_tokens=user_max_tokens,
                user_api_base=user_api_base,
                version=version,
                is_streaming_request=is_streaming_request,
                contents=contents,
                skip_pre_call_logic=skip_pre_call_logic,
            ),
            ping_interval_seconds=ttft_keepalive_interval(self.data, llm_router),
            on_late_failure=_audit_late_failure,
        )

    # 【作用】处理一次模型请求的核心流程：调用前准备，把请求路由给供应商，再按流式和非流式两条路径分别收尾。
    # chat、responses 等接口共用它。课程 1.1 说的“通用请求处理”就是这个方法。
    # 【调用方】同类的 `base_process_llm_request`，它在外面又包了一层 `open_sse_before_first_byte`。
    # 包一层的用途：符合 SSE 条件且已配置间隔时，上游迟迟未返回也能给客户端发保活注释。
    # 【入参】`self.data` 是解析后的请求体，例如 `{"model": "support-chat", "messages": [...]}`。
    # `messages` 可包含 `{"role": "user", "content": "客户问退款怎么处理"}`。其余参数在下面逐行说明。
    # 【返回】处理后的回答对象，或提前返回 `Response`、`StreamingResponse` 等不同类型的对象。
    # 返回标注 `Any` 来自标准库 `typing`，这里不在类型检查时限定具体的响应类型。
    # 【异常】钩子拦截和供应商错误可能向外抛出。流式首块的某些错误会直接构造 JSON 错误响应。
    # 语法：缩进 4 格说明它是类的实例方法，和上一个方法平级，不是嵌套在别的函数里的函数。
    # `async def` 定义协程函数，第一个参数 `self` 指向当前这个 `ProxyBaseLLMRequestProcessing` 实例。
    async def _process_llm_request(
        # `self`：当前这个处理对象。创建它时传入的请求体保存在 `self.data` 里。
        self,
        # `request`：FastAPI 的原始 HTTP 请求对象，类型 `Request` 来自第三方库 fastapi。
        # 这里用它的 `headers` 和 `scope`。
        request: Request,
        # `fastapi_response`：接口函数的那个空 `Response` 对象（fastapi）。本方法在末尾把 `x-litellm-*` 响应头写进它。
        fastapi_response: Response,
        # `user_api_key_dict`：调用方的身份信息，类型 `UserAPIKeyAuth` 是 litellm 内部的 Pydantic 模型。
        # 它定义在 litellm.proxy._types，由 key 的信息校验并构造出来，类似遵循 `Codable` 的 struct。
        # 后面算响应头时，要用它里面这把 key 的额度和已花费金额。
        user_api_key_dict: UserAPIKeyAuth,
        # `route_type`：这条请求走哪条处理路径的名字，例如 `"acompletion"` 是 chat，`"aresponses"` 是 Responses API。
        # `ProxyRouteType` 是本文件里定义的类型别名，是一组允许的字符串字面量（`Literal`）。
        route_type: ProxyRouteType,
        # `proxy_logging_obj`：网关的日志与钩子管理器，类型 `ProxyLogging` 是 litellm 内部的类。
        # 它定义在 litellm.proxy.utils，调用前、调用中、调用后的各种钩子都通过它触发。
        proxy_logging_obj: ProxyLogging,
        # `general_settings`：网关配置里 `general_settings` 那一段。
        # 类型标注 `dict[str, object]` 表示键是字符串、值类型不限的字典。
        # 这里直接读 `cancel_on_disconnect`，还会把整份配置交给调用前准备和流式响应构造器。
        general_settings: dict[str, object],
        # `proxy_config`：litellm 内部 `litellm.proxy.proxy_server.ProxyConfig` 的实例。
        # 准备阶段可用它查 key 和 team 的 Router 设置。
        proxy_config: ProxyConfig,
        # `select_data_generator`：可选的回调参数。传了的话，流式响应用它把模型的流包装成 SSE 数据生成器。
        # 标准库 `collections.abc` 的 `Callable` 描述可调用对象。此处 `...` 不限制它的签名。
        # `| None` 表示也可以不用回调。`object` 则是对返回值的宽泛标注。
        # `= None` 是默认值，调用方可以不传。
        select_data_generator: Callable[..., object] | None = None,
        # `llm_router`：Router 对象，`Router` 来自 litellm.router（litellm 内部）。没有配置模型列表时是 `None`。
        # 课程里“Router 为每个请求选择一个部署”就是它在做。
        llm_router: Router | None = None,
        # `model`：URL 路径里带的模型名，例如课程里 Support 应用请求的 `support-chat`。不是从路径来时是 `None`。
        model: str | None = None,
        # `user_model`：服务启动时可设置的模型名。准备阶段把它作为 `completion_model` 之后的模型候选。
        user_model: str | None = None,
        # `user_temperature`：服务启动时可设置的温度。准备阶段在它为真值时会覆盖请求体里的 `temperature`。
        user_temperature: float | None = None,
        # `user_request_timeout`：服务侧超时设置，单位秒。为真值时会写入请求体的 `request_timeout`。
        user_request_timeout: float | None = None,
        # `user_max_tokens`：服务侧最大输出 token 数。为真值时会写入请求体的 `max_tokens`。
        user_max_tokens: int | None = None,
        # `user_api_base`：服务侧供应商接口基址。为真值时会写入请求体的 `api_base`。
        user_api_base: str | None = None,
        # `version`：网关的 litellm 版本号，会交给准备阶段，并用于生成 `x-litellm-version` 响应头。
        version: str | None = None,
        # `is_streaming_request`：调用方额外给的“这是流式请求”标记。
        # 有的接口不靠请求体的 `stream` 字段判断，而是直接告诉这里。
        is_streaming_request: bool | None = False,
        # `contents`：可选的内容列表，多模态类接口会用到。传了的话下面会写进 `self.data["contents"]`。
        contents: list[object] | None = None,  # Add contents parameter
        # `skip_pre_call_logic`：为 `True` 时跳过调用前准备，直接用请求体里已有的日志对象。
        # 调用方必须保证前面已经做过准备。
        # 带默认值的参数可以省略。没有写 `*` 限制，所以既能按位置传，也能用 `参数名=值` 传。
        skip_pre_call_logic: bool = False,
    ) -> Any:
        """
        Common request processing logic for both chat completions and responses API endpoints
        """
        # 记下客户端请求的模型名，后面写回响应的 `model` 字段时用它。课程里就是 `support-chat`。
        # `get_client_requested_model` 是 litellm 内部函数，定义在 litellm.proxy.common_utils.http_parsing_utils。
        # 它读取鉴权阶段记在 `request.scope` 里的模型名，没有时返回 `None`。
        # `Final` 来自标准库 `typing`，表示变量不应重新赋值，类似 Swift 的 `let`。
        # `A or B`：`A` 是假值（这里是 `None` 或空字符串）时才求值并取 `B`。
        # 所以鉴权阶段没记下模型名时，退回到请求体里的 `model`。
        client_model: Final = get_client_requested_model(request) or self.data.get("model")
        # 保证类型：`client_model` 是字符串就原样保留，否则当成没有（`None`）。
        # `X if 条件 else Y` 是条件表达式，条件为真取 `X`，否则取 `Y`。`Final[str | None]` 是带具体类型的 `Final` 标注。
        requested_model_from_client: Final[str | None] = client_model if isinstance(client_model, str) else None
        # 启用 DEBUG 时记录请求体。序列化后的文本超过长度阈值时，只记长度、阈值和字段名。
        self._debug_log_request_payload()

        # 分支一：调用方声明“调用前准备已经做过了”。这时不再重做准备，只把现成的日志对象取出来。
        if skip_pre_call_logic:
            # 从请求体里取出之前准备阶段存进去的日志对象，准备阶段把它写在了 `data["litellm_logging_obj"]` 里。
            # 它是 `Logging` 类的实例，定义在 litellm.litellm_core_utils.litellm_logging。
            # 它记录这次调用的参数、耗时和花费。
            logging_obj = self.data.get("litellm_logging_obj")
            # 防御性检查：说了跳过准备，却找不到日志对象，说明调用方用错了参数。
            if logging_obj is None:
                # 抛出 `ValueError`，它是 Python 内置异常，表示参数值不合法。
                # `raise` 会立刻结束本方法，异常一路向上传，请求以错误返回。
                # 下面两行是错误信息，写在相邻的两个字符串字面量里，Python 会把相邻的字符串自动拼成一个。
                raise ValueError(
                    # 错误信息前半段：`skip_pre_call_logic=True` 要求 `data` 里已经设置了 `litellm_logging_obj`。
                    "skip_pre_call_logic=True requires litellm_logging_obj to be set in data. "
                    # 错误信息后半段：使用这个参数之前，必须已经调用过 `common_processing_pre_call_logic`。
                    # 它就是做调用前准备的函数。
                    "Ensure common_processing_pre_call_logic was called before using this parameter."
                )
        # 分支二（正常情况）：现场做调用前准备。课程 1.4 说的“通用准备”指的就是这个函数。
        # 它负责解析模型、补上默认参数、创建日志对象。
        else:
            # 做调用前准备，返回两个值并分别赋给 `self.data` 和 `logging_obj`。逗号赋值是元组解包，左边按位置各接一个。
            # `_pre_call_with_fallbacks` 是同类的方法，内部调用 `common_processing_pre_call_logic`。
            # 撞上本地限流且允许 fallback 时，它按配置依次尝试备用模型，直到有一个通过准备。
            self.data, logging_obj = await self._pre_call_with_fallbacks(
                # 把原始请求对象传下去，准备阶段从里面读请求头等信息。
                request=request,
                # 网关的一般设置。
                general_settings=general_settings,
                # 日志与钩子管理器，准备阶段要通过它触发 `pre_call` 钩子。
                proxy_logging_obj=proxy_logging_obj,
                # 调用方身份，供准备阶段读取 key 的模型别名，执行调用前检查并交给钩子。
                user_api_key_dict=user_api_key_dict,
                # litellm 版本号。
                version=version,
                # 网关配置对象。
                proxy_config=proxy_config,
                # 配置里的默认模型。
                user_model=user_model,
                # 配置里的默认温度。
                user_temperature=user_temperature,
                # 配置里的默认超时时间。
                user_request_timeout=user_request_timeout,
                # 配置里的默认最大输出 token 数。
                user_max_tokens=user_max_tokens,
                # 配置里的默认接口地址。
                user_api_base=user_api_base,
                # URL 路径里的模型名。
                model=model,
                # 处理路径的名字。
                route_type=route_type,
                # Router，准备阶段查模型信息时用。
                llm_router=llm_router,
            )

        # Defer async logging when post-call guardrails are configured so the
        # StandardLoggingPayload is built after guardrails write to metadata.
        # Cache the result to avoid scanning litellm.callbacks twice.
        # 判断有没有配置 `post_call` 护栏，也就是在回答生成之后才运行的检查。
        # 有的话，写花费日志要推迟到护栏跑完，这样日志里才有护栏的结果。
        # `_has_post_call_guardrails` 是同类的静态方法。
        # 它查 `litellm` 包的 `callbacks`，只把显式注册 `post_call` 的 `CustomGuardrail` 算进去。
        _post_call_guardrails_active: Final = self._has_post_call_guardrails()

        # Non-streaming: defer the create_task in wrapper_async so the
        # SLP is built after guardrails write to metadata.  Streaming
        # uses a separate closure mechanism (see below).
        #
        # Edge case: if _is_streaming_request is False but the response
        # turns out to be a CustomStreamWrapper (rare provider behavior),
        # wrapper_async exits early before the _defer_async_logging block
        # so _enqueue_deferred_logging is never stored — the finally
        # block is a no-op.  The CSW path handles this correctly via
        # _on_deferred_stream_complete, which fires its own logging.
        # 只针对“配置了调用后护栏的非流式请求”：打开日志对象的延迟开关。
        # `A and not B`：`A` 为真并且 `B` 为假时成立。右边的条件在下一行才写完。
        if _post_call_guardrails_active and not self._is_streaming_request(
            # 传入请求体。`_is_streaming_request` 是同类的方法，会看里面的 `stream` 字段是不是 `True`。
            data=self.data, is_streaming_request=is_streaming_request
        # 同时传入调用方给的流式标记，两者任一为真就算流式请求。
        ):
            # 打开延迟开关。SDK 调供应商成功后，本来会立刻把成功日志丢到后台执行。
            # 看到这个开关后，它改为把那项后台工作暂存在日志对象上，等下面护栏跑完再触发。
            # 流式请求不打开它：流式的日志要等整个流结束才写，走的是另一套机制。
            # 那套机制见下面 `_arm_deferred_stream_dispatch` 那里。
            logging_obj._defer_async_logging = True

        # 准备一个空列表，存放要并发执行的任务。下面会放进去两个：调用中钩子和供应商请求。
        # `asyncio.create_task` 是 Python 标准库 `asyncio` 的函数。
        # 它把协程包装成 Task 交给事件循环，当前代码不用停下来等它。
        tasks: Final = []
        # Start the moderation check (during_call_hook) as early as possible
        # This gives it a head start to mask/validate input while the proxy handles routing
        # 把“调用中钩子”的任务放进列表。默认调度下，事件循环在当前协程让出控制权后才有机会执行它。
        # `list.append(x)` 把 `x` 加到列表末尾。右括号在下面，括号里的内容跨了多行。
        tasks.append(
            # 见上面关于 `asyncio.create_task` 的说明。这里没有 `await`，所以不会等钩子跑完。
            asyncio.create_task(
                # 调用中钩子，定义在 litellm/proxy/utils.py 的 `ProxyLogging.during_call_hook`。
                # 它并发执行适用于本请求的调用中护栏和旧版审核回调，例如对输入做审核。回调的异常会向外传播。
                # 它是课程说的“调用中钩子与供应商工作并发运行”的一半，另一半是下面的供应商请求。
                proxy_logging_obj.during_call_hook(
                    # 传同一份请求字典。钩子可就地修改它，不过与发往供应商的任务并发，不能假定修改一定先完成。
                    data=self.data,
                    # 调用方身份，护栏按 key 或团队决定自己是否生效。
                    user_api_key_dict=user_api_key_dict,
                    # 把处理路径的名字作为调用类型传给护栏。
                    call_type=route_type,
                )
            )
        )

        # Pass contents if provided
        # 调用方传了 `contents` 才进入。`if x` 把 `x` 当布尔值用，`None` 和空列表都算假。
        if contents:
            # 把非空 `contents` 并入路由输入，供支持该字段的调用路径读取。
            self.data["contents"] = contents

        ### ROUTE THE REQUEST ###
        # Do not change this - it should be a constant time fetch - ALWAYS
        # 路由分发：根据请求选出该走的路径，拿到“供应商请求”本身。课程 1.1 的“路由分发”说的就是它。
        # `route_request` 定义在 litellm/proxy/route_llm_request.py。按那边签名上的注释，返回值是一个还没有执行的协程。
        # 也就是说这里拿到的是“准备好的供应商请求”，真正发请求要等下面把它放进任务里执行。
        # `await` 在这里等的是分发这个动作本身，不是供应商的回答。
        llm_call: Final = await route_request(
            # 请求体，分发时按里面的 `model` 等字段选路径。
            data=self.data,
            # 处理路径的名字，决定调用 router 的哪个方法。
            route_type=route_type,
            # Router，有它就经 router 发请求，没有就直接调用 SDK。
            llm_router=llm_router,
            # 配置里的默认模型。
            user_model=user_model,
            # 调用方身份。
            user_api_key_dict=user_api_key_dict,
        )
        # 把供应商调用调度成 Task。此时它和上面的钩子都可运行，无需先等待钩子结束。
        # 这就是课程说的“调用中钩子与供应商工作并发运行”发生的位置。
        # `with_proxy_compaction_executor` 是 litellm 内部函数，定义在 litellm.proxy.native_compaction。
        # 它把供应商协程放进一个上下文里执行。
        # 在这个上下文里，内部逻辑如果要做“原生上下文压缩”能取到专用回调。
        # 它内部最后是 `return await call`，所以拿到的仍是供应商的回答。
        llm_call_task: Final = asyncio.create_task(with_proxy_compaction_executor(llm_call, request))
        # 把供应商请求的任务也放进列表。现在列表里有两个任务，调用中钩子在前，供应商请求在后，下面按这个顺序取结果。
        tasks.append(llm_call_task)

        # `asyncio.gather(*tasks)` 等列表里的任务全部完成，结果按传入顺序组成一个列表。
        # 传入的是 Task，所以 `gather` 立刻返回一个可以 `await` 的 Future，这里先不等，留到下面的 `try` 里再等。
        # `*tasks` 里的 `*` 是解包：把列表拆成一个个位置参数，相当于 `gather(tasks[0], tasks[1])`。
        llm_responses: Final = asyncio.gather(*tasks)  # run the moderation check in parallel to the actual llm api call

        # 开始一段可能失败的等待。无论成功还是失败，`finally` 里的清理都必须执行。
        try:
            # 如果配置里打开了 `cancel_on_disconnect`：客户端中途断开时要取消供应商请求，下面走带断线监听的等法。
            # `dict.get(键, 默认值)`：键不存在时返回默认值，这里是 `False`。
            if general_settings.get("cancel_on_disconnect", False):
                # `_await_llm_call_cancelling_on_disconnect` 是本文件里的函数：另起一个任务监听客户端是否断开。
                # 监听到断开时取消收集两个任务的 Future，并把这次取消转换成状态码 499 的 HTTP 异常。
                responses = await _await_llm_call_cancelling_on_disconnect(request, llm_responses)
            # 没打开断线取消时，直接等两个任务都完成。
            else:
                # 挂起当前协程而非阻塞线程。两项任务都成功后才拿到结果。
                # 结果是一个列表：第 0 个是钩子的返回值，第 1 个是供应商的回答。
                # 两个任务里任何一个抛了异常，例如调用中钩子拦截了请求，这一行就会抛出，不会走到下面。
                responses = await llm_responses
        # `finally` 块无论有没有异常都会执行，用来收尾。
        finally:
            # 调用本文件的清理函数，取消未完成任务再等待它们收尾，忽略清理遇到的取消和普通异常。
            # 正常结束时两个任务都已完成，这里什么都不做。
            await _cancel_pending_gather_tasks(tasks)

        # 取出供应商的回答。课程里 Support 应用要显示的回答就在这个对象里。
        # 它是 SDK 统一后的响应对象，例如 `ModelResponse`。
        response = responses[1]

        # 先做一个“没有出错”的标记。下面的处理出错时会把它改成 `True`，`finally` 块里据此决定要不要补写日志。
        # 它没有用 `Final` 标注，因为之后要被重新赋值。
        _exception_raised = False
        # 下面是“拿到回答之后的处理”：整理回答上的元数据，流式就提前返回，非流式跑调用后钩子。
        # 遇到普通异常会设置标记并原样抛出。清理根据标记决定日志如何收尾。
        try:
            # 取出回答上挂着的内部元数据 `_hidden_params`：服务这次请求的部署 id、接口地址、缓存 key、本次花费等。
            # 这些是内部字段，不直接作为公开 JSON 返回，但其中一部分会被挑出来生成响应头。
            # `get_hidden_params_dict` 来自 litellm.router_utils.add_retry_fallback_headers，是 litellm 内部函数。
            # 回答是 dict 就读它的 `_hidden_params` 键，否则读同名属性，统一返回 dict。
            hidden_params = get_hidden_params_dict(response)
            # 找出是哪个部署服务了这次请求，得到它的 id。
            # `_get_model_id_from_response` 是同类的静态方法。
            # 它优先读元数据里的 `model_id`，没有就退回到请求体 `litellm_metadata` 里的 `model_info.id`。
            model_id: Final = self._get_model_id_from_response(hidden_params, self.data)

            # 一次取出三个值并分别赋给三个变量，这叫元组解包。小括号跨了三行，到下面 `)` 结束。
            cache_key, api_base, response_cost = (
                # 取响应上记录的缓存 key，例如命中缓存时写入的标识。`or ""` 将假值转为空字符串。
                hidden_params.get("cache_key", None) or "",
                # 实际请求的供应商接口地址，没有就是空字符串。
                hidden_params.get("api_base", None) or "",
                # 取本次调用花费。缺失时用空字符串，`or ""` 也会把数值 `0.0` 转成空字符串。
                hidden_params.get("response_cost", None) or "",
            )
            # 再一次元组解包，这次取两个值。
            fastest_response_batch_completion, additional_headers = (
                # 批量竞速返回暂存的标记。Router 选到获胜结果时将它设为 `True`，缺失时为 `None`。
                hidden_params.get("fastest_response_batch_completion", None),
                # 从内部元数据取扩展响应头，也可能包含路由附上的 fallback 计数。假值统一用空字典。
                hidden_params.get("additional_headers", {}) or {},
            )

            # Post Call Processing
            # 有 Router 才能查部署记录。没配置模型列表时 `llm_router` 是 `None`，跳过。
            if llm_router is not None:
                # 按部署 id 查出这个部署的完整配置，写进请求体。后面写日志时要记下“请求发给了哪个部署”。
                # `Router.get_deployment` 定义在 litellm/router.py，内部用 id 到下标的映射，一次就能查到。
                self.data["deployment"] = llm_router.get_deployment(model_id=model_id)
            # 后台把这次调用的状态更新为“成功”，不等待它完成。
            # 只有配置了 Slack 告警时它才有实际动作：把状态写进缓存，供告警逻辑判断有没有请求卡住。
            asyncio.create_task(
                # `update_request_status` 定义在 litellm/proxy/utils.py 的 `ProxyLogging` 里。
                proxy_logging_obj.update_request_status(
                    # 准备阶段登记的调用 ID。它可能沿用合法的请求头值，用于定位本次调用的缓存状态。
                    litellm_call_id=self.data.get("litellm_call_id", ""),
                    # 状态值，固定是 `"success"`。
                    status="success",
                )
            )
            # 流式分支的入口：请求要求流式，或者供应商返回的本身就是一个流，就走这里。
            if self._is_streaming_request(
                # 传入请求体，方法里检查它的 `stream` 字段。
                data=self.data, is_streaming_request=is_streaming_request
            # `or` 的右边：即使请求没要流式，只要回答对象是异步生成器，也按流式处理。
            # 同类方法使用标准库 `inspect.isasyncgen` 和异步迭代器类型判断，能识别自定义的流包装对象。
            ) or self._is_streaming_response(response):  # use generate_responses to stream responses
                # 先声明“最终要发给客户端的流”并置为空。
                # 三种流式路径里谁拿到了生成器谁给它赋值，最后统一判断它是不是 `None`。
                # 类型标注读作“产出 `str` 的异步生成器，或者 `None`”。`AsyncGenerator` 来自标准库 `collections.abc`。
                selected_data_generator: AsyncGenerator[str, None] | None = None
                # Call response headers hook for streaming success
                # 给各个回调一个机会追加响应头。`post_call_response_headers_hook` 定义在 litellm/proxy/utils.py。
                # 它把所有回调返回的头合并成一个 dict，没有回调返回头就是空 dict。
                stream_callback_headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
                    # 请求体，回调按它决定加什么头。
                    data=self.data,
                    # 调用方身份。
                    user_api_key_dict=user_api_key_dict,
                    # 供应商的回答。
                    response=response,
                    # 原始请求头。`request.headers` 是只读的多值对象，`dict(...)` 把它转成普通字典。
                    request_headers=dict(request.headers),
                )
                # 生成流式响应要带的 `x-litellm-*` 响应头：调用 id、部署 id、接口地址、花费。
                # 还包括这把 key 的额度和已花费金额等。
                # `_stream_response_headers` 是同类的方法：用 `get_custom_headers` 组装头。
                # 再并入回调给的头，包成只读映射。
                custom_headers: Final = self._stream_response_headers(
                    # 回答上的内部元数据，头的数值大多来自这里。
                    hidden_params=hidden_params,
                    # 调用方身份，取额度和已花费金额。
                    user_api_key_dict=user_api_key_dict,
                    # 日志对象，取调用 id。
                    logging_obj=logging_obj,
                    # litellm 版本号。
                    version=version,
                    # 回调给的头。没有时用标准库 `types.MappingProxyType` 把空字典包装成只读映射。
                    callback_headers=stream_callback_headers or MappingProxyType({}),
                )

                # 【作用】重新算一遍流式响应头。
                # 流式回答在第一个分块到来之前可能发生 fallback 换了部署，头的数值要按新部署重新生成。
                # 【调用方】下面的 `create_response`，它在缓冲完第一个分块后调用。
                # 这是定义在方法里面的函数，可以直接使用外面的 `response`、`hidden_params` 等变量。
                # 【返回】一个从头名到头值的映射。
                # `Mapping` 来自标准库 `collections.abc`，是 dict 这类键值映射的抽象类型。
                # 小括号里是空的，表示没有参数。
                async def refresh_stream_headers() -> Mapping[str, str]:
                    """`custom_headers` rebuilt for whichever deployment served the stream."""
                    # 调用和上面一样的方法，只有元数据的来源不同，见下一个参数。
                    return self._stream_response_headers(
                        # 用括号包住一个条件表达式，跨了 4 行。下面依次是条件为真时的值、判断条件、条件为假时的值。
                        hidden_params=(
                            # 条件为真时取的值：从回答对象上重新读取元数据，反映换过的部署。
                            get_hidden_params_dict(response)
                            # 只有 `fallback_headers_adopted` 为真值时才换用新元数据，表示对象已经采用备用流的头信息。
                            # `getattr(对象, 属性名, 默认值)` 读取属性，属性不存在时返回默认值，不报错。
                            if getattr(response, "fallback_headers_adopted", False)
                            # 条件为假时仍用一开始取出的那份元数据。
                            else hidden_params
                        ),
                        # 调用方身份，和上面一致。
                        user_api_key_dict=user_api_key_dict,
                        # 日志对象。
                        logging_obj=logging_obj,
                        # litellm 版本号。
                        version=version,
                        # 回调给的头，处理方式与上面相同。
                        callback_headers=stream_callback_headers or MappingProxyType({}),
                    )

                # Preserve the original client-requested model (pre-alias mapping) for downstream
                # streaming generators. Pre-call processing can rewrite `self.data["model"]` for
                # aliasing/routing, but the OpenAI-compatible response `model` field should reflect
                # what the client sent.
                # 客户端请求时有模型名才进入。空字符串和 `None` 都算假。
                if requested_model_from_client:
                    # 把客户端请求的原始模型名另外存一份。
                    # 前面的准备阶段可能为了别名和路由改写过 `self.data["model"]`。
                    # 下游流生成器可用它回写对客户端可见的 `model`，具体是否回写由对应的生成器决定。
                    self.data["_litellm_client_requested_model"] = requested_model_from_client

                # 有调用后护栏时，流式的成功日志要等整个流结束、护栏检查完再写，否则日志里没有护栏的结果。
                if _post_call_guardrails_active:
                    # `_arm_deferred_stream_dispatch` 是同类的方法。
                    # 它给 SDK 流包装器或支持的 Anthropic、Responses 流挂结束回调，裸透传流不挂这个回调。
                    # 流的最后一段处理完时，由 `ProxyLogging._fire_deferred_stream_logging` 触发它去写日志。
                    self._arm_deferred_stream_dispatch(
                        # 供应商的回答，也就是那个流。
                        response=response,
                        # 处理路径的名字，方法内部按它区分不同的流类型。
                        route_type=route_type,
                        # 调用方身份。
                        user_api_key_dict=user_api_key_dict,
                        # 日志对象，闭包就挂在它上面。
                        logging_obj=logging_obj,
                    )

                # 第一种流式路径：通用模型透传。响应可能是供应商协议的原始字节，例如 Bedrock 事件流。
                if route_type == "allm_passthrough_route":
                    # 尝试从上游响应对象读取 HTTP 头。只有异步迭代器而没有 `headers` 属性时得到 `None`。
                    upstream_response_headers: Final = getattr(response, "headers", None)
                    # 决定最终透传哪些头。括号允许把这条条件表达式拆成多行。
                    streaming_headers: Final = (
                        # 合并上游和网关的头。此方法会过滤上游的 `connection`、`set-cookie` 等头，同名键用网关值覆盖。
                        ProxyBaseLLMRequestProcessing._merge_passthrough_streaming_headers(
                            # 上游服务实际返回的头，作为转发头的来源。
                            response_headers=upstream_response_headers,
                            # 网关刚生成的头，包括调用 ID 和响应头钩子补充的字段。
                            custom_headers=custom_headers,
                        )
                        # 只有上游响应带 `headers` 时才调用合并方法，空字典也算提供了头。
                        if upstream_response_headers is not None
                        # 裸迭代器没有自己的头，直接使用之前生成的网关头。
                        else custom_headers
                    )

                    # Check if response is an async generator
                    # 检查对象本身是不是异步生成器或异步迭代器。这里不单信客户端传的流式标记。
                    if self._is_streaming_response(response):
                        # 这层分支另外检查协程对象。普通协程本身并不会通过前面的异步迭代器检测。
                        if asyncio.iscoroutine(response):
                            # 如果走到这一支，就先等待协程，拿到它返回的迭代对象。
                            generator = await response
                        # 通常上游已经交回异步迭代器，可以直接消费。
                        else:
                            # 保存迭代器作为响应体来源。这里取对象本身，不会读取第一个分块。
                            generator = response

                        # 只有下面两个条件都满足，才整段缓冲原本可以逐块发给客户端的流。
                        if (
                            # 先检查这次请求实际是否有调用后护栏。只在全局注册而未对本请求启用的护栏不算。
                            self._has_post_call_guardrails_for_passthrough()
                            # 再按供应商和端点检查是否有可改写事件帧的处理器。没有时继续直传，不等整个流结束。
                            and self._passthrough_endpoint_has_stream_guardrail_handler()
                        # 条件在此结束。`and` 会短路，第一项不成立就不检查后面的处理器。
                        ):
                            # `[chunk async for chunk in generator]` 从异步迭代器收齐分块，过程中可以挂起等待。
                            # `b"".join(...)` 用空字节串连接各块，例如 `b'ab'` 和 `b'cd'` 连成 `b'abcd'`。
                            body_bytes: Final = b"".join([chunk async for chunk in generator])
                            # 调用同类的透传流处理方法，等待它把已读完的字节交给对应供应商处理器改写。
                            modified_bytes: Final = await self._handle_event_stream_allm_passthrough_route(
                                # 完整上游事件流的字节串，由处理器按供应商的帧格式读取。
                                body_bytes=body_bytes,
                                # 网关的钩子管理器，事件流处理器借它运行输出处理。
                                proxy_logging_obj=proxy_logging_obj,
                                # 已认证的身份，随流处理交给下面的调用后钩子。
                                user_api_key_dict=user_api_key_dict,
                            )
                            # 为改写后的响应准备新字典。这里从网关的 `custom_headers` 取头，不使用前面的合并结果。
                            response_headers: Final = {
                                # 字典推导式逐项复制头，忽略大小写剔除 `content-length`。
                                # 改写可能改变响应体的字节数，所以不能沿用旧长度。
                                k: v for k, v in custom_headers.items() if k.lower() != "content-length"
                            }
                            # 此时已经收齐响应体，用普通 HTTP `Response` 一次发完，不再把它当作实时出块的流。
                            return Response(
                                # 把护栏处理过的完整字节串作为 HTTP 响应体。
                                content=modified_bytes,
                                # 给缓冲改写这条路径固定返回 200。`status` 来自第三方库 `fastapi`，提供 HTTP 状态常量。
                                status_code=status.HTTP_200_OK,
                                # 媒体类型由供应商处理器决定。Bedrock 用 `application/vnd.amazon.eventstream`。
                                media_type=self._passthrough_event_stream_media_type(),
                                # 应用剔除了旧长度的头，让响应按实际字节数生成长度。
                                headers=response_headers,
                            )

                        # For passthrough routes, stream directly without error parsing
                        # since we're dealing with raw binary data (e.g., AWS event streams)
                        # 否则直接包装上游流。同文件这个 `StreamingResponse` 子类会在发送结束或中断时尝试关闭迭代器。
                        return _UpstreamClosingStreamingResponse(
                            # 把上游迭代器当响应体，每次取一块原始数据，不套 OpenAI 的 SSE 错误解析。
                            content=generator,  # pyright: ignore[reportArgumentType]  # generator-configured StreamingResponse
                            # 上游对象若带 HTTP 状态就沿用，没有 `status_code` 属性时用 200。
                            status_code=getattr(response, "status_code", status.HTTP_200_OK),
                            # 仍按供应商选择媒体类型。没有配置媒体类型时返回 `None`，不另加类型。
                            media_type=self._passthrough_event_stream_media_type(),
                            # 传入上游头与网关头的合并结果，让框架随原始响应体一起发送。
                            headers=streaming_headers,
                        )
                    # 对象不是异步迭代器时，当成带状态码、头和响应体的上游 HTTP 响应处理。
                    else:
                        # 先试非流式透传护栏路径。同类方法只处理符合状态与媒体类型条件的响应，不能处理就返回 `None`。
                        _early = await self._handle_non_streaming_allm_passthrough_route(
                            # 原始上游响应，辅助方法从中取状态码、媒体类型和完整响应体。
                            response=response,
                            # 提供回调管理器，辅助方法用它触发响应头钩子和调用后处理。
                            proxy_logging_obj=proxy_logging_obj,
                            # 调用方身份，交给辅助方法中的钩子。
                            user_api_key_dict=user_api_key_dict,
                            # 网关已计算的头，辅助方法用它与原始上游头合并。
                            custom_headers=custom_headers,
                            # 把原始请求头转成普通字典，供响应头钩子判断应追加什么。
                            request_headers=dict(request.headers),
                        )
                        # 非 `None` 表示辅助方法已准备好完整的 HTTP 响应。
                        if _early is not None:
                            # 直接返回它，不再执行本方法末尾通用的输出处理。
                            return _early
                        # 辅助方法未接管时，使用第三方库 `fastapi.responses` 的 `StreamingResponse` 逐块转发。
                        return StreamingResponse(
                            # `aiter_bytes()` 提供按块异步读取响应体的迭代器，不用先读完整体。
                            content=response.aiter_bytes(),
                            # 保留上游状态码，例如让客户端收到上游的非 200 状态而不是默认 200。
                            status_code=response.status_code,
                            # 加上前面合并的透传头和网关头。
                            headers=streaming_headers,
                        )
                # 第二种路径：Anthropic Messages，需要按该接口的 SSE 事件格式发送数据。
                elif route_type == "anthropic_messages":
                    # Check if response is actually a streaming response (async generator)
                    # Non-streaming responses (dict) should be returned directly
                    # This handles cases like websearch_interception agentic loop
                    # which returns a non-streaming dict even for streaming requests
                    # 只包装实际的流。即便请求指定流式，有些拦截逻辑也可能返回普通 dict，继续走下方非流式收尾。
                    if self._is_streaming_response(response):
                        # 在日志对象上挂断线后的失败回调。若后台继续读流时出错，仍会通知 `post_call_failure_hook`。
                        self._arm_detached_stream_failure_hook(
                            # 把当前调用的日志对象作为回调的挂载位置。
                            logging_obj=logging_obj,
                            # 让回调保留已认证身份，之后处理失败时用它关联调用方。
                            user_api_key_dict=user_api_key_dict,
                            # 保留网关钩子管理器，回调将通过它上报失败。
                            proxy_logging_obj=proxy_logging_obj,
                        )
                        # 用同类的 Anthropic 序列化入口把上游流包装成 SSE 流，例如 `event: message_start` 加 `data:`。
                        selected_data_generator = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                            # 未序列化的上游流，作为每个事件的数据来源。
                            response=response,
                            # 调用方身份，用于生成器中的失败回调等处理。
                            user_api_key_dict=user_api_key_dict,
                            # 处理后的请求数据，供生成器在流生命周期中读取或记入状态。
                            request_data=self.data,
                            # 提供网关钩子管理器，供生成器处理流结束或出错。
                            proxy_logging_obj=proxy_logging_obj,
                            # 原始 HTTP 请求，供生成器在流处理时判定客户端是否断开。
                            request=request,
                            # 提供一个可选的模型名，给 `message_start` 事件里的 `model` 使用。
                            restamp_model=(
                                # 本文件的辅助函数会查 `metadata` 和 `litellm_metadata` 中的原始模型名开关。
                                # 开关为 `True` 时传 `None`，不替换供应商名，否则传客户端起初请求的名字。
                                None if _should_return_raw_model_name(self.data) else requested_model_from_client
                            ),
                        )
                        # 保活包装器来自 litellm 内部模块 litellm.proxy.common_utils.sse_keepalive。
                        # 它在等待下一个事件超时后插入 Anthropic `ping`，也覆盖第一个真实事件到来前的空档。
                        selected_data_generator = wrap_sse_stream_with_keepalive_pings(
                            # 待包装的 SSE 流。保活层继续从它异步读取原本的事件。
                            stream=selected_data_generator,
                            # 取 `litellm` 包的模块级 Anthropic 保活间隔，单位秒。无有效间隔时辅助函数直接返回原流。
                            ping_interval_seconds=litellm.anthropic_sse_ping_interval_seconds,
                        )
                    # Non-streaming response - fall through to normal response handling
                # 其它流式接口若提供了生成器工厂，就走调用方自定义的序列化方式。
                elif select_data_generator:
                    # 用传入的回调构造要返回给客户端的流。例如 chat 路径把模型分块转成 OpenAI 兼容 SSE。
                    selected_data_generator = select_data_generator(
                        # 作为输入的上游响应或流，回调从这里读取待发的内容。
                        response=response,
                        # 向回调传入调用方身份，供它执行记录和错误处理。
                        user_api_key_dict=user_api_key_dict,
                        # 传入处理后的请求数据，包括前面另存的客户端原始模型名。
                        request_data=self.data,
                        # HTTP 请求对象，回调可以用它关联断线和请求状态。
                        request=request,
                    )
                    # Responses API 的 SSE 额外需要登记代码执行容器的归属，否则之后访问容器文件时无法校验归属。
                    if route_type == "aresponses":
                        # 用带登记逻辑的外层生成器替换已有的流。括号只是为了换行，不会创建元组。
                        selected_data_generator = (
                            # 同类的包装方法转发各 SSE 分块，看到完成响应时，会先登记容器归属再放行对应的分块。
                            ProxyBaseLLMRequestProcessing._wrap_responses_stream_for_container_ownership(
                                # 原始上游流，包装器要从它读取 `completed_response`，已序列化的分块不是登记的数据源。
                                original_stream_response=response,
                                # 原来的 SSE 生成器，外层依次转发它产出的字符串。
                                wrapped_generator=selected_data_generator,
                                # 已认证的调用方身份，登记时据此将容器关联到创建者。
                                user_api_key_dict=user_api_key_dict,
                            )
                        )
                # 有生成器才提前返回流式响应。仍是 `None` 时落到下面通用的输出处理。
                if selected_data_generator is not None:
                    # 本文件的 `create_response` 先读首块：首块可确定为错误时返回 JSON 错误，正常时包装成 HTTP 流。
                    return await create_response(
                        # 传入刚选好的生成器，首块和后面的 SSE 正文都从它读取。
                        generator=selected_data_generator,
                        # 标明 HTTP `Content-Type` 是 `text/event-stream`，让客户端按 SSE 拆分帧。
                        media_type="text/event-stream",
                        # 先传当前的网关响应头，首块未能刷新头时仍有头可用。
                        headers=custom_headers,
                        # 传原始请求，让首块等待支持客户端断线处理。
                        request=request,
                        # 传函数本身，不是现在调用。首块读到后再调用它，才能反映首块前已经发生的备用部署切换。
                        refresh_headers=refresh_stream_headers,
                        # 传通用配置，辅助函数据此决定首块错误的 JSON 里是否带调用 ID。
                        general_settings=general_settings,
                    )

            ### CALL HOOKS ### - modify outgoing data
            # If we reach here with a streaming closure still set, it means
            # no early-return route consumed the CSW (hypothetical fallthrough).
            # Clear the closure so guardrails run inline as before — this
            # preserves blocking behavior and avoids double invocation.
            # 能执行到这里说明没有返回流式响应。检查是否还有为流结束准备的回调挂在日志对象上。
            if getattr(logging_obj, "_on_deferred_stream_complete", None):
                # 清掉回调，让护栏在下面直接运行。这样可以拦截当前响应，也不会走两次护栏。
                logging_obj._on_deferred_stream_complete = None

            # 通用透传如果还没返回，先试用专门处理普通 HTTP 响应体的路径。
            if route_type == "allm_passthrough_route":
                # 同类的 `get_custom_headers` 把调用、额度、耗时等数据汇成响应头字典，交给透传处理器使用。
                _non_streaming_custom_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
                    # 认证结果提供 key 的限额、预算和已花费金额，用于对应的 `x-litellm-*` 头。
                    user_api_key_dict=user_api_key_dict,
                    # 把日志对象的本次调用 ID 放进 `x-litellm-call-id`，客户端可用它关联日志。
                    call_id=logging_obj.litellm_call_id,
                    # 实际部署的 ID，用于 `x-litellm-model-id`，和请求里 `support-chat` 这种别名是两回事。
                    model_id=model_id,
                    # 缓存标识，用于 `x-litellm-cache-key`。没有时不输出这个头。
                    cache_key=cache_key,
                    # 上游接口地址。生成头的方法会去掉查询参数再写入 `x-litellm-model-api-base`。
                    api_base=api_base,
                    # 网关版本，用于 `x-litellm-version`。
                    version=version,
                    # 此前从响应内部元数据取出的费用，用于响应费和更新后的 key 消费头。
                    response_cost=response_cost,
                    # 从认证结果读取允许的模型区域，用于区域头。属性不存在时传空字符串。
                    model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                    # 批量竞速路径的标记，存在时会转成文本写到相应的 `x-litellm-*` 头。
                    fastest_response_batch_completion=fastest_response_batch_completion,
                    # 整份请求数据。生成头的方法从它读取限流剩余量、分类费用等信息。
                    request_data=self.data,
                    # 处理前读取的响应内部元数据，供生成头的方法取回调耗时等字段。
                    hidden_params=hidden_params,
                    # 日志对象，供生成头的方法补充部署名称、耗时和费用明细。
                    litellm_logging_obj=logging_obj,
                    # `**` 把字典展开为命名参数。例如 `{"x-upstream-id": "abc"}` 的值会加入额外头。
                    **additional_headers,
                )
                # 尝试根据普通上游响应的媒体类型执行护栏。辅助方法可直接构造改写后的 JSON 或事件流响应。
                _early = await self._handle_non_streaming_allm_passthrough_route(
                    # 上游 HTTP 响应，包含要检查的状态码、头和原始响应体。
                    response=response,
                    # 网关管理器，辅助方法借它触发响应头和调用成功的钩子。
                    proxy_logging_obj=proxy_logging_obj,
                    # 已认证身份，辅助方法转交给这些钩子。
                    user_api_key_dict=user_api_key_dict,
                    # 这一分支生成的网关头，辅助方法把它们与上游头一起处理。
                    custom_headers=_non_streaming_custom_headers,
                    # 把入站 HTTP 头复制成普通字典，供辅助方法内的头部钩子使用。
                    request_headers=dict(request.headers),
                )
                # 赋到 `_early` 的值如果不是 `None`，说明透传辅助方法已经接管了最终响应。
                if _early is not None:
                    # 直接发送透传响应，不再走通用钩子和头部整理，但 `finally` 仍会执行。
                    return _early

            # 调用 litellm 内部的 `litellm/proxy/utils.py:ProxyLogging.post_call_success_hook`。
            # 它运行调用后策略管道、护栏和其它回调。返回的内容可能已被替换，所以要接回到 `response`。
            response = await proxy_logging_obj.post_call_success_hook(
                # 传已处理的请求数据，用于合并模型级护栏、匹配当前请求和记录结果。
                data=self.data,
                # 传调用方身份，用于钩子判断是否适用于这把 key 的请求。
                user_api_key_dict=user_api_key_dict,
                # 传当前的上游响应，作为护栏检查或改写输出的输入。
                response=response,
            )
            # 两个函数来自 litellm 内部模块 litellm.litellm_core_utils.served_output_texts。
            # 先提取护栏处理后的可见文本，例如 `("退款会退回原付款方式",)`，再写进日志对象供日志消费方使用。
            # 提取不出受支持的文本时返回 `None`，记录函数不会写入。
            record_served_output_texts(logging_obj.model_call_details, served_output_texts(response))
        # 接住这段后处理里的 `Exception`，如输出被护栏拒绝。它不捕获所有 `BaseException`。
        except Exception:
            # 记录后处理失败，让下面的清理区分成功返回和抛异常。
            _exception_raised = True
            # 不带参数的 `raise` 重新抛出当前异常，保留错误和回溯，交给外部处理。
            raise
        # 无论提前返回、正常执行完还是抛错，都先经过 `finally` 清理。
        finally:
            # 同类方法消费延迟成功日志的回调。成功就提交，失败就清除但不执行，以免同时记成功和失败。
            ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
                # 提供暂存回调的日志对象。原生 OCR 的日志放行信号也由此方法处理。
                logging_obj=logging_obj,
                # 把当前后处理有没有抛出异常传进去，决定该不该执行成功日志回调。
                exception_raised=_exception_raised,
            )

            # Streaming cleanup: if an exception occurred AND the deferred
            # streaming closure is still set, no streaming route will
            # consume the CSW — the closure is orphaned.  Clear it and
            # fire logging directly to avoid silent loss.
            #
            # On normal streaming returns the closure must stay: CSW calls
            # it at stream end.  _exception_raised is function-scoped and
            # immune to outer exception context, avoiding false positives.
            # 只在后处理捕获异常时检查悬空的流完成回调。正常返回流时保留回调，等流读完。
            if _exception_raised:
                # 读取流完成回调。日志对象没有这项属性时用 `None`。
                _deferred_fn: Final = getattr(logging_obj, "_on_deferred_stream_complete", None)
                # 有回调才需要补救。这时流不会由正常的流式返回路径继续消费。
                if _deferred_fn is not None:
                    # 先清空回调槽，随后直接调度日志处理器，避免后续再次调用这段闭包。
                    logging_obj._on_deferred_stream_complete = None
                    # 保护清理里的任务提交。提交失败只能记日志，不能盖掉本来要抛出的异常。
                    try:
                        # 交给事件循环跑日志处理器，不在当前异常收尾阶段等待任务执行完成。
                        asyncio.create_task(
                            # 用 `Logging.dispatch_success_handlers` 补做流的成功日志分发。
                            logging_obj.dispatch_success_handlers(
                                # 传已经拿到的上游响应对象，不是刚捕获的异常。
                                response,
                                # 这里不额外提供缓存命中状态。
                                cache_hit=None,
                                # 不为这次补发指定新的开始时间。
                                start_time=None,
                                # 也不为这次补发指定新的结束时间。
                                end_time=None,
                                # 跳过仅执行同步处理器的特例。配置要求时仍可能提交旧版同步回调。
                                prefer_async_handlers=True,
                            )
                        )
                    # 这里接住的是提交后台任务时的异常，不是稍后异步任务里的异常。
                    except Exception as e:
                        # litellm 内部 `litellm._logging` 的 `verbose_proxy_logger` 记录补发失败的异常和回溯。
                        verbose_proxy_logger.exception("Error in orphaned streaming async logging: %s", e)

        # 从经过钩子处理后的响应重新读 `_hidden_params`，因为钩子可能改写或换掉了响应。
        hidden_params = get_hidden_params_dict(response)  # get any updated response headers
        # 重新取响应附带的额外头。缺键、`None` 或其它假值都用空字典兜底。
        additional_headers = hidden_params.get("additional_headers", {}) or {}

        # 旧费用是假值且当前响应也没有非 `None` 的费用时，才尝试从日志恢复费用。
        recover_response_cost: Final = not response_cost and hidden_params.get("response_cost") is None
        # 给响应头选定费用值。下面按是否要恢复费用分两条路径。
        computed_cost_for_headers: Final = (
            # 同类方法先读日志里存的数值，未存再按当前响应计算。此行还会把 `0.0` 等假值转为空串。
            self._response_cost_from_logging_obj(response=response, logging_obj=logging_obj) or ""
            # 只在上面判定需要恢复缺失费用时，从日志获取费用。
            if recover_response_cost
            # 否则继续用一开始从响应内部元数据取出的费用。
            else response_cost
        )
        # 再根据调用类型决定响应头里的模型费用是否要归零。
        llm_cost_for_headers: Final = (
            # 被识别为不计费的非推理调用时，响应头用数值 `0.0`。
            0.0
            # litellm 内部 `litellm.litellm_core_utils.internal_call_metadata` 的函数用调用类型、元数据和响应判断。
            # 普通推理调用在类型检查就返回 `False`，不用合并元数据。
            if is_unbilled_non_inference_call_from_params(logging_obj.call_type, logging_obj.litellm_params, response)
            # 其余调用保留刚选定的模型费用。
            else computed_cost_for_headers
        )
        # litellm 内部 `litellm.litellm_core_utils.core_helpers` 的函数选择 `metadata` 或 `litellm_metadata`。
        # 它返回 `(键名, 字典)`，`_` 按惯例表示不用的键名。字典缺失或格式不对时会补到请求中。
        _, request_metadata_bucket = get_or_create_metadata_bucket(self.data)
        # litellm 内部 `litellm.litellm_core_utils.llm_cost_calc.guardrail_cost` 的函数汇总护栏费用。
        guardrail_cost_for_headers: Final = guardrail_information_cost(
            # 读取护栏写到内部元数据的条目。没有条目时传 `None`，费用函数给出 `0.0`。
            request_metadata_bucket.get("standard_logging_guardrail_information")
        )
        # 响应头的总费用由模型费用和护栏费用组成。下面只在有正数护栏费时做加法。
        response_cost_for_headers: Final = (
            # 为了可以做数值加法，模型费用是 `int` 或 `float` 才用它。占位空串等其它类型按零算。
            (llm_cost_for_headers if isinstance(llm_cost_for_headers, (int, float)) else 0.0)
            # 加上这次请求累积的护栏费用。
            + guardrail_cost_for_headers
            # 条件表达式的条件：护栏费用大于零才求上面的和。
            if guardrail_cost_for_headers > 0
            # 否则沿用模型费用原值，包括表示没有费用的空字符串。
            else llm_cost_for_headers
        )

        # Always return the client-requested model name (not provider-prefixed internal identifiers)
        # for OpenAI-compatible responses.
        # 只有前面存到非空的客户端模型名，才运行模型名回写逻辑。
        if requested_model_from_client:
            # 本文件的辅助函数尝试把已有 `model` 改成客户端名，例如从内部部署名改回 `support-chat`。
            # 没有 `model` 字段时不新增。模型回退、Azure Model Router 和批量竞速有单独保留或选名规则。
            _override_openai_response_model(
                # 传要就地修改的响应字典或模型对象。
                response_obj=response,
                # 传保存在调用前的客户端模型名，避免用路由改写后的请求字段。
                requested_model=requested_model_from_client,
                # `f"...{值}"` 会插入当前调用 ID，记录模型名不一致时可据此在日志里定位请求。
                log_context=f"litellm_call_id={logging_obj.litellm_call_id}",
                # 如果元数据要求保留原始模型名，辅助函数直接返回，不做回写。
                return_raw_model_name=_should_return_raw_model_name(self.data),
            )

        # 把生成的头合并到 FastAPI 的响应对象。同名头更新为新值，响应体仍由方法返回。
        fastapi_response.headers.update(
            # 用同一个头部构造器汇总非流式响应的调用标识、费用、耗时和 key 的限额。
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                # 从认证信息读取 key 的当前消费和各类限额。
                user_api_key_dict=user_api_key_dict,
                # 本次调用在日志里的 ID，用于在客户端和网关日志间关联请求。
                call_id=logging_obj.litellm_call_id,
                # 服务这次请求的部署 ID，用于模型 ID 头。
                model_id=model_id,
                # 初次从响应元数据取到的缓存标识，用于缓存头。
                cache_key=cache_key,
                # 初次取得的上游地址，用于不含查询串的接口地址头。
                api_base=api_base,
                # 网关版本号，用于版本头。
                version=version,
                # 使用上面计算的最终费用，可能含护栏费用，区别于透传提前返回时传入的原始费用。
                response_cost=response_cost_for_headers,
                # 从认证对象读取允许的模型区域。没有该属性时用空字符串。
                model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                # 保留之前提取的批量竞速标记，用于构造对应的头。
                fastest_response_batch_completion=fastest_response_batch_completion,
                # 传包含限流和分类信息的请求数据，供构造器补充相关头。
                request_data=self.data,
                # 传护栏之后重新取得的响应元数据，供构造器读取时间等信息。
                hidden_params=hidden_params,
                # 传日志对象，供构造器读取部署名称、耗时和费用拆分。
                litellm_logging_obj=logging_obj,
                # 把刷新后的额外头展开为命名参数，构造器会将额外值转成字符串。
                **additional_headers,
            )
        )

        # 仅对 dict 响应执行下面的键删除。对象形式的内部元数据不在这里处理。
        if isinstance(response, dict):
            # 原地删去 `_hidden_params`，避免内部字段被当成公开 JSON 返回。没有键时 `pop(..., None)` 不报错。
            response.pop("_hidden_params", None)

        # 只有至少一个元数据字典里的 `include_guardrail_response` 显式为 `True`，才尝试附上护栏信息。
        if include_guardrail_response_requested(self.data):
            # 本文件的 `attach_guardrail_information` 会去掉匹配详情等敏感字段，给可扩展的响应附上护栏信息。
            # 支持 dict 和允许额外字段的 Pydantic 对象：返回带新字段的副本，其他类型保持原样。
            response = attach_guardrail_information(  # rebind-ok: response tail rebinds the copied response
                # 传当前响应和请求数据。辅助函数从后者取护栏记录，附到前者的副本里。
                response=response, request_data=self.data
            )

        # Call response headers hook for non-streaming success
        # 在响应体整理好后再触发非流式响应头钩子，允许插件根据最终内容补充 HTTP 头。
        callback_headers = await proxy_logging_obj.post_call_response_headers_hook(
            # 处理后的请求数据，供回调读取路由和上下文。
            data=self.data,
            # 调用方身份，回调可按该身份返回不同的头。
            user_api_key_dict=user_api_key_dict,
            # 传最终处理后的响应，不是最早的上游原件。
            response=response,
            # 原始 HTTP 请求头转成普通字典，供回调共同判断。
            request_headers=dict(request.headers),
        )
        # 只在回调合并结果非空时修改最终头部。
        if callback_headers:
            # 把回调生成的头合并到 FastAPI 响应，同名的网关头会被覆盖。
            fastapi_response.headers.update(callback_headers)

        # litellm 内部 `litellm.proxy.auth.auth_utils` 的企业版限额检查使用 `sys.getsizeof` 测响应对象。
        # 它测 Python 对象大小，不是序列化后的 HTTP 正文字节数。超出配置时抛出状态码 400 的 `ProxyException`。
        await check_response_size_is_safe(response=response)

        # `in {...}` 检查路由名是否属于这个集合。这两条是 Responses API 的创建和读取路径。
        if route_type in {"aresponses", "aget_responses"}:
            # 同类方法尝试登记响应内的代码执行容器归属，供之后访问容器文件时验证。登记出错会记日志。
            await ProxyBaseLLMRequestProcessing._record_container_owners_from_responses_if_needed(
                # 传处理后的响应，登记方法从其中查找实际返回的容器 ID。
                response=response,
                # 传调用方身份，让登记记录能关联后续发起容器操作的主体。
                user_api_key_dict=user_api_key_dict,
            )

        # 把完成收尾的响应交还给接口。对于普通 dict 等返回值，FastAPI 生成 HTTP 正文并带上之前写的头。
        return response

    @staticmethod
    async def _record_container_owners_from_responses_if_needed(
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        """Register code-interpreter containers so follow-up file APIs pass ownership checks."""
        from litellm.proxy.container_endpoints.ownership import (
            record_container_owners_from_responses_response,
        )

        if response is None:
            return

        try:
            await record_container_owners_from_responses_response(
                response=response,
                user_api_key_dict=user_api_key_dict,
            )
        except Exception as e:
            verbose_proxy_logger.exception(
                "Container ownership recording failed after responses call: %s",
                e,
            )

    @staticmethod
    def _extract_completed_responses_response(stream_response: object) -> object:
        """Pull the assembled ``ResponsesAPIResponse`` off a streaming iterator.

        ``ResponsesAPIStreamingIterator`` stores the terminal stream event
        (``response.completed`` / ``response.incomplete`` / ``response.failed``)
        in ``completed_response``; the actual response body hangs off
        that event's ``.response`` attribute. Some iterators store the
        ``ResponsesAPIResponse`` directly. Handle both shapes so the
        container-ownership recording path can walk ``.output`` either way.
        """
        completed: Final = attribute_of(stream_response, "completed_response")
        if completed is None:
            return None
        response_obj: Final = attribute_of(completed, "response")
        if response_obj is not None:
            return response_obj
        return completed

    @staticmethod
    async def _wrap_responses_stream_for_container_ownership(
        original_stream_response: object,
        wrapped_generator: Any,
        user_api_key_dict: UserAPIKeyAuth,
    ):
        """Forward SSE chunks and record container ownership before the terminal chunk goes out.

        Streaming ``/v1/responses`` short-circuits out of
        ``base_process_llm_request`` before the non-streaming ownership
        tail runs. The OpenAI SDK closes the connection at ``data: [DONE]``
        and starlette cancels the body task on disconnect, so a write that
        waits for the generator to finish never lands. The iterator sets
        ``completed_response`` before it hands over its terminal chunk, so
        the ``LiteLLM_ManagedObjectTable`` row is written the moment it
        appears, ahead of the chunk carrying ``response.completed``.
        """
        async for chunk in wrapped_generator:
            completed_obj = ProxyBaseLLMRequestProcessing._extract_completed_responses_response(
                original_stream_response
            )
            if completed_obj is None:
                yield chunk
                continue
            await ProxyBaseLLMRequestProcessing._record_container_owners_from_responses_if_needed(
                response=completed_obj,
                user_api_key_dict=user_api_key_dict,
            )
            yield chunk
            async for remaining_chunk in wrapped_generator:
                yield remaining_chunk
            return
        late_completed_obj: Final = ProxyBaseLLMRequestProcessing._extract_completed_responses_response(
            original_stream_response
        )
        if late_completed_obj is not None:
            await ProxyBaseLLMRequestProcessing._record_container_owners_from_responses_if_needed(
                response=late_completed_obj,
                user_api_key_dict=user_api_key_dict,
            )
            return
        verbose_proxy_logger.warning(
            "Container ownership recording skipped on streaming "
            "/v1/responses: no completed_response on stream "
            "iterator %s. If this stream created any tool "
            "container (e.g. code_interpreter), follow-up "
            "/v1/containers/<id>/files calls will 403 for "
            "non-admin keys.",
            type(original_stream_response).__name__,
        )

    async def base_passthrough_process_llm_request(
        self,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        proxy_logging_obj: ProxyLogging,
        general_settings: dict,
        proxy_config: ProxyConfig,
        select_data_generator: Callable,
        llm_router: Router | None = None,
        model: str | None = None,
        user_model: str | None = None,
        user_temperature: float | None = None,
        user_request_timeout: float | None = None,
        user_max_tokens: int | None = None,
        user_api_base: str | None = None,
        version: str | None = None,
    ):
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            HttpPassThroughEndpointHelpers,
        )

        result: Final = await self.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="allm_passthrough_route",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=model,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

        # Check if result is actually a streaming response by inspecting its type
        if isinstance(result, StreamingResponse):
            return result

        # base_process_llm_request may return a FastAPI Response directly after
        # post-call guardrails buffer and rewrite JSON (e.g. Bedrock Converse passthrough).
        if isinstance(result, Response):
            return result

        upstream: Final = _as_upstream_response(result)
        content: Final = await upstream.aread()
        return Response(
            content=content,
            status_code=upstream.status_code,
            headers=HttpPassThroughEndpointHelpers.get_response_headers(
                headers=upstream.headers,
                custom_headers=dict(fastapi_response.headers),
            ),
        )

    def _arm_detached_stream_failure_hook(
        self,
        logging_obj: LiteLLMLoggingObj,
        user_api_key_dict: "UserAPIKeyAuth",
        proxy_logging_obj: ProxyLogging,
    ) -> None:
        """Let a stream that fails after the client left still reach ``post_call_failure_hook``.

        The client-facing generator reports a mid-stream failure itself, but once
        the client disconnects that generator is gone and the detached upstream
        drain is the only code that sees the provider error. It fires this closure
        so the failed spend is still written and the budget reservation released;
        a replacement error the hook raises has no client left to reach.
        """
        request_data: Final = self.data

        async def _on_detached_stream_failure(exc: Exception) -> None:
            try:
                await proxy_logging_obj.post_call_failure_hook(
                    user_api_key_dict=user_api_key_dict,
                    original_exception=exc,
                    request_data=request_data,
                )
            except HTTPException:
                return

        logging_obj._on_detached_stream_failure = _on_detached_stream_failure

    def _is_streaming_response(self, response: object) -> bool:
        """
        Check if the response object is actually a streaming response by inspecting its type.

        This uses standard Python inspection to detect streaming/async iterator objects
        rather than relying on specific wrapper classes.
        """
        import inspect
        from collections.abc import AsyncGenerator, AsyncIterator

        # Check if it's an async generator (most reliable)
        if inspect.isasyncgen(response):
            return True

        # Check if it implements the async iterator protocol
        if isinstance(response, (AsyncIterator, AsyncGenerator)):
            return True

        return False

    def _is_streaming_request(self, data: dict, is_streaming_request: bool | None = False) -> bool:
        """
        Check if the request is a streaming request.

        1. is_streaming_request is a dynamic param passed in
        2. if "stream" in data and data["stream"] is True
        """
        if is_streaming_request is True:
            return True
        if "stream" in data and data["stream"] is True:
            return True
        return False

    @staticmethod
    def _has_post_call_guardrails() -> bool:
        """
        True when a guardrail explicitly registers post_call. event_hook=None
        matches all hooks in should_run_guardrail but must not defer async logging
        on non-streaming /chat/completions (no post_call_success_hook flush path).
        """
        for cb in litellm.callbacks:
            if not isinstance(cb, CustomGuardrail):
                continue
            if cb.event_hook is None:
                continue
            if cb._event_hook_is_event_type(GuardrailEventHooks.post_call):
                return True
        return False

    def _has_post_call_guardrails_for_passthrough(self) -> bool:
        """
        True when a post_call guardrail will actually run for THIS request.

        Mirrors the gate in ProxyLogging.post_call_success_hook
        (should_run_guardrail against the request's merged guardrails) so that a
        guardrail registered globally but not configured for this key/team does
        not force the passthrough stream to be buffered into a single
        non-streaming response. An event_hook=None guardrail still counts here
        because should_run_guardrail treats it as matching every hook.
        """
        from litellm.proxy.proxy_server import llm_router
        from litellm.proxy.utils import _check_and_merge_model_level_guardrails

        guardrail_data: Final = _check_and_merge_model_level_guardrails(data=self.data, llm_router=llm_router)
        for cb in litellm.callbacks:
            if not isinstance(cb, CustomGuardrail):
                continue
            if cb.should_run_guardrail(
                data=guardrail_data,
                event_type=GuardrailEventHooks.post_call,
            ):
                return True
        return False

    def _passthrough_endpoint_has_stream_guardrail_handler(self) -> bool:
        """
        True when the resolved passthrough provider AND endpoint have an
        event-stream guardrail handler that can rewrite buffered frames. Only such
        endpoints may have their stream buffered for post-call guardrails; every
        other endpoint must keep streaming so the response is not silently turned
        into a non-streaming body when no content modification would occur (e.g.
        Bedrock invoke-with-response-stream, whose frames the Converse handler
        leaves untouched).
        """
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        return LlmPassthroughRouteHandler.supports_event_stream_de_anonymization(
            self.data.get("custom_llm_provider"),
            self.data.get("endpoint"),
        )

    def _passthrough_event_stream_media_type(self) -> str | None:
        """
        Content-type for a passthrough event-stream response, resolved from the
        provider handler so the proxy stays provider-agnostic. Mirrors the
        upstream content-type the non-streaming path forwards, since the
        streaming generator carries no headers of its own. Used for both the
        buffered (guardrail-rewritten) and the unbuffered relay paths so
        clients that enforce the event-stream content-type (e.g. Claude Code on
        Bedrock invoke-with-response-stream) see the correct header instead of
        no content-type at all, which they fall back to reading as
        application/octet-stream. Returns None for providers with no
        event-stream media type, leaving the response headers unchanged.
        """
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        return LlmPassthroughRouteHandler.event_stream_media_type(self.data.get("custom_llm_provider"))

    async def _handle_non_streaming_allm_passthrough_route(
        self,
        response: _UpstreamHttpResponse,
        proxy_logging_obj: "ProxyLogging",
        user_api_key_dict: "UserAPIKeyAuth",
        custom_headers: Mapping[str, str],
        request_headers: dict[str, str],
    ) -> Response | None:
        if not self._has_post_call_guardrails_for_passthrough():
            return None

        import json as _json

        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            HttpPassThroughEndpointHelpers,
        )

        upstream: Final = _as_upstream_response(response)
        try:
            response_status: Final[int] = upstream.status_code
            content_type: Final[str] = _as_header_reader(upstream.headers).get("content-type", "")
        except AttributeError:
            return None

        if response_status >= 300:
            return None

        is_event_stream: Final = LlmPassthroughRouteHandler.is_event_stream_response(
            self.data.get("custom_llm_provider"), content_type
        )
        if not is_event_stream and "application/json" not in content_type:
            return None

        response_headers: Final = HttpPassThroughEndpointHelpers.get_response_headers(
            headers=upstream.headers,
            custom_headers=custom_headers,
        )
        callback_headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
            data=self.data,
            user_api_key_dict=user_api_key_dict,
            response=upstream,
            request_headers=request_headers,
        )
        if callback_headers:
            response_headers.update(callback_headers)

        if is_event_stream:
            body_bytes = await upstream.aread()
            modified_bytes: Final = await self._handle_event_stream_allm_passthrough_route(
                body_bytes=body_bytes,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
            )
            return Response(
                content=modified_bytes,
                status_code=response_status,
                media_type=content_type,
                headers=response_headers,
            )

        body_bytes = await upstream.aread()
        try:
            parsed: Final = _json.loads(body_bytes)
        except (_json.JSONDecodeError, UnicodeDecodeError):
            return Response(
                content=body_bytes,
                status_code=response_status,
                media_type="application/json",
                headers=response_headers,
            )
        processed: Final = await proxy_logging_obj.post_call_success_hook(
            data=self.data,
            user_api_key_dict=user_api_key_dict,
            response=parsed,
        )
        if isinstance(processed, dict):
            content = _json.dumps(processed).encode()
        else:
            verbose_proxy_logger.debug(
                "allm_passthrough_route: post_call_success_hook returned %s, leaving JSON response unmodified",
                type(processed).__name__,
            )
            content = body_bytes
        return Response(
            content=content,
            status_code=response_status,
            media_type="application/json",
            headers=response_headers,
        )

    async def _handle_event_stream_allm_passthrough_route(
        self,
        body_bytes: bytes,
        proxy_logging_obj: "ProxyLogging",
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> bytes:
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        return await LlmPassthroughRouteHandler.de_anonymize_event_stream(
            body_bytes=body_bytes,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_dict,
            data=self.data,
        )

    @staticmethod
    def _flush_deferred_async_logging(
        logging_obj: Any,
        exception_raised: bool,
    ) -> None:
        """
        Fire the deferred async-success closure stored by wrapper_async, then
        clear the slot.

        Called from the finally block around post_call_success_hook so the
        StandardLoggingPayload is built after post-call guardrails write to
        metadata (deferred logging is enabled for non-streaming requests with
        a registered post_call guardrail).

        On exception (e.g. a post-call guardrail blocks the response), skip
        firing the closure — the exception propagates to post_call_failure_hook
        which writes its own failure spend log via async_failure_handler.
        Firing both produced a duplicate (Success + Failure) entry per request,
        with the Success row exposing the blocked LLM response.

        For streaming early-returns the closure is never stored (wrapper_async
        returns before the deferred block in litellm/utils.py), so this is a
        no-op there.

        Extracted as a static method so tests can exercise the production
        gating logic directly rather than reimplementing the finally block.
        """
        if getattr(logging_obj, "call_type", None) in ("ocr", "aocr"):
            pending: Final = getattr(logging_obj, "_native_pending_logging", None)
            if pending is not None:
                logging_obj._native_pending_logging = None  # rebind-ok: consume the native OCR release signal once
                pending.release(not exception_raised)
        _enqueue_fn: Final = getattr(logging_obj, "_enqueue_deferred_logging", None)
        if _enqueue_fn is None:
            return
        logging_obj._enqueue_deferred_logging = None
        if exception_raised:
            return
        try:
            _enqueue_fn()
        except Exception as e:
            verbose_proxy_logger.exception("Error firing deferred logging: %s", e)

    def _arm_deferred_stream_dispatch(
        self,
        response: object,
        route_type: str,
        user_api_key_dict: "UserAPIKeyAuth",
        logging_obj: LiteLLMLoggingObj,
    ) -> None:
        """
        Streaming with post-call guardrails active: attach a closure that
        ProxyLogging._fire_deferred_stream_logging fires after all guardrail
        end-of-stream blocks complete, so the spend log sees
        guardrail_information.

        Two closure shapes, matching who owns logging for the stream:
        - CustomStreamWrapper (chat completions) stores
          (assembled_response, cache_hit); the closure also runs
          non-apply_guardrail post-call hooks via
          _run_deferred_stream_guardrails.
        - Every other anthropic_messages/aresponses stream gets a closure
          that dispatches on the stored args shape, because the arming site
          cannot tell the producers apart: native iterators store a single
          ready-made logging coroutine to enqueue, while bridged streams
          (LiteLLMCompletionStreamingIterator, and the plain SSE generator
          AnthropicStreamWrapper returns for bridged /v1/messages) share
          their inner CustomStreamWrapper's logging_obj and so store
          (assembled_response, cache_hit); for those the closure only
          dispatches success logging, matching the route's pre-existing
          hook surface.

        Raw async generators from passthrough routes bypass both and would
        orphan the closure, so they are not armed here.

        The router wraps iterators that cannot carry _hidden_params in
        HiddenParamsAsyncIteratorWrapper, so class sniffing runs on the
        unwrapped inner iterator.
        """
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        from litellm.router_utils.add_retry_fallback_headers import HiddenParamsAsyncIteratorWrapper

        unwrapped: Final = response._inner if isinstance(response, HiddenParamsAsyncIteratorWrapper) else response

        if isinstance(unwrapped, CustomStreamWrapper):
            # Intentionally a live reference (not a copy) — mirrors
            # ProxyLogging.post_call_success_hook which also mutates
            # data["guardrail_to_apply"] during iteration.
            _captured_data: Final = self.data
            _captured_user_api_key_dict: Final = user_api_key_dict
            _captured_logging_obj: Final = logging_obj

            async def _on_deferred_stream_complete(assembled_response: object, cache_hit: object) -> None:
                await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                    captured_data=_captured_data,
                    captured_user_api_key_dict=_captured_user_api_key_dict,
                    captured_logging_obj=_captured_logging_obj,
                    assembled_response=assembled_response,
                    cache_hit=cache_hit,
                )

            logging_obj._on_deferred_stream_complete = _on_deferred_stream_complete
            return

        if route_type not in ("anthropic_messages", "aresponses") or not self._is_streaming_response(response):
            return

        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        _captured_native_logging_obj: Final = logging_obj

        async def _on_deferred_native_stream_complete(*args: object) -> None:
            match args:
                case (logging_coroutine,) if asyncio.iscoroutine(logging_coroutine):
                    GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=logging_coroutine)
                case (assembled_response, cache_hit):
                    await _as_success_dispatcher(_captured_native_logging_obj).dispatch_success_handlers(
                        assembled_response,
                        cache_hit=cache_hit,
                        start_time=None,
                        end_time=None,
                        prefer_async_handlers=True,
                    )
                case _:
                    verbose_proxy_logger.error(
                        "Deferred stream logging dropped: unexpected stored args shape %s",
                        tuple(type(arg).__name__ for arg in args),
                    )

        logging_obj._on_deferred_stream_complete = _on_deferred_native_stream_complete

    @staticmethod
    async def _run_deferred_stream_guardrails(
        captured_data: dict,
        captured_user_api_key_dict: "UserAPIKeyAuth",
        captured_logging_obj: LiteLLMLoggingObj,
        assembled_response: Any,
        cache_hit: object,
    ) -> None:
        """
        Run non-streaming post-call guardrail hooks on an assembled streaming
        response, then fire success logging via ``dispatch_success_handlers``.

        Called by ProxyLogging._fire_deferred_stream_logging after the full
        streaming pipeline (including unified_guardrail end-of-stream blocks)
        has completed.

        Guardrails routed through unified_guardrail are skipped, since they already ran
        via its streaming iterator, and so are guardrails a post_call policy pipeline
        manages, since the pipeline ran them against the buffered stream.  Guardrails
        that override async_post_call_success_hook directly run here, including those
        that implement apply_guardrail but keep their native lifecycle hooks.

        This is audit-only — content has already been delivered to the client.

        Extracted as a static method so tests can call the production
        implementation directly rather than reimplementing the closure.
        """
        _response = assembled_response
        try:
            from litellm.proxy.proxy_server import llm_router as _global_llm_router
            from litellm.proxy.utils import (
                _check_and_merge_model_level_guardrails,
                stream_gated_guardrail_names,
            )

            guardrail_data = _check_and_merge_model_level_guardrails(data=captured_data, llm_router=_global_llm_router)
            stream_gated: Final = stream_gated_guardrail_names(captured_data, captured_user_api_key_dict)
            for cb in litellm.callbacks:
                if not isinstance(cb, CustomGuardrail):
                    continue
                if cb.guardrail_name in stream_gated:
                    continue
                if not cb.should_run_guardrail(
                    data=guardrail_data,
                    event_type=GuardrailEventHooks.post_call,
                ):
                    continue
                try:
                    guardrail_result = None
                    if "apply_guardrail" in type(cb).__dict__ and not cb.use_native_lifecycle_hooks:
                        # Skip — unified-routed guardrails already ran via
                        # unified_guardrail's end-of-stream block in the
                        # streaming iterator pipeline.  Running them again
                        # here would duplicate the guardrail API call
                        # (e.g. double OpenAI Moderation charges).
                        continue
                    if "async_post_call_streaming_iterator_hook" in type(cb).__dict__:
                        # Skip — the guardrail already scanned the assembled
                        # response via its own streaming iterator hook in the
                        # streaming pipeline. re running this function async_post_call_success_hook
                        # here would duplicate the scan and can spuriously block the guardrail that already passed / failed.
                        continue
                    else:
                        guardrail_result = await cb.async_post_call_success_hook(
                            user_api_key_dict=captured_user_api_key_dict,
                            data=guardrail_data,
                            response=_response,
                        )
                    if guardrail_result is not None:
                        _response = guardrail_result
                except Exception as e:
                    verbose_proxy_logger.exception(
                        "Error running post-call guardrail %s on streaming response: %s",
                        getattr(cb, "guardrail_name", type(cb).__name__),
                        e,
                    )
                    if isinstance(e, HTTPException) and hasattr(captured_logging_obj, "model_call_details"):
                        captured_logging_obj.model_call_details.setdefault("metadata", {})["guardrail_blocked"] = True
        except Exception as e:
            verbose_proxy_logger.exception(
                "Error in deferred streaming guardrail initialization: %s",
                e,
            )
        finally:
            try:
                # Proxy streaming always runs in async context and proxy spend
                # logging is async-only; force async dispatch so DB/spend
                # callbacks fire regardless of the call-type heuristic in
                # _is_sync_litellm_request (which only recognizes a subset of
                # async markers stored in litellm_params).
                asyncio.create_task(
                    _as_success_dispatcher(captured_logging_obj).dispatch_success_handlers(
                        _response,
                        cache_hit=cache_hit,
                        start_time=None,
                        end_time=None,
                        prefer_async_handlers=True,
                    )
                )
            except Exception as e:
                verbose_proxy_logger.exception(
                    "Error in deferred streaming success logging: %s",
                    e,
                )

    def _apply_router_cooldown_retry_after(self, headers: dict, e: Exception) -> None:
        if isinstance(e, RouterRateLimitError) and e.cooldown_time > 0:
            headers["retry-after"] = str(math.ceil(e.cooldown_time))

    async def _handle_llm_api_exception(
        self,
        e: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        proxy_logging_obj: ProxyLogging,
        version: str | None = None,
    ):
        """Raises ProxyException (OpenAI API compatible) if an exception is raised"""
        log_llm_api_exception(e, self.litellm_call_id)
        # Allow callbacks to transform the error response
        transformed_exception: Final = await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=self.data,
        )
        # Use transformed exception if callback returned one, otherwise use original
        if transformed_exception is not None:
            e = transformed_exception
        litellm_debug_info: Final = getattr(e, "litellm_debug_info", "")
        verbose_proxy_logger.debug(
            "\033[1;31mAn error occurred: %s %s\n\n Debug this by setting `--debug`, e.g. `litellm --model gpt-3.5-turbo --debug`",
            e,
            litellm_debug_info,
        )

        timeout: Final = getattr(
            e, "timeout", None
        )  # returns the timeout set by the wrapper. Used for testing if model-specific timeout are set correctly
        _litellm_logging_obj: Final[LiteLLMLoggingObj | None] = self.data.get("litellm_logging_obj", None)

        # Attempt to get model_id from logging object
        #
        # Note: We check the direct model_info path first (not nested in metadata) because that's where the router sets it.
        # The nested metadata path is only a fallback for cases where model_info wasn't set at the top level.
        model_id: Final = self.maybe_get_model_id(_litellm_logging_obj)

        custom_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=self.litellm_call_id,
            model_id=model_id,
            version=version,
            response_cost=0,
            model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
            request_data=self.data,
            timeout=timeout,
            litellm_logging_obj=_litellm_logging_obj,
            # a failed request reports no timing, matching /v1/chat/completions
            read_timing_from_logging_obj=False,
        )
        headers = getattr(e, "headers", None) or {}
        if not headers:
            _response: Final = attribute_of(e, "response")
            _response_headers: Final = getattr(_response, "headers", None) if _response is not None else None
            _provider_headers: Final = _response_headers or getattr(e, "litellm_response_headers", None)
            if _provider_headers:
                headers = get_response_headers(dict(_provider_headers))
        headers.update(custom_headers)

        # Call response headers hook for failure
        try:
            callback_headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
                data=self.data,
                user_api_key_dict=user_api_key_dict,
                response=None,
                request_headers=(self.data.get("proxy_server_request") or {}).get("headers", {}),
            )
            if callback_headers:
                headers.update(callback_headers)
        except Exception:
            pass

        safe_headers: Final = {k: v for k, v in headers.items() if k.lower() not in UNSAFE_PROXY_RESPONSE_HEADERS}

        self._apply_router_cooldown_retry_after(safe_headers, e)

        if isinstance(e, ProxyException):
            e.headers = {
                **{k: v for k, v in e.headers.items() if k.lower() not in UNSAFE_PROXY_RESPONSE_HEADERS},
                **{k: v if isinstance(v, str) else str(v) for k, v in safe_headers.items()},
            }
            raise e

        if isinstance(e, HTTPException):
            raise proxy_exception_from_http_exception(e, safe_headers)
        elif isinstance(e, httpx.HTTPStatusError):
            # Handle httpx.HTTPStatusError - extract actual error from response
            # This matches the original behavior before the refactor in commit 511d435f6f
            http_status_error: Final[httpx.HTTPStatusError] = e
            error_body: Final = await http_status_error.response.aread()
            error_text: Final = error_body.decode("utf-8")

            error_headers: Final = {  # mutable-ok: HTTPException takes a plain header dict
                k: v if isinstance(v, str) else str(v) for k, v in safe_headers.items()
            }
            raise HTTPException(
                status_code=http_status_error.response.status_code,
                detail={"error": error_text},
                headers=error_headers,
            )
        error_msg: Final = f"{e}"
        # Check for AttributeError in the exception chain.
        # The AttributeError may be wrapped in multiple layers
        # (e.g. AttributeError -> OpenAIException -> APIConnectionError),
        # so walk __cause__, __context__, and original_exception recursively.
        has_attribute_error: Final = _has_attribute_error_in_chain(e)

        if has_attribute_error:
            raise ProxyException(
                message=f"Invalid request format: {error_msg}",
                type="invalid_request_error",
                param=None,
                code=status.HTTP_400_BAD_REQUEST,
                headers=safe_headers,
            )
        # Extract status_code from the exception if it carries one.
        # Provider exceptions (NotFoundError, BadRequestError, GeminiError,
        # VertexAIError, etc.) all have a status_code attribute reflecting
        # the upstream API response. Use it to return the correct HTTP code
        # instead of defaulting to 500.
        _exc_status_code: Final = getattr(e, "status_code", None)
        if _exc_status_code is not None and isinstance(_exc_status_code, int) and 400 <= _exc_status_code <= 599:
            _code = _exc_status_code
        else:
            _code = status.HTTP_500_INTERNAL_SERVER_ERROR
            if should_report_bug(e):
                proxy_server_request: Final = self.data.get("proxy_server_request")
                request_url: Final = (
                    proxy_server_request.get("url") if isinstance(proxy_server_request, Mapping) else None
                )
                request_path: Final = urlparse(str(request_url)).path if request_url is not None else None
                verbose_proxy_logger.error(
                    bug_report_notice(
                        build_proxy_bug_report(
                            e,
                            call_type=allowlisted(request_path, KNOWN_PROXY_ROUTES),
                            custom_llm_provider=self.data.get("custom_llm_provider"),
                            stream=self.data.get("stream"),
                        )
                    )
                )
        client_message: Final = getattr(e, "message", error_msg)
        raise ProxyException(
            message=redact_internal_details_from_client_message(
                strip_bug_report_notice(client_message) if isinstance(client_message, str) else error_msg
            ),
            type=openai_error_type(e, _code),
            param=openai_error_param(e),
            openai_code=getattr(e, "code", None),
            code=_code,
            provider_specific_fields=getattr(e, "provider_specific_fields", None),
            headers=safe_headers,
        )

    #########################################################
    # Proxy Level Streaming Data Generator
    #########################################################

    @staticmethod
    def return_sse_chunk(chunk: Any) -> str:
        """
        Helper function to format streaming chunks for Anthropic API format

        Args:
            chunk: A string or dictionary to be returned in SSE format

        Returns:
            str: A properly formatted SSE chunk string
        """
        if isinstance(chunk, dict):
            # Use safe_dumps for proper JSON serialization with circular reference detection
            chunk_str: Final = safe_dumps(chunk)
            return f"{STREAM_SSE_DATA_PREFIX}{chunk_str}\n\n"
        else:
            return chunk

    @staticmethod
    def _sse_chunk_serializer(restamper: AnthropicStreamModelRestamper | None) -> StreamChunkSerializer:
        if restamper is None:
            return ProxyBaseLLMRequestProcessing.return_sse_chunk

        def serialize(chunk: object) -> str:
            return ProxyBaseLLMRequestProcessing.return_sse_chunk(restamper.process(chunk))

        return serialize

    @staticmethod
    async def _finalize_streaming_generator_cleanup(
        request: Request | None,
        request_data: dict,
        response: Any,
        stream_completed: bool = False,
        client_disconnected: bool = False,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        proxy_logging_obj: ProxyLogging | None = None,
    ) -> None:
        with anyio.CancelScope(shield=True):
            should_record_client_disconnect: Final = client_disconnected or (not stream_completed)
            recorded_client_disconnect = False
            if should_record_client_disconnect:
                recorded_client_disconnect = await _record_streaming_client_disconnect_if_needed(
                    request,
                    request_data,
                    client_disconnected,
                )
            if recorded_client_disconnect:
                deferred_stream_logging_armed: Final = _deferred_stream_logging_is_armed(request_data)
                ProxyLogging._fire_deferred_stream_logging(request_data)
                # A disconnect-time success event (the deferred-guardrail flush
                # above, or the partial-spend billing below) releases the
                # request's max_parallel_requests slot through the limiter's
                # own success callback. Release the slot explicitly only when
                # no such event fires, so exactly one release happens; two
                # concurrent releases would race and double-decrement under the
                # limiter's in-memory fallback.
                success_event_owns_slot_release = deferred_stream_logging_armed
                if not deferred_stream_logging_armed:
                    success_event_owns_slot_release = await _bill_partial_streamed_spend_on_disconnect(
                        request_data, response
                    )
                if (
                    not success_event_owns_slot_release
                    and proxy_logging_obj is not None
                    and user_api_key_dict is not None
                ):
                    await proxy_logging_obj._arelease_max_parallel_requests_on_disconnect(user_api_key_dict)

            if hasattr(response, "aclose"):
                try:
                    await response.aclose()
                except BaseException as e:  # noqa: BLE001
                    verbose_proxy_logger.debug(
                        "async_streaming_data_generator: error closing response stream: %s",
                        e,
                    )
            logging_obj: Final = request_data.get("litellm_logging_obj")
            if (
                not stream_completed
                and isinstance(logging_obj, LiteLLMLoggingObj)
                and logging_obj.baseline_cache_context is not None
                and logging_obj.model_call_details.get("prompt_cache_response_complete") is not True
            ):
                await logging_obj.invalidate_baseline_cache_estimate("incomplete_response", completed=True)

    @staticmethod
    async def async_streaming_data_generator(
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict,
        proxy_logging_obj: ProxyLogging,
        *,
        serialize_chunk: StreamChunkSerializer,
        serialize_error: StreamErrorSerializer,
        request: Request | None = None,
        flush_tail: Callable[[], bytes] | None = None,
        seal_open_frame: Callable[[bytes], str] | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Shared streaming data generator: runs proxy iterator hook, per-chunk hook,
        cost injection, then yields chunks via serialize_chunk; on exception runs
        failure hook and yields via serialize_error. Use for SSE or NDJSON.

        ``flush_tail`` runs once after the upstream iterator completes cleanly and
        its non-empty result is yielded, so a serializer that buffers bytes across
        chunks can emit anything still held at end of stream.

        ``seal_open_frame`` is given the tail of what has been yielded when the
        error frame goes out, and what it returns is written first. A passthrough
        relays raw upstream bytes, so an upstream that hangs up mid-frame leaves the
        client inside an open frame, where an error frame would be swallowed or
        misparsed instead of raised.
        """
        verbose_proxy_logger.debug("inside generator")
        # Resolve per-stream (not per-chunk) whether the heavy per-chunk path
        # is needed. When no callback overrides ``async_post_call_streaming_hook``,
        # no CustomGuardrail is active, and cost injection is disabled, the
        # per-chunk hook returns the chunk unchanged, ``str_so_far`` is never
        # consumed, and cost injection is a no-op -- so the per-chunk coroutine
        # await, response-string materialization, and cost-injection call are
        # pure overhead on the streaming hot path (the default config).
        caps: Final = ProxyLogging._callback_capabilities()
        cost_injection_enabled: Final = bool(getattr(litellm, "include_cost_in_streaming_usage", False))
        fast_path = not caps.has_streaming_chunk_override and not caps.has_guardrail and not cost_injection_enabled
        debug_enabled: Final = verbose_proxy_logger.isEnabledFor(logging.DEBUG)
        stream_completed = False
        client_disconnected = False
        delivered_chunk = False
        recent_tail = SSE_STREAM_START_TAIL  # rebind-ok: rolling window over the yielded bytes
        try:
            str_so_far = ""
            async for chunk in proxy_logging_obj.async_post_call_streaming_iterator_hook(
                user_api_key_dict=user_api_key_dict,
                response=response,
                request_data=request_data,
            ):
                # ``.format(chunk)`` was previously evaluated for every chunk
                # regardless of log level; gate it behind the level check.
                if debug_enabled:
                    verbose_proxy_logger.debug("async_data_generator: received streaming chunk - %s", chunk)

                if not fast_path:
                    chunk = await proxy_logging_obj.async_post_call_streaming_hook(
                        user_api_key_dict=user_api_key_dict,
                        response=chunk,
                        data=request_data,
                        str_so_far=str_so_far,
                    )

                    if isinstance(chunk, (ModelResponse, ModelResponseStream)):
                        response_str = litellm.get_response_string(response_obj=chunk)
                        str_so_far += response_str
                    elif hasattr(chunk, "model_dump"):
                        try:
                            d = chunk.model_dump(mode="json", exclude_none=True)
                            if isinstance(d, dict):
                                str_so_far += str(d.get("content", ""))
                        except Exception:
                            pass
                    elif isinstance(chunk, dict):
                        str_so_far += str(chunk.get("content", ""))

                    model_name = request_data.get("model", "")
                    chunk = ProxyBaseLLMRequestProcessing._process_chunk_with_cost_injection(
                        chunk, model_name, request_data.get("litellm_logging_obj")
                    )

                # Set before the yield: an async generator suspends at the yield,
                # so a GeneratorExit on client disconnect is raised there and any
                # statement after the yield never runs. The slow-path hook is
                # awaited above, so a cancellation during it still leaves this
                # False and refunds. A keepalive ping carries no provider output,
                # so it must not suppress that refund.
                delivered_chunk = delivered_chunk or chunk != STREAM_SSE_KEEPALIVE_PING_BYTES
                serialized = serialize_chunk(chunk)
                recent_tail = advance_sse_tail(recent_tail, serialized)
                yield serialized
            held_tail: Final = flush_tail() if flush_tail is not None else b""
            if held_tail:
                yield serialize_chunk(held_tail)
            stream_completed = True
        except (asyncio.CancelledError, GeneratorExit):
            # Client disconnected mid-stream. CancelledError / GeneratorExit
            # are BaseException and bypass the success/failure logging
            # callbacks that release the pre-call max_parallel_requests +1.
            # Flag the disconnect; the shielded cleanup in `finally` owns the
            # slot release so it can coordinate with disconnect-time success
            # billing and release exactly once. This is the outermost generator
            # Starlette closes on disconnect, so the nested iterator hook (which
            # only sees GeneratorExit on GC) cannot own the refund.
            client_disconnected = not stream_completed
            if not delivered_chunk and not _withheld_provider_output(response):
                from litellm.proxy.spend_tracking.budget_reservation import (
                    release_budget_reservation_on_cancel,
                )

                await release_budget_reservation_on_cancel(getattr(user_api_key_dict, "budget_reservation", None))
            raise
        except Exception as e:
            verbose_proxy_logger.exception(
                "litellm.proxy.proxy_server.async_data_generator(): Exception occured - %s", e
            )
            transformed_exception: Final = await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data=request_data,
            )
            if transformed_exception is not None:
                e = transformed_exception
            verbose_proxy_logger.debug(
                "\x1b[1;31mAn error occurred: %s\n\n Debug this by setting `--debug`, e.g. `litellm --model gpt-3.5-turbo --debug`",
                e,
            )

            if isinstance(e, HTTPException):
                raise e
            stream_error_status: Final = error_status_code(e, status.HTTP_500_INTERNAL_SERVER_ERROR)
            proxy_exception: Final = ProxyException(
                message=redact_internal_details_from_client_message(getattr(e, "message", str(e))),
                type=openai_error_type(e, stream_error_status),
                param=openai_error_param(e),
                code=stream_error_status,
            )
            stream_completed = True
            error_frame: Final = serialize_error(proxy_exception)
            seal: Final = "" if seal_open_frame is None else seal_open_frame(recent_tail)
            yield seal + error_frame if seal else error_frame
        finally:
            await ProxyBaseLLMRequestProcessing._finalize_streaming_generator_cleanup(
                request=request,
                request_data=request_data,
                response=response,
                stream_completed=stream_completed,
                client_disconnected=client_disconnected,
                user_api_key_dict=user_api_key_dict,
                proxy_logging_obj=proxy_logging_obj,
            )

    @staticmethod
    def async_sse_data_generator(
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict,
        proxy_logging_obj: ProxyLogging,
        request: Request | None = None,
        restamp_model: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Anthropic /messages streaming data generator, which requires SSE events.

        Returns the underlying ``async_streaming_data_generator`` configured with
        SSE serializers directly (rather than re-wrapping it in another
        ``async for: yield`` trampoline), so a streamed chunk traverses one
        fewer async-generator layer / coroutine resume on the hot path.

        ``restamp_model`` publishes that name on the Anthropic ``message_start``
        event in place of the provider's model, matching what the non-streaming
        response reports.
        """
        restamper: Final = AnthropicStreamModelRestamper(restamp_model) if restamp_model else None
        return ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=response,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
            proxy_logging_obj=proxy_logging_obj,
            serialize_chunk=ProxyBaseLLMRequestProcessing._sse_chunk_serializer(restamper),
            serialize_error=lambda proxy_exc: anthropic_error_sse_frame(
                status_code=error_status_code(proxy_exc, status.HTTP_500_INTERNAL_SERVER_ERROR),
                raw_message=proxy_exc.message,
            ),
            request=request,
            flush_tail=None if restamper is None else restamper.flush,
            seal_open_frame=seal_open_sse_frame,
        )

    @overload
    @staticmethod
    def _process_chunk_with_cost_injection(
        chunk: bytes, model_name: str, litellm_logging_obj: LiteLLMLoggingObj | None = None
    ) -> bytes: ...

    @overload
    @staticmethod
    def _process_chunk_with_cost_injection(
        chunk: object, model_name: str, litellm_logging_obj: LiteLLMLoggingObj | None = None
    ) -> object: ...

    @staticmethod
    def _process_chunk_with_cost_injection(
        chunk: object, model_name: str, litellm_logging_obj: LiteLLMLoggingObj | None = None
    ) -> object:
        """
        Process a streaming chunk and inject cost information if enabled.

        Args:
            chunk: The streaming chunk (dict, str, bytes, or bytearray)
            model_name: Model name for cost calculation
            litellm_logging_obj: The call's logging object, used for pricing

        Returns:
            The processed chunk with cost information injected if applicable
        """
        if not getattr(litellm, "include_cost_in_streaming_usage", False):
            return chunk

        try:
            if isinstance(chunk, dict):
                maybe_modified: Final = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(
                    chunk, model_name, litellm_logging_obj
                )
                if maybe_modified is not None:
                    return maybe_modified
            elif isinstance(chunk, (bytes, bytearray)):
                try:
                    s: Final = chunk.decode("utf-8")
                    if s.endswith(("\n\n", "\r\n\r\n")):
                        maybe_mod = ProxyBaseLLMRequestProcessing._inject_cost_into_sse_frame_str(
                            s, model_name, litellm_logging_obj
                        )
                        if maybe_mod is not None:
                            return maybe_mod.encode("utf-8")
                except Exception:
                    pass
            elif isinstance(chunk, str):
                # Try to parse SSE frame and inject cost into the data line
                maybe_mod = ProxyBaseLLMRequestProcessing._inject_cost_into_sse_frame_str(
                    chunk, model_name, litellm_logging_obj
                )
                if maybe_mod is not None:
                    # Ensure trailing frame separator
                    return maybe_mod if maybe_mod.endswith("\n\n") else (maybe_mod + "\n\n")
        except Exception:
            # Never break streaming on optional cost injection
            pass

        return chunk

    @staticmethod
    def _inject_cost_into_sse_frame_str(
        frame_str: str, model_name: str, litellm_logging_obj: LiteLLMLoggingObj | None = None
    ) -> str | None:
        """
        Inject cost information into an SSE frame string by modifying the JSON in the 'data:' line.

        Args:
            frame_str: SSE frame string that may contain multiple lines
            model_name: Model name for cost calculation
            litellm_logging_obj: The call's logging object, forwarded for pricing

        Returns:
            Modified SSE frame string with cost injected, or None if no modification needed
        """
        try:
            # Split preserving lines
            lines: Final = frame_str.split("\n")
            for idx, ln in enumerate(lines):
                stripped_ln = ln.strip()
                if stripped_ln.startswith("data:"):
                    json_part = stripped_ln.split("data:", 1)[1].strip()
                    if json_part and json_part != "[DONE]":
                        obj: object = json.loads(json_part)
                        if not isinstance(obj, dict):
                            return None
                        maybe_modified = ProxyBaseLLMRequestProcessing._inject_cost_into_usage_dict(
                            obj, model_name, litellm_logging_obj
                        )
                        if maybe_modified is not None:
                            lines[idx] = "data: " + safe_dumps(maybe_modified) + ("\r" if ln.endswith("\r") else "")
                            return "\n".join(lines)
            return None
        except Exception:
            return None

    @staticmethod
    def _openai_stream_usage_kwargs(usage: Mapping[str, Any]) -> Mapping[str, Any]:
        prompt_tokens: Final = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens: Final = int(usage.get("completion_tokens", 0) or 0)
        total_tokens: Final = int(
            usage.get("total_tokens", prompt_tokens + completion_tokens) or (prompt_tokens + completion_tokens)
        )
        return MappingProxyType(
            {
                key: value
                for key, value in (
                    ("prompt_tokens", prompt_tokens),
                    ("completion_tokens", completion_tokens),
                    ("total_tokens", total_tokens),
                    ("completion_tokens_details", usage.get("completion_tokens_details")),
                    ("prompt_tokens_details", usage.get("prompt_tokens_details")),
                )
                if value is not None
            }
        )

    @staticmethod
    def _stream_usage_for_event(obj: Mapping[str, object], usage: Mapping[str, Any]) -> Usage | None:
        # Anthropic reports input_tokens excluding cache tokens, so reuse the non-streaming
        # transformation to total the prompt and keep the 5m/1h cache creation split
        if obj.get("type") == "message_delta":
            return AnthropicConfig().calculate_usage(usage_object=usage, reasoning_content=None)
        if obj.get("object") == "chat.completion.chunk":
            return Usage(**ProxyBaseLLMRequestProcessing._openai_stream_usage_kwargs(usage))
        return None

    @staticmethod
    def _completion_cost_or_none(
        model_response: ModelResponse, model_name: str, service_tier: str | None
    ) -> float | None:
        try:
            return litellm.completion_cost(
                completion_response=model_response, model=model_name, service_tier=service_tier
            )
        except Exception:
            return None

    @staticmethod
    def _logging_obj_cost_or_none(
        model_response: ModelResponse, litellm_logging_obj: LiteLLMLoggingObj
    ) -> float | None:
        # Pricing a frame stamps cost_breakdown and, on failure, the cost-failure debug key onto
        # the live logging object. The pass-through handlers never recompute either one, so a
        # frame-derived breakdown would outlive the stream and land in the spend log. Snapshot
        # both and put them back, so pricing here stays a read as far as the request is concerned
        breakdown_before: Final = getattr(litellm_logging_obj, "cost_breakdown", None)
        call_details: Final = getattr(litellm_logging_obj, "model_call_details", None)
        debug_key: Final = "response_cost_failure_debug_information"
        debug_missing: Final = object()
        debug_before: Final = call_details.get(debug_key, debug_missing) if isinstance(call_details, dict) else None
        try:
            cost: Final = litellm_logging_obj._response_cost_calculator(result=model_response)  # pyright: ignore[reportPrivateUsage]  # reuse the call's own cost calc for pricing parity with the logging callback
        except Exception:  # noqa: BLE001  # a pricing failure falls back to model-name pricing instead of breaking the stream
            return None
        finally:
            if hasattr(litellm_logging_obj, "cost_breakdown"):
                litellm_logging_obj.cost_breakdown = breakdown_before
            if isinstance(call_details, dict):
                if debug_before is debug_missing:
                    call_details.pop(debug_key, None)
                else:
                    call_details[debug_key] = debug_before
        return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None

    @staticmethod
    def _streamed_usage_cost(
        model_response: ModelResponse,
        model_name: str,
        service_tier: str | None,
        litellm_logging_obj: LiteLLMLoggingObj | None,
    ) -> float | None:
        # Pricing via the logging object inherits the deployment's custom pricing, so the
        # streamed cost matches what the logging callback records instead of sticker price
        cost_from_logging_obj: Final = (
            ProxyBaseLLMRequestProcessing._logging_obj_cost_or_none(model_response, litellm_logging_obj)
            if litellm_logging_obj is not None
            else None
        )
        if cost_from_logging_obj is not None:
            return cost_from_logging_obj
        return ProxyBaseLLMRequestProcessing._completion_cost_or_none(model_response, model_name, service_tier)

    @staticmethod
    def _inject_cost_into_usage_dict(
        obj: dict, model_name: str, litellm_logging_obj: LiteLLMLoggingObj | None = None
    ) -> dict | None:
        """
        Inject cost information into the usage object of a streamed usage event
        (Anthropic ``message_delta`` or OpenAI ``chat.completion.chunk``).

        Args:
            obj: Dictionary containing the SSE event data
            model_name: Model name for cost calculation
            litellm_logging_obj: The call's logging object, used for pricing

        Returns:
            Modified dictionary with cost injected, or None if no modification needed
        """
        usage: Final = obj.get("usage")
        if not isinstance(usage, dict):
            return None
        stream_usage: Final = ProxyBaseLLMRequestProcessing._stream_usage_for_event(obj, usage)
        if stream_usage is None:
            return None
        service_tier: Final = obj.get("service_tier")
        cost_val: Final = ProxyBaseLLMRequestProcessing._streamed_usage_cost(
            ModelResponse(usage=stream_usage),
            model_name,
            service_tier if isinstance(service_tier, str) else None,
            litellm_logging_obj,
        )
        if cost_val is None:
            return None
        return {**obj, "usage": {**usage, "cost": cost_val}}

    def maybe_get_model_id(self, _logging_obj: LiteLLMLoggingObj | None) -> str | None:
        """
        Get model_id from logging object or request metadata.

        The router sets model_info.id when selecting a deployment. This tries multiple locations
        where the ID might be stored depending on the request lifecycle stage.
        """
        model_id = None
        if _logging_obj:
            # 1. Try getting from litellm_params (updated during call)
            if hasattr(_logging_obj, "litellm_params") and _logging_obj.litellm_params:
                # First check direct model_info path (set by router.py with selected deployment)
                model_info = _logging_obj.litellm_params.get("model_info") or {}
                model_id = model_info.get("id", None)

                # Fallback to nested metadata path
                if not model_id:
                    metadata = _logging_obj.litellm_params.get("metadata") or {}
                    model_info = metadata.get("model_info") or {}
                    model_id = model_info.get("id", None)

            # 2. Fallback to kwargs (initial)
            if not model_id:
                _kwargs: Final = getattr(_logging_obj, "kwargs", None)
                if _kwargs:
                    litellm_params: Final = _kwargs.get("litellm_params", {})
                    # First check direct model_info path
                    model_info = litellm_params.get("model_info") or {}
                    model_id = model_info.get("id", None)

                    # Fallback to nested metadata path
                    if not model_id:
                        metadata = litellm_params.get("metadata") or {}
                        model_info = metadata.get("model_info") or {}
                        model_id = model_info.get("id", None)

        # 3. Final fallback to self.data["litellm_metadata"] (for routes like /v1/responses that populate data before error)
        if not model_id:
            litellm_metadata: Final = self.data.get("litellm_metadata", {}) or {}
            model_info = litellm_metadata.get("model_info", {}) or {}
            model_id = model_info.get("id", None)

        return model_id
