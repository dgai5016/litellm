import asyncio
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, Literal

import httpx
from fastapi import HTTPException, status

import litellm
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.router_utils.common_utils import _is_proxy_admin_request

# Client-supplied params that make the router or the call path fabricate a
# failure or a delay instead of calling the provider. The ``mock_testing_*``
# names are kept in sync with ``litellm.types.router.MockRouterTestingParams``
# by ``test_gated_mock_params_cover_mock_router_testing_params``. Hardcoding
# (rather than deriving via ``dataclasses.fields(MockRouterTestingParams)`` at
# import time) avoids a cyclic import: ``litellm.types.router`` imports
# back into proxy modules before this module finishes loading.
GATED_MOCK_PARAM_NAMES: Final[tuple[str, ...]] = (
    "mock_testing_fallbacks",
    "mock_testing_context_fallbacks",
    "mock_testing_content_policy_fallbacks",
    "mock_testing_rate_limit_error",
    "mock_timeout",
    "mock_delay",
)

MOCK_TESTING_CONFIG_KEY: Final = "dangerously_allow_mock_testing_request_params"

if TYPE_CHECKING:
    from litellm.router import Router as _Router

    LitellmRouter = _Router
else:
    LitellmRouter = Any


def _route_user_config_request(data: dict, route_type: str):
    """Route a request using the user-provided router config."""
    router_config: Final = data.pop("user_config")

    # Filter router_config to only include valid Router.__init__ arguments
    # This prevents TypeError when invalid parameters are stored in the database
    valid_args: Final = litellm.Router.get_valid_args()
    filtered_config: Final = {k: v for k, v in router_config.items() if k in valid_args}

    user_router: Final = litellm.Router(**filtered_config)
    ret_val: Final = getattr(user_router, f"{route_type}")(**data)
    user_router.discard()
    return ret_val


def _is_a2a_agent_model(model_name: object) -> bool:
    """Check if the model name is for an A2A agent (a2a/ prefix)."""
    return isinstance(model_name, str) and model_name.startswith("a2a/")


def _raise_if_model_fully_blocked(llm_router: LitellmRouter, model_name: object, team_id: str | None) -> None:
    if not isinstance(model_name, str) or not model_name:
        return
    if not isinstance(llm_router, litellm.Router):
        return
    deployments: Final = llm_router.get_model_list(model_name=model_name, team_id=team_id) or []
    if llm_router._are_all_deployments_blocked(deployments):
        raise litellm.PermissionDeniedError(
            message="Model is blocked",
            model=model_name,
            llm_provider="",
            response=httpx.Response(
                status_code=403,
                request=httpx.Request(method="POST", url="https://github.com/BerriAI/litellm"),
            ),
        )


ROUTE_ENDPOINT_MAPPING: Final = {
    "acompletion": "/chat/completions",
    "atext_completion": "/completions",
    "aembedding": "/embeddings",
    "aimage_generation": "/image/generations",
    "aspeech": "/audio/speech",
    "atranscription": "/audio/transcriptions",
    "amoderation": "/moderations",
    "arerank": "/rerank",
    "aresponses": "/responses",
    "_aresponses_websocket": "/responses",
    "alist_input_items": "/responses/{response_id}/input_items",
    "aimage_edit": "/images/edits",
    "acancel_responses": "/responses/{response_id}/cancel",
    "acompact_responses": "/responses/compact",
    "aocr": "/ocr",
    "asearch": "/search",
    "avideo_generation": "/videos",
    "avideo_list": "/videos",
    "avideo_status": "/videos/{video_id}",
    "avideo_content": "/videos/{video_id}/content",
    "avideo_remix": "/videos/{video_id}/remix",
    "avideo_create_character": "/videos/characters",
    "avideo_get_character": "/videos/characters/{character_id}",
    "avideo_edit": "/videos/edits",
    "avideo_extension": "/videos/extensions",
    "acreate_realtime_client_secret": "/realtime/client_secrets",
    "arealtime_calls": "/realtime/calls",
    "acreate_realtime_transcription_session": "/realtime/transcription_sessions",
    "acreate_container": "/containers",
    "alist_containers": "/containers",
    "aretrieve_container": "/containers/{container_id}",
    "adelete_container": "/containers/{container_id}",
    # Auto-generated container file routes
    "aupload_container_file": "/containers/{container_id}/files",
    "alist_container_files": "/containers/{container_id}/files",
    "aretrieve_container_file": "/containers/{container_id}/files/{file_id}",
    "adelete_container_file": "/containers/{container_id}/files/{file_id}",
    "aretrieve_container_file_content": "/containers/{container_id}/files/{file_id}/content",
    "acreate_skill": "/skills",
    "alist_skills": "/skills",
    "aget_skill": "/skills/{skill_id}",
    "adelete_skill": "/skills/{skill_id}",
    "aingest": "/rag/ingest",
    # Google Interactions API routes
    "acreate_interaction": "/interactions",
    "aget_interaction": "/interactions/{interaction_id}",
    "adelete_interaction": "/interactions/{interaction_id}",
    "acancel_interaction": "/interactions/{interaction_id}/cancel",
    # Google Managed Agents API routes
    "acreate_agent": "/v1beta/agents",
    "alist_agents": "/v1beta/agents",
    "aget_agent": "/v1beta/agents/{name}",
    "adelete_agent": "/v1beta/agents/{name}",
    "alist_agent_versions": "/v1beta/agents/{name}/versions",
    # OpenAI Evals API routes
    "acreate_eval": "/evals",
    "alist_evals": "/evals",
    "aget_eval": "/evals/{eval_id}",
    "aupdate_eval": "/evals/{eval_id}",
    "adelete_eval": "/evals/{eval_id}",
    "acancel_eval": "/evals/{eval_id}/cancel",
    # OpenAI Evals Runs API routes
    "acreate_run": "/evals/{eval_id}/runs",
    "alist_runs": "/evals/{eval_id}/runs",
    "aget_run": "/evals/{eval_id}/runs/{run_id}",
    "acancel_run": "/evals/{eval_id}/runs/{run_id}/cancel",
    "adelete_run": "/evals/{eval_id}/runs/{run_id}",
    "acreate_batch": "/batches",
}


_AVAILABLE_MODELS_HINT: Final = "Call `/v1/models` to view available models for your key."


class ProxyModelNotFoundError(HTTPException):
    def __init__(self, route: str, model_name: str, retryable_with_model_read_through: bool = True):
        self.retryable_with_model_read_through: Final = retryable_with_model_read_through
        self.spend_log_error_message: Final = f"{route}: Invalid model name passed in. {_AVAILABLE_MODELS_HINT}"
        detail: Final = {"error": f"{route}: Invalid model name passed in model={model_name}. {_AVAILABLE_MODELS_HINT}"}
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


REQUIRED_BODY_PARAMS_BY_ROUTE: Final[Mapping[str, tuple[str, ...]]] = {
    "acompletion": ("messages",),
    "aembedding": ("input",),
    "aresponses": ("input",),
    "acreate_batch": ("input_file_id", "endpoint", "completion_window"),
}


class ProxyMissingRequiredParamError(ProxyException):
    def __init__(self, route: str, param: str):
        super().__init__(
            message=f"{route}: Missing required parameter: '{param}'.",
            type="invalid_request_error",
            param=param,
            code=status.HTTP_400_BAD_REQUEST,
        )


def raise_if_required_body_param_missing(route_type: str, data: Mapping[str, object]) -> None:
    missing_param: Final = next(
        (param for param in REQUIRED_BODY_PARAMS_BY_ROUTE.get(route_type, ()) if data.get(param) is None),
        None,
    )
    if missing_param is None:
        return
    raise ProxyMissingRequiredParamError(
        route=ROUTE_ENDPOINT_MAPPING.get(route_type, route_type),
        param=missing_param,
    )


class MockTestingParamsDisabledError(HTTPException):
    def __init__(self, params: tuple[str, ...]):
        super().__init__(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={  # mutable-ok: HTTPException.detail has no immutable form; same shape as the sibling errors here
                "error": (
                    f"Mock testing request params are disabled on this proxy: {', '.join(params)}. "
                    f"An admin can enable them by setting `general_settings.{MOCK_TESTING_CONFIG_KEY}: true` "
                    "in config.yaml. This setting cannot be changed from the Admin UI or the API."
                )
            },
        )


def raise_if_mock_testing_params_disallowed(data: Mapping[str, object], *, allowed: bool) -> None:
    """Reject client-supplied mock testing params unless an admin opted in.

    Rejecting (rather than silently dropping) keeps a request that asked for a
    synthetic failure from returning a normal success, which reads as a passing
    fallback test that never ran.
    """
    if allowed:
        return
    present: Final = tuple(name for name in GATED_MOCK_PARAM_NAMES if name in data)
    if present:
        raise MockTestingParamsDisabledError(params=present)


def mock_testing_params_allowed() -> bool:
    """Read the opt-in from the running proxy's ``general_settings``."""
    from litellm.proxy import proxy_server

    return proxy_server.general_settings.get(MOCK_TESTING_CONFIG_KEY, False) is True


def get_team_id_from_data(data: dict) -> str | None:
    """
    Get the team id from the data's metadata or litellm_metadata params.
    """
    if "metadata" in data and data["metadata"] is not None and "user_api_key_team_id" in data["metadata"]:
        return data["metadata"].get("user_api_key_team_id")
    elif (
        "litellm_metadata" in data
        and data["litellm_metadata"] is not None
        and "user_api_key_team_id" in data["litellm_metadata"]
    ):
        return data["litellm_metadata"].get("user_api_key_team_id")
    return None


_shared_session_lock: asyncio.Lock | None = None


def _get_shared_session_lock() -> asyncio.Lock:
    """Lazily create the shared session lock (must be called within a running event loop).

    WARNING: Do not reset _shared_session_lock to None while any coroutine may be
    executing the session-recovery path; doing so breaks the double-checked locking
    guarantee and can cause duplicate session creation.
    """
    global _shared_session_lock
    if _shared_session_lock is None:
        _shared_session_lock = asyncio.Lock()
    return _shared_session_lock


async def add_shared_session_to_data(data: dict) -> None:
    """
    Add shared aiohttp session for connection reuse (prevents cold starts).
    If the session was closed (e.g. due to network interruption or idle timeout),
    automatically recreates it so connection pooling is restored.
    Uses an asyncio.Lock to prevent race conditions where multiple concurrent
    requests could each create a new session, leaking intermediate ones.
    Silently continues without session reuse if import fails or session is unavailable.

    Args:
        data: Dictionary to add the shared session to
    """
    try:
        from litellm._logging import verbose_proxy_logger
        from litellm.proxy import proxy_server

        session = proxy_server.shared_aiohttp_session

        if session is not None and not session.closed:
            data["shared_session"] = session
            verbose_proxy_logger.info("SESSION REUSE: Attached shared aiohttp session to request (ID: %s)", id(session))
        elif session is not None and session.closed:
            # Session was created at startup but has since closed — recreate it
            # Use lock to prevent concurrent recreation (avoids session/connector leak)
            lock: Final = _get_shared_session_lock()
            async with lock:
                # Double-check under lock — another coroutine may have already recreated it
                session = proxy_server.shared_aiohttp_session
                if session is not None and not session.closed:
                    data["shared_session"] = session
                    return

                # session could be None here (if another coroutine set it to None)
                # or closed — either way we need to recreate
                if session is not None:
                    verbose_proxy_logger.warning(
                        "SESSION REUSE: Shared aiohttp session is closed (ID: %s), recreating...", id(session)
                    )
                else:
                    verbose_proxy_logger.warning(
                        "SESSION REUSE: Shared aiohttp session is None after re-check, recreating..."
                    )
                try:
                    new_session = await proxy_server._initialize_shared_aiohttp_session()
                except Exception:
                    verbose_proxy_logger.exception("SESSION REUSE: Exception during shared session recreation")
                    new_session = None
                if new_session is not None:
                    proxy_server.shared_aiohttp_session = new_session
                    data["shared_session"] = new_session
                else:
                    verbose_proxy_logger.info(
                        "SESSION REUSE: Failed to recreate shared session, continuing without session reuse"
                    )
        else:
            verbose_proxy_logger.info("SESSION REUSE: No shared session available for this request")
    except Exception:
        # Continue without session reuse — this outer handler covers import failures
        # and other unexpected errors to avoid breaking the request path.
        # Inner recovery logic has its own specific exception handling.
        try:
            from litellm._logging import verbose_proxy_logger

            verbose_proxy_logger.debug(
                "SESSION REUSE: Unexpected error in session setup, continuing without reuse",
                exc_info=True,
            )
        except Exception:
            pass


RouteType = Literal[
    "acompletion",
    "atext_completion",
    "aembedding",
    "aimage_generation",
    "aspeech",
    "atranscription",
    "amoderation",
    "arerank",
    "aresponses",
    "aget_responses",
    "adelete_responses",
    "acancel_responses",
    "acompact_responses",
    "acreate_response_reply",
    "alist_input_items",
    "_arealtime",  # private function for realtime API
    "acreate_realtime_client_secret",
    "arealtime_calls",
    "acreate_realtime_transcription_session",
    "_aresponses_websocket",  # private function for responses WebSocket mode
    "aimage_edit",
    "agenerate_content",
    "agenerate_content_stream",
    "allm_passthrough_route",
    "acreate_batch",
    "aretrieve_batch",
    "alist_batches",
    "afile_content",
    "afile_retrieve",
    "acreate_fine_tuning_job",
    "acancel_fine_tuning_job",
    "alist_fine_tuning_jobs",
    "aretrieve_fine_tuning_job",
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
    "aingest",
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
    "acancel_batch",
    "afile_delete",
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


async def route_request(
    data: dict,
    llm_router: LitellmRouter | None,
    user_model: str | None,
    route_type: RouteType,
    user_api_key_dict: UserAPIKeyAuth | None = None,
):
    """
    Common helper to route the request
    """
    try:
        return await _route_request_single_attempt(
            data=data,
            llm_router=llm_router,
            user_model=user_model,
            route_type=route_type,
            user_api_key_dict=user_api_key_dict,
        )
    except ProxyModelNotFoundError as e:
        requested_model: Final = data.get("model", "")
        if not e.retryable_with_model_read_through or not isinstance(requested_model, str) or not requested_model:
            raise
        from litellm.proxy import proxy_server
        from litellm.proxy.common_utils.registry_read_through import (
            model_registry_read_through,
        )

        if not await model_registry_read_through.attempt(requested_model):
            raise
        return await _route_request_single_attempt(
            data=data,
            llm_router=proxy_server.llm_router,
            user_model=user_model,
            route_type=route_type,
            user_api_key_dict=user_api_key_dict,
        )


# 【作用】为一次网关请求选分发路径：走全局 Router、临时 Router，或直接走 SDK。
# 课程说的「选择部署」从这里交给 Router，具体选哪个部署要等 Router 的协程执行。
# 【调用方】本文件的 `route_request`。遇到可重试的模型未找到错误时，可能从数据库补载后再调用一次。
# 【返回】通常是待执行的协程，即用请求参数调用 Router 或 SDK 的异步方法所得到的对象。
# 例如 `common_request_processing.py:_process_llm_request` 把它调度为任务，与调用中钩子一起等待。
# 【异常/副作用】原地修改 `data`；缺字段、禁用参数、停用模型或无匹配路由都可能使分发提前失败。
# 语法：`async def` 定义协程函数，函数体里可以用 `await`。调用方写 `await route_request(...)` 才会执行到这里。
# 函数名开头的下划线是 Python 的约定，表示"只在模块内部使用"，语法上没有强制。
# 这一行末尾原有的注释是给代码检查工具看的。`noqa: ANN202` 表示关掉"缺少返回类型标注"这条检查，
# 后面的英文说明原因：返回的是没有 await 的协程。这部分不影响运行。
async def _route_request_single_attempt(  # noqa: ANN202  # returns unawaited provider coroutines; the inferred union keeps route_request's callers typed
    # `data`：请求体。Support 应用的 chat 请求在这里长这样：{"model": "support-chat", "messages": [...]}。
    # 进来这里之前，网关已经往 `metadata` 里写入了调用方的信息，例如 `user_api_key_team_id`。
    # `: dict` 是类型标注。行尾原有的 `mutable-ok` 是 litellm 代码库的 lint 约定，表示这个参数会被原地修改。
    data: dict,  # mutable-ok: request body is the proxy-wide mutable dict contract shared with route_request
    # `llm_router`：网关的 Router 对象，管理配置里的 `model_list`，也就是模型组和它们下面的部署。没有配置时是 `None`。
    # `LitellmRouter` 是本文件里定义的类型别名：做类型检查时指 `litellm.router.Router`，运行时只是 `Any`。
    # 这样写是为了不在加载本模块时就去 import `litellm.router`。`| None` 表示"或者是 `None`"。
    llm_router: LitellmRouter | None,
    # `user_model`：网关启动时指定的单个模型名，没有指定时是 `None`。
    # 它来自 `proxy_server.py` 的模块级变量 `user_model`，那个变量在 `initialize` 里由启动参数 `model` 赋值。
    user_model: str | None,
    # `route_type`：这次请求是哪一类调用，例如 `"acompletion"`（chat 补全）、`"aembedding"`（向量）。
    # 它同时是被调用函数的名字，下面用 `getattr` 按这个名字取函数。
    # `RouteType` 是本文件里用 `Literal[...]` 定义的类型，只允许列出的那些字符串。
    route_type: RouteType,
    # `user_api_key_dict`：通过认证的 key 的身份信息。本函数里只有 A2A agent 路由用它做权限检查。
    # `UserAPIKeyAuth` 来自 `litellm.proxy._types`，是 litellm 内部定义的 Pydantic 模型。
    # `= None` 是默认值，调用方不传就是这个值。
    user_api_key_dict: UserAPIKeyAuth | None = None,
# 冒号结束参数列表，后面缩进的代码是函数体。
):
    # 检查必填字段：这类接口必须带的字段在请求里有没有。chat 补全是 `messages`，向量是 `input`。
    # `raise_if_required_body_param_missing` 是本文件里定义的函数：查 `REQUIRED_BODY_PARAMS_BY_ROUTE` 这张表，
    # 缺了就抛 400 错误，不缺就什么都不做。名字以 `raise_` 开头，表示"条件不满足就抛异常"。
    # `route_type=route_type` 是关键字参数：等号左边是函数定义里的参数名，右边是传进去的值。
    raise_if_required_body_param_missing(route_type=route_type, data=data)

    # 往 `data` 里挂一个共享的网络连接会话，后面调供应商 API 时复用它，省掉每次新建连接的时间。
    # `add_shared_session_to_data` 是本文件里定义的 `async` 函数。它把 `proxy_server.shared_aiohttp_session`
    # 写进 `data["shared_session"]`。那是一个 aiohttp 的 `ClientSession`，用来发 HTTP 请求。
    # aiohttp 是第三方库，需 `pip install aiohttp`。
    # 会话关了会重建，拿不到就静默跳过，不报错。
    # `await` 等它执行完。它改的是 `data` 本身，没有返回值。
    await add_shared_session_to_data(data)

    # 检查请求里有没有带"模拟测试参数"，例如 `mock_delay`、`mock_testing_rate_limit_error`。
    # 这类参数会让网关假装失败或延迟，不真正调用供应商。管理员没有开启时，带了就报 400，而不是悄悄忽略。
    # 原因写在函数的文档字符串里：悄悄忽略会让一次"假装失败"的测试看起来像是通过了。
    # `allowed=` 传的是开关的值。`mock_testing_params_allowed()` 是本文件的函数，读网关的全局设置 `general_settings`，
    # 看 `dangerously_allow_mock_testing_request_params` 是不是 `True`。
    # `raise_if_mock_testing_params_disallowed` 和它都是本文件里定义的函数。
    raise_if_mock_testing_params_disallowed(data, allowed=mock_testing_params_allowed())

    # 先清掉请求层带来的 `enable_tag_filtering`；后面的 `router_settings_override` 分支仍可补入这个字段。
    # `dict.pop(键, 默认值)` 删除并返回旧值；键不存在则返回默认值。这里不使用返回值。
    data.pop("enable_tag_filtering", None)

    # 从认证元数据拿团队 ID（如 `team-support`），后面查团队模型用；没有则是 `None`。
    # 本文件的 `get_team_id_from_data` 先查 `metadata`，再查 `litellm_metadata`，字段叫 `user_api_key_team_id`。
    # `Final` 来自标准库 `typing`，提示类型检查器此变量不可重新绑定，类似 Swift 的 `let`。
    team_id: Final = get_team_id_from_data(data)
    # 有 Router 就拿它的模型组名集合（如 `{"support-chat"}`），否则用空列表供后续做成员判断。
    # `A if 条件 else B` 是表达式，按条件二选一；作用类似 Swift 的 `条件 ? A : B`。
    router_model_names: Final = llm_router.model_names if llm_router is not None else []
    # 记录调用方是否为无团队的代理管理员，后面判断是否把团队公开模型名交给 Router。
    # `and` 短路：有团队时不会调用 `_is_proxy_admin_request`。
    # `_is_proxy_admin_request` 来自 LiteLLM 内部的 `litellm.router_utils.common_utils`。
    # 它从 `metadata` 或 `litellm_metadata` 取 `user_api_key_auth`，判断 `user_role` 是否是 `proxy_admin`。
    is_proxy_admin_without_team: Final = team_id is None and _is_proxy_admin_request(data)

    # Preprocess Google GenAI generate content requests
    # 下面 3 行是给 Google GenAI 的 generateContent 接口做字段兼容，和路由选择无关。
    # `in [...]` 判断左边的值是不是列表里的某一项。`if ...:` 以冒号结尾，后面缩进的代码是条件成立时才执行的。
    if route_type in ["agenerate_content", "agenerate_content_stream"]:
        # Map generationConfig to config parameter for Google GenAI compatibility
        # 请求里带了 `generationConfig`（Google 原生接口的字段名），并且没有 `config` 时才改名。
        # 已经有 `config` 就不覆盖。对 dict 用 `in`，判断的是有没有这个键，`not in` 相反。
        # 两个条件用 `and` 连接。
        if "generationConfig" in data and "config" not in data:
            # 把 `generationConfig` 从请求体里取出并删除，再用 litellm SDK 认识的名字 `config` 存回去。
            # 先执行右边的 `pop`，再赋给左边。改完后 {"generationConfig": {"temperature": 0.2}} 变成 {"config": {...}}。
            data["config"] = data.pop("generationConfig")
    # 开始分发。出现 `api_key` 或 `api_base` 任一键就走这一支，跳过后续代理层判断。
    # 这里只看键是否存在，不验证值。`or` 会短路，左边为真时就不看右边。
    if "api_key" in data or "api_base" in data:
        # 有 Router 就调 Router 上的方法，没有 Router 就调 SDK。下面两行是这两种情况。
        if llm_router is not None:
            # 路径一，走 Router：例如取 Router 的 `acompletion`，用 `data` 里的各字段作为关键字参数调用。
            # `getattr(对象, "名字")` 是内置函数，按字符串名字取属性或方法。
            # `f"{route_type}"` 是 f-string，把变量填进字符串；例如 `route_type` 为 `"acompletion"` 时取同名方法。
            # `**data` 是字典解包：每个键值对变成一个关键字参数。
            # 例如 `data` 是 {"model": "support-chat", "messages": [...]} 时，
            # 相当于写了 `model="support-chat", messages=[...]`。
            # 这一行没有 `await`。被调用的是 `async` 方法，调用它得到的是一个协程对象，方法体还没有执行。
            # 把协程 `return` 出去，交给调用方决定何时执行。
            return getattr(llm_router, f"{route_type}")(**data)
        # `else` 对应内层的 `if`：没有全局 Router 时走这里。
        else:
            # 路径二，直接调 SDK：`getattr(litellm, "acompletion")` 取到的是 `litellm` 包里的 `acompletion` 函数。
            # `litellm` 是本文件顶部 `import litellm` 导入的项目自身 SDK 包。
            # `acompletion` 定义在 `litellm/main.py`。这里同样返回没有 `await` 的协程。
            return getattr(litellm, f"{route_type}")(**data)

    # `elif` 是「else if」；上面的自带凭据或地址分支未命中才识别批量请求。
    # 括号把跨行条件包在一起，所有条件都要成立。
    elif (
        # 条件一：这是 chat 补全请求。
        route_type == "acompletion"
        # 条件二：`model` 字段不是 `None`。键不存在时 `.get` 返回默认值空字符串，所以也算满足。
        and data.get("model", "") is not None
        # 条件三：模型名里有逗号，也就是一次请求写了多个模型，例如 "model-a, model-b"。
        and "," in data.get("model", "")
        # 条件四：配置了 Router。批量请求要在多个模型之间调度，没有 Router 做不了。
        # 多个条件用 `and` 连接，全部为真整体才为真。
        and llm_router is not None
    # 右括号加冒号，结束判断条件。后面缩进的代码是进入这一段后执行的。
    ):
        # Handle batch completions with comma-separated models BEFORE user_config check
        # This ensures batch completion logic is applied even when user_config is set
        # 批量请求有两种做法，由请求里的 `fastest_response` 决定。为真时只要最快的那一个回答。
        # `.get("fastest_response", False)`：没传就是 `False`。`if` 后面不一定要写布尔值，`False`、`None`、空串都算假。
        if data.get("fastest_response", False):
            # `litellm/router.py:abatch_completion_fastest_response` 自己拆分模型名；这里返回它的待执行协程。
            # 协程会并发发起请求，取首个成功结果，再尝试取消其余进行中的调用。
            return llm_router.abatch_completion_fastest_response(**data)
        # 没有要求只取最快结果时，由普通批量方法收集每个调用的结果。
        else:
            # 把 `"model-a, model-b"` 按逗号分割，逐项用 `.strip()` 去掉两端的空白，得到 `["model-a", "model-b"]`。
            # 列表推导式 `[表达式 for 元素 in 序列]` 类似 Swift 的 `map`。`model` 是推导式里的循环变量。
            # `data.pop("model")` 同时删除旧的单数 `model` 字段，只把拆分后的 `models` 列表传下去。
            models: Final = [model.strip() for model in data.pop("model").split(",")]
            # 调用 `litellm/router.py:abatch_completion`；模型列表单独作为 `models=`，其余字段照常展开。
            # 它按 `messages` 的形状区分一个会话发给多个模型，或多个会话分别发给多个模型。
            return llm_router.abatch_completion(models=models, **data)

    # 没有命中前面的分支且 `data` 中有 `user_config`，就用请求附带的 Router 配置。
    elif "user_config" in data:
        # 本文件的 `_route_user_config_request` 过滤配置并创建临时 Router，取到调用结果后执行 `discard()`。
        # 对异步方法来说，此结果是尚未执行的协程。这里不使用全局 Router。
        return _route_user_config_request(data, route_type)

    # 单次 Router 覆盖：共享请求处理会把 key 或团队的 `router_settings` 放到这个字段。
    # 这里把配置转成单次调用参数，不新建 Router，也不改全局配置。
    elif "router_settings_override" in data:
        # Apply per-request router settings overrides from key/team config
        # Instead of creating a new Router (expensive), merge settings into kwargs
        # The Router already supports per-request overrides for these settings
        # 取出这份配置并移除外层键，避免把整个字典传给下游。例如 `{"num_retries": 2, "timeout": 20}`。
        override_settings: Final = data.pop("router_settings_override")

        # Settings that the Router accepts as per-request kwargs
        # These override the global router settings for this specific request
        # 定义可合并的字段白名单；配置里不在列表中的键不会在此处复制。
        per_request_settings: Final = [
            # 一般失败后的备用模型组，例如 `[{"support-chat": ["support-backup"]}]`。
            "fallbacks",
            # 上下文长度超限时使用的备用模型组，比如改用支持更长输入的部署所在组。
            "context_window_fallbacks",
            # 命中供应商内容策略错误时使用的备用模型组，和一般回退分开配置。
            "content_policy_fallbacks",
            # 传给 Router 重试逻辑的本次重试次数；一次初始调用不算重试。
            "num_retries",
            # 请求超时，例如 `20` 秒；Router 算非流式超时时会读取这个参数。
            "timeout",
            # 按模型组细化重试策略，让各组可按异常类型分别限制重试次数。
            "model_group_retry_policy",
            # 本次部署选择策略，例如 `least-busy`；Router 会解析是否支持此覆盖值。
            "routing_strategy",
            # 本次是否启用部署标签过滤；例如配置值 `True` 可在前面清除请求字段后重新补入。
            "enable_tag_filtering",
        ]

        # Merge override settings into data (only if not already set in request)
        # `for` 按名单遍历字段名；每轮 `key` 是一个字符串，例如 `num_retries`。
        for key in per_request_settings:
            # 只有配置提供该键、请求字典又没有它才复制；现有值即使为 `None` 也不会被替换。
            if key in override_settings and key not in data:
                # 把配置项补成请求的顶层字段。例如补入 `num_retries=2`，让后续展开参数时传给 Router。
                data[key] = override_settings[key]

        # Use main router with overridden kwargs
        # 有全局 Router 就继续复用它，只把本次合并后的字典传给这次调用。
        if llm_router is not None:
            # 返回全局 Router 的对应调用协程；合并进去的字段作为该方法的关键字参数。
            return getattr(llm_router, f"{route_type}")(**data)
        # 如果 Router 不存在，切换到 SDK 路径。
        else:
            # 直接返回 SDK 对应的调用协程；参数仍使用合并后的 `data`。
            return getattr(litellm, f"{route_type}")(**data)
    # 之前的特殊分发均未命中且有全局 Router，才继续执行普通分发判断。
    elif llm_router is not None:
        # 本文件的停用检查按模型和团队取部署；只有查到至少一个且全部标记 `blocked=True` 才抛 403。
        # `model_name` 用 `.get()` 读取，没模型名也可进入下方不要求模型的分支。
        _raise_if_model_fully_blocked(llm_router=llm_router, model_name=data.get("model"), team_id=team_id)
        # Evals API: always route to litellm directly (not through router)
        # But extract model credentials if a model is provided
        # 评测 API 的这些操作最终直接调用 SDK；全局 Router 仅用于尝试取得部署参数。
        if route_type in [
            # 创建评测定义，让后续运行可以引用其 ID。
            "acreate_eval",
            # 列出已有评测定义。
            "alist_evals",
            # 按 `eval_id` 读取评测定义。
            "aget_eval",
            # 按 `eval_id` 更新评测定义。
            "aupdate_eval",
            # 按 `eval_id` 删除评测定义。
            "adelete_eval",
            # 将取消评测的调用类型纳入同一分发规则。
            "acancel_eval",
            # 在指定评测下创建一次运行。
            "acreate_run",
            # 列出指定评测下的运行记录。
            "alist_runs",
            # 按 `eval_id` 和 `run_id` 读取运行记录。
            "aget_run",
            # 取消指定的一次评测运行。
            "acancel_run",
            # 删除指定的一次评测运行。
            "adelete_run",
        # 只要匹配名单中的一项，就进入下面的评测分支。
        ]:
            # If a model is provided, get its credentials from the router
            # 从请求中取 `model` 作为待查部署的标识；没有则是 `None`。
            model: Final = data.get("model")
            # 有真值的模型名且 Router 为真才查部署；否则直接走下方的 SDK 调用。
            if model and llm_router:
                # `try` 圈住可选的部署参数查询；下面的 `except` 只捕获此块内抛出的异常。
                try:
                    # Try to get deployment credentials for this model
                    # 按部署 ID 查凭据。见 `litellm/router.py:get_deployment_credentials`，返回参数字典或 `None`。
                    # 查不到 ID 或部署已停用时，该方法返回 `None`。
                    deployment_creds = llm_router.get_deployment_credentials(model_id=model)
                    # 没有拿到非空参数字典时，进入按模型组名查找的路径。
                    if not deployment_creds:
                        # Try by model group name
                        # 改把 `model` 当组名，如 `support-chat`；Router 的同名方法只取该组第一条部署。
                        deployment: Final = llm_router.get_deployment_by_model_group_name(model_group_name=model)
                        # 跨行条件同时要求拿到部署、含部署参数，且该部署未被停用。
                        if (
                            # 查到部署才会读取下面的字段；条件的 `and` 避免对 `None` 读属性。
                            deployment
                            # 部署要有 `litellm_params`，其中包含 SDK 调用可能需要的供应商配置。
                            and deployment.litellm_params
                            # `litellm/router.py:_is_deployment_blocked` 读取 `model_info.blocked`，跳过显式停用的部署。
                            and not llm_router._is_deployment_blocked(deployment)
                        # 三个条件都通过才从这个部署提取参数。
                        ):
                            # Pydantic 模型的 `model_dump()` 转成字典，`exclude_none=True` 不输出值为 `None` 的字段。
                            # 可能得到 `{"model": "openai/gpt-4o", "api_base": "https://example.com"}` 等字段。
                            deployment_creds = deployment.litellm_params.model_dump(exclude_none=True)

                    # If we found credentials, merge them into data (but don't override user-provided values)
                    # 参数字典非空才合并；ID 查询结果与模型组查询结果都走这里。
                    if deployment_creds:
                        # `dict.update()` 原地合并字典，遇到同名键时以部署字段为准，这和上方英文注释的说法不同。
                        data.update(deployment_creds)
                # `except Exception` 捕获查找、转换或合并过程中的一般异常，比只捕获某种查询错误更宽。
                except Exception:
                    # If we can't get deployment creds, continue without them
                    # `pass` 是空语句：不处理这个异常，继续准备 SDK 调用。
                    pass

            # 返回评测操作的 SDK 协程，使用此刻的 `data`，不把评测请求再交给 Router 调度。
            return getattr(litellm, f"{route_type}")(**data)
        # Skip model-based routing for container operations
        # 容器操作在代理层不先按模型组分发，匹配下方名单就交给 Router 的容器入口。
        if route_type in [
            # 创建容器；创建时不需要已有的 `container_id`。
            "acreate_container",
            # 列出容器；列表也不指向某个现有容器。
            "alist_containers",
            # 按 `container_id` 读取容器信息。
            "aretrieve_container",
            # 按 `container_id` 删除容器。
            "adelete_container",
            # 把文件上传到指定容器。
            "aupload_container_file",
            # 列出指定容器里的文件。
            "alist_container_files",
            # 按 `container_id` 和 `file_id` 读取文件信息。
            "aretrieve_container_file",
            # 从指定容器删除指定文件。
            "adelete_container_file",
            # 读取容器文件的实际内容，与读取文件信息是两个操作。
            "aretrieve_container_file_content",
        # 名单中任一容器操作都走下面的 Router 方法。
        ]:
            # 返回 Router 的容器协程；其 `_init_containers_api_endpoints` 可从容器 ID 解析原部署。
            return getattr(llm_router, f"{route_type}")(**data)
        # Interactions API: create with agent, get/delete/cancel don't need model routing
        # Google Interactions API 在这里按调用类型分发，代理不先要求请求模型名能匹配模型组。
        if route_type in [
            # 创建交互，可以由请求携带的 `agent` 或 `model` 指定目标。
            "acreate_interaction",
            # 按 `interaction_id` 查询已有交互。
            "aget_interaction",
            # 按 `interaction_id` 删除已有交互。
            "adelete_interaction",
            # 按 `interaction_id` 取消交互。
            "acancel_interaction",
        # 名单覆盖创建、获取、删除、取消这四类交互操作。
        ]:
            # 交给 Router 的交互协程；其 `_init_interactions_api_endpoints` 会区分按模型和按 agent 的调用。
            return getattr(llm_router, f"{route_type}")(**data)
        # Managed Agents API: these don't need model routing
        # 匹配 Google Managed Agents API 的管理操作，不继续执行下面的模型名判断。
        if route_type in [
            # 创建受管 Agent。
            "acreate_agent",
            # 列出受管 Agent。
            "alist_agents",
            # 按资源名称 `name` 查询 Agent。
            "aget_agent",
            # 按资源名称 `name` 删除 Agent。
            "adelete_agent",
            # 列出指定 Agent 的版本。
            "alist_agent_versions",
        # 名单内的管理操作统一进入下一行。
        ]:
            # 返回 Router 的 Agent 协程；其 `_init_managed_agents_api_endpoints` 默认供应商为 `gemini`。
            return getattr(llm_router, f"{route_type}")(**data)
        # 这些可省略模型的操作，在 `model` 缺失或为空时可直接调用 SDK。
        if route_type in [
            # 列出视频任务。
            "avideo_list",
            # 按 `video_id` 查询视频任务状态。
            "avideo_status",
            # 按 `video_id` 取得视频内容。
            "avideo_content",
            # 以现有视频为基础创建混剪。
            "avideo_remix",
            # 创建视频角色。
            "avideo_create_character",
            # 读取已有视频角色的信息。
            "avideo_get_character",
            # 编辑视频。
            "avideo_edit",
            # 延长视频。
            "avideo_extension",
            # 列出指定向量库的文件。
            "avector_store_file_list",
            # 读取一个向量库文件的信息。
            "avector_store_file_retrieve",
            # 读取向量库中指定文件的内容。
            "avector_store_file_content",
            # 删除向量库中的指定文件。
            "avector_store_file_delete",
            # 创建供应商侧的 Skill 资源。
            "acreate_skill",
            # 列出供应商侧的 Skill 资源。
            "alist_skills",
            # 读取指定的 Skill 资源。
            "aget_skill",
            # 删除指定的 Skill 资源。
            "adelete_skill",
            # 将 RAG 数据摄取也纳入无模型的直接分发名单。
            "aingest",
        # 除了操作在名单中，`model` 还须缺失、为 `None` 或为空串；只含空格的字符串不算。
        ] and (data.get("model") is None or data.get("model") == ""):
            # These endpoints don't need a model, use custom_llm_provider directly
            # 直接返回 SDK 协程；参数可带 `custom_llm_provider`，不在这里用 `model` 选部署。
            return getattr(litellm, f"{route_type}")(**data)

        # 有团队 ID 才调用 `litellm/router.py:map_team_model`，用团队 ID 和请求中的模型名一起查。
        # `data["model"]` 要求该键存在。同组有团队部署时通常返回同一公开名；没匹配则返回 `None`。
        team_model_name: Final = llm_router.map_team_model(data["model"], team_id) if team_id is not None else None
        # 查到团队模型就优先走团队路径，不再判断普通模型、通配或透传。
        if team_model_name is not None:
            # 把团队公开模型名写回请求，让后续 Router 保留该组内的多个候选部署。
            data["model"] = team_model_name
            # 返回 Router 的调用协程；展开参数时保留请求原有的团队元数据。
            return getattr(llm_router, f"{route_type}")(**data)

        # 团队路径没有命中时，检查能否把请求的模型名直接交给 Router。
        elif (
            # 括号里的第一种情况要求调用方是无团队的代理管理员。
            is_proxy_admin_without_team
            # 请求名还须不在全局模型组名集合中；全局模型可以由后面的通用判断处理。
            and data["model"] not in router_model_names
            # 并且请求名出现在 `team_public_model_names`，即团队公开模型名的集合。
            and data["model"] in llm_router.team_public_model_names
        # `or` 后是另一种情况，不限定管理员：Router 已认识这个模型组名、部署 ID、别名或可调用路由组。
        # 判断方法见 `litellm/router.py:is_recognized_model`；通配和默认部署留给后续分支判断。
        ) or llm_router.is_recognized_model(data["model"]):
            # 任一情况成立，就返回 Router 的对应协程，用请求中的原模型名继续处理。
            return getattr(llm_router, f"{route_type}")(**data)

        # 没命中以上条件且不在全局模型组名集合时，按下方顺序尝试透传、回退和特殊接口。
        elif data["model"] not in router_model_names:
            # Check wildcards before checking deployment_names
            # Priority: 1. Exact model_name match, 2. Wildcard match, 3. deployment_names match
            # 先读 Router 的 `pass_through_all_models` 开关；开启时优先于下方的默认或通配部署分支。
            if llm_router.router_general_settings.pass_through_all_models:
                # 把原模型名和请求参数直接交给 SDK，省去这里的 Router 部署判断。
                return getattr(litellm, f"{route_type}")(**data)
            # 未开启透传时，只要有默认部署或至少一条全局通配规则，就先把请求交给 Router。
            # 条件只检查规则存在与否，没有在这行验证通配规则匹配当前模型。
            elif llm_router.default_deployment is not None or len(llm_router.pattern_router.patterns) > 0:
                # 返回 Router 协程；由 Router 处理后续匹配，不在代理层挑选具体部署。
                return getattr(llm_router, f"{route_type}")(**data)
            # 上面都没匹配时，检查名称是否是某条部署的 `litellm_params.model`，如 `azure/support-deployment`。
            elif data["model"] in llm_router.deployment_names:
                # Only match deployment_names if no wildcard matched
                # `specific_deployment=True` 让 Router 按供应商侧模型名找部署，而不是按代理暴露的模型组名找。
                return getattr(llm_router, f"{route_type}")(**data, specific_deployment=True)
            # 没有按模型名定路时，下面这些特殊调用类型仍会交给 Router 的对应方法。
            elif route_type in [
                # 内容审核可由相应处理器处理，代理不要求事先匹配一个模型组。
                "amoderation",
                # 按 `response_id` 读取已有响应。
                "aget_responses",
                # 按 `response_id` 删除已有响应。
                "adelete_responses",
                # 按 `response_id` 取消已有响应。
                "acancel_responses",
                # 按 `response_id` 列出响应所用的输入项。
                "alist_input_items",
                # 创建向量库。
                "avector_store_create",
                # 在向量库中执行检索。
                "avector_store_search",
                # 读取指定向量库的信息。
                "avector_store_retrieve",
                # 列出可访问的向量库。
                "avector_store_list",
                # 更新指定向量库。
                "avector_store_update",
                # 删除指定向量库。
                "avector_store_delete",
                # 把已有文件关联到指定向量库。
                "avector_store_file_create",
                # 列出向量库文件；没有模型的情形前面已直接走 SDK。
                "avector_store_file_list",
                # 读取向量库文件信息；此处处理未匹配模型路线的情形。
                "avector_store_file_retrieve",
                # 读取向量库文件的内容；无模型分支已先于此判断。
                "avector_store_file_content",
                # 更新向量库文件。
                "avector_store_file_update",
                # 删除向量库文件；没有模型时前面的 SDK 分支优先。
                "avector_store_file_delete",
                # 搜索 API 也允许交给 Router 的搜索入口继续处理。
                "asearch",
                # 名单还重复列出创建容器；实际已被前面的容器分支接走。
                "acreate_container",
                # 这里重复列出容器列表操作；前面的容器分支先返回。
                "alist_containers",
                # 这里重复列出读取容器；到不了此处的这一项。
                "aretrieve_container",
                # 这里重复列出删除容器；前面的容器分支已处理。
                "adelete_container",
                # 这里重复列出容器文件上传；仍由前面的容器分支接走。
                "aupload_container_file",
                # 这里重复列出容器文件列表；前面已处理。
                "alist_container_files",
                # 这里重复列出读取容器文件信息；前面已处理。
                "aretrieve_container_file",
                # 这里重复列出删除容器文件；前面已处理。
                "adelete_container_file",
                # 这里重复列出读取容器文件内容；前面已处理。
                "aretrieve_container_file_content",
            # 匹配名单就走 Router 的对应入口，不因前面的模型判断未命中而立即报错。
            ]:
                # These endpoints can work with or without model parameter
                # 返回 Router 协程；例如响应资源操作可以由 Router 从 `response_id` 解析模型 ID。
                return getattr(llm_router, f"{route_type}")(**data)
            # 剩下若是这些视频操作，先尝试返回 Router 方法的调用结果。
            elif route_type in [
                # 视频状态查询在没有模型时已走 SDK；这里处理模型路线未匹配的情形。
                "avideo_status",
                # 有模型但未匹配路线时，视频内容读取也尝试 Router。
                "avideo_content",
                # 视频混剪操作在这条回退名单内。
                "avideo_remix",
                # 视频角色创建操作也在名单内。
                "avideo_create_character",
                # 获取视频角色信息也在名单内。
                "avideo_get_character",
                # 视频编辑也尝试从 Router 入口继续。
                "avideo_edit",
                # 视频延长也尝试从 Router 入口继续。
                "avideo_extension",
            # 只有名单里这几种视频操作会进入下面的 `try`。
            ]:
                # Video endpoints: If model is provided (e.g., from decoded video_id or target_model_names),
                # try router first to allow for multi-deployment load balancing
                # 这里只包住取得方法和构造调用的过程；还没有等待 Router 协程运行。
                try:
                    # 返回视频操作的待执行协程。等调用方 `await` 时才抛出的异常不会经过这里的 `except`。
                    return getattr(llm_router, f"{route_type}")(**data)
                # 捕获当前同步步骤抛出的 `Exception`，例如 `getattr` 找不到对应方法。
                except Exception:
                    # If router fails (e.g., model not found in router), fall back to direct call
                    # 用相同参数改调 SDK 视频方法，返回 SDK 的协程。
                    return getattr(litellm, f"{route_type}")(**data)
            # 本文件的 `_is_a2a_agent_model` 要求模型名是以 `a2a/` 开头的字符串，如 `a2a/support-agent`。
            elif _is_a2a_agent_model(data.get("model", "")):
                # 按需导入 LiteLLM 内部的 A2A 路由模块；该模块在函数内也会引用本文件的模型错误类型。
                from litellm.proxy.agent_endpoints.a2a_routing import (
                    # `route_a2a_agent_request` 负责查 Agent 注册表、校验访问权限，再把 Agent 地址放入请求。
                    route_a2a_agent_request,
                )

                # `await` 完成注册表查询和权限判断；把认证身份用 `user_api_key_dict=` 传给 A2A 助手。
                # A2A 是 Agent-to-Agent。这次等待只执行路由助手，助手通常再返回供应商调用协程。
                result: Final = await route_a2a_agent_request(data, route_type, user_api_key_dict=user_api_key_dict)
                # 助手返回 `None` 表示它未接管请求；非 `None` 才停止选路。
                if result is not None:
                    # 直接交回 A2A 路由结果，让调用方执行拿到的协程。
                    return result
                # Fall through to raise exception below if result is None

    # 无 Router 时，如果网关设置过启动模型，或这是通用 `allm_passthrough_route`，则允许走 SDK。
    elif user_model is not None or route_type == "allm_passthrough_route":
        # 按 `route_type` 调 SDK 并返回协程；这行不会把 `user_model` 写回 `data`。
        return getattr(litellm, f"{route_type}")(**data)

    # if no route found then it's a bad request
    # 用本文件的端点映射把方法名换成对客户端更好认的路径，如 `acompletion` 对应 `/chat/completions`。
    route_name: Final = ROUTE_ENDPOINT_MAPPING.get(route_type, route_type)
    # `raise` 抛本文件的 `ProxyModelNotFoundError`，携带 HTTP 400，并由外层 `route_request` 决定是否补载。
    raise ProxyModelNotFoundError(
        # 错误正文使用上面解析的端点名；映射没登记时沿用调用类型。
        route=route_name,
        # 带上请求里的模型名，帮助定位未找到的是哪个模型；键缺失时用空串。
        model_name=data.get("model", ""),
    )
