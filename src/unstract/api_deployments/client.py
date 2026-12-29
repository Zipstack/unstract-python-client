"""This module provides an API client to invoke APIs deployed on the Unstract
platform.

Classes:
    APIDeploymentsClient: A class to invoke APIs deployed on the Unstract platform.
    AgenticExtractClient: A class to run the Agentic Extraction API -- submit
        documents against a key-value schema, poll, and read results.
    PlatformKeyClient: A class to read the account a platform API key belongs to
        and the deployments in it.
    UnstractError: Base of the exceptions both clients raise, aliased as
        ``APIDeploymentsClientException`` for callers who catch that name.

The two clients take different credentials and are not interchangeable. A
deployment key runs deployments and cannot describe the account; a platform key
describes the account and lists what is in it but cannot run anything. That
split is the API's, not this module's.
"""

import json
import logging
import ntpath
import os
import threading
import time
from typing import Any, Self
from urllib.parse import parse_qs, urljoin, urlparse
from uuid import UUID

import attrs
import httpx

# `requests` is still the transport for the `unstract.clone` subpackage, and it
# supplies the exception classes callers catch by name around these calls. The
# httpx equivalents are not subclasses of those, so they are translated at the
# transport seam.
from requests.exceptions import (
    ConnectionError,
    ConnectTimeout,
    ContentDecodingError,
    InvalidHeader,
    InvalidURL,
    MissingSchema,
    ProxyError,
    ReadTimeout,
    RequestException,
    Timeout,
    TooManyRedirects,
)
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    retry_if_result,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tenacity.wait import wait_base

from unstract.api_deployments._sdk_docstudio import AuthenticatedClient
from unstract.api_deployments._sdk_docstudio.api.agentic_extract import (
    agentic_extract_batch_status,
    agentic_extract_cancel,
    agentic_extract_delete,
    agentic_extract_logs,
    agentic_extract_result,
    agentic_extract_status,
    agentic_extract_submit,
)
from unstract.api_deployments._sdk_docstudio.api.deployment import (
    execute,
    list_deployments,
    status,
)
from unstract.api_deployments._sdk_docstudio.api.identity import whoami
from unstract.api_deployments._sdk_docstudio.models import (
    AgenticExtractSubmit,
    ExecuteRequest,
)
from unstract.api_deployments._sdk_docstudio.types import UNSET, File, Unset
from unstract.api_deployments.utils import UnstractUtils


def _translate_transport_errors(fn, *args, **kwargs):
    """Re-raise httpx transport failures as their ``requests`` equivalents.

    Callers document and catch the ``requests`` classes, and the retry policy
    keys off them too, so the class chosen here decides whether a failure is
    retried. Every branch is ordered before the base class it derives from.
    ``RequestError`` is the catch-all for the transport subtree, which is where
    a novel failure appears. Failures no retry can fix are pulled out above it:
    ``UnsupportedProtocol`` and ``LocalProtocolError``. httpx puts three families
    outside the subtree: ``InvalidURL``, translated here because ``requests``
    raised its own, and ``StreamError`` and ``CookieConflict``, which propagate
    as themselves.
    """
    try:
        return fn(*args, **kwargs)
    except httpx.ConnectTimeout as e:
        # ConnectTimeout is both a ConnectionError and a Timeout; the plain
        # Timeout httpx implies would stop matching half the callers.
        raise ConnectTimeout(str(e)) from e
    except httpx.ReadTimeout as e:
        raise ReadTimeout(str(e)) from e
    except (httpx.WriteTimeout, httpx.PoolTimeout) as e:
        # Neither had a Timeout equivalent: a send that failed and a pool that
        # could not hand out a connection both surfaced as ConnectionError.
        raise ConnectionError(str(e)) from e
    except httpx.TimeoutException as e:
        raise Timeout(str(e)) from e
    except httpx.UnsupportedProtocol as e:
        # A URL rejected before any socket is opened. Deliberately not a
        # ConnectionError: retrying a malformed URL cannot start working.
        raise MissingSchema(str(e)) from e
    except httpx.ProxyError as e:
        raise ProxyError(str(e)) from e
    except httpx.ConnectError as e:
        raise ConnectionError(str(e)) from e
    except httpx.TooManyRedirects as e:
        raise TooManyRedirects(str(e)) from e
    except httpx.DecodingError as e:
        raise ContentDecodingError(str(e)) from e
    except httpx.InvalidURL as e:
        raise InvalidURL(str(e)) from e
    except httpx.LocalProtocolError as e:
        # The request cannot be written as composed -- an api_key carrying a
        # newline is the everyday cause. Deliberately not a ConnectionError:
        # re-sending the identical request cannot start working.
        raise InvalidHeader(str(e)) from e
    except httpx.RequestError as e:
        raise ConnectionError(str(e)) from e


def _query_value(url: str, key: str) -> str:
    """Read one required query parameter out of a URL, absolute or relative.

    Empty is not a usable value here: it polls for an execution the service
    cannot identify and reports whatever it makes of a blank id.
    """
    parsed = urlparse(url)
    value = parse_qs(parsed.query).get(key, [""])[0]
    if not value:
        # Only the path is reported: the query is the service's to shape, and
        # the documented usage prints this exception straight to a log.
        raise APIDeploymentError(
            f"No {key} in the query of {parsed.path!r}. The status endpoint the "
            "service returned carries it; pass that endpoint unmodified."
        )
    return value


def _forwarded_query(url: str) -> dict[str, str]:
    """Everything else the service put on the status endpoint.

    Today it sends only the execution id, but the endpoint is the service's
    instruction for reaching this execution: dropping a parameter it decided to
    add -- a region hint, a cursor -- polls somewhere the execution is not.
    """
    return {
        key: values[-1]
        for key, values in parse_qs(urlparse(url).query, keep_blank_values=True).items()
        if key != "execution_id"
    }


#: How much of an unparseable error body is worth reporting to a caller.
_ERROR_TEXT_LIMIT = 500


def _error_text(body: Any, response) -> str:
    """The reason a non-2xx carries, for a body that is not the endpoint's own
    envelope.

    A refused request answers through the API's exception handler with
    ``{"type", "errors": [{"code", "detail", "attr"}]}``. Anything in front of
    the service -- a proxy, a gateway -- answers however it likes, so a single
    readable string is looked for before falling back to the body itself.
    Neither is the envelope the result fields are read out of, so without this
    the reason is dropped and the caller sees an empty error next to a bare
    status code.
    """
    if isinstance(body, dict):
        errors = body.get("errors")
        if isinstance(errors, list):
            details = [
                str(item["detail"])
                for item in errors
                if isinstance(item, dict) and item.get("detail")
            ]
            if details:
                return "; ".join(details)
        for key in ("message", "detail", "error"):
            value = body.get(key)
            if isinstance(value, str) and value:
                return value
    return (response.text or "").strip()[:_ERROR_TEXT_LIMIT]


def _error_code(body: Any) -> str | None:
    """The machine-readable ``code`` a refusal carries, or ``None``.

    The FIRST entry's, because the API's handler puts the refusal that stopped
    the request first and `_error_text` joins the details in that same order.
    Separate from `_error_text` because the two have different jobs: the text
    is for a human reading a traceback, the code is what a caller branches on,
    and a client that only kept the text forced them to match on prose.
    """
    if not isinstance(body, dict):
        return None
    errors = body.get("errors")
    if not isinstance(errors, list):
        return None
    for item in errors:
        if isinstance(item, dict) and isinstance(item.get("code"), str):
            return item["code"] or None
    return None


class UnstractError(Exception):
    """Base for every error the clients in this package raise.

    ``status_code`` and ``code`` are set by the reader that raised it, when the
    refusal carried them -- ``None`` otherwise, including on an error raised
    before any response (a bad argument, an unreachable host). Declared here so
    a caller can read either without a `getattr` guard.
    """

    #: The HTTP status of the refusal, where one was received.
    status_code: int | None = None
    #: The API's own error code, e.g. ``queue_full``. `None` when the body
    #: carried none -- a proxy's 502 has no envelope to read it from.
    code: str | None = None


class APIDeploymentError(UnstractError):
    """Raised by :class:`APIDeploymentsClient`."""


class PlatformClientError(UnstractError):
    """Raised by :class:`PlatformKeyClient`."""


class AgenticExtractError(UnstractError):
    """Raised by :class:`AgenticExtractClient`."""


class AgenticExtractQueueTimeout(AgenticExtractError):
    """A job was failed by the server after waiting too long for a free slot.

    Distinct from the base error because the response to it is different:
    nothing about the request was wrong, the organisation's concurrency limit
    was saturated for longer than the server's queue bound, and resubmitting
    later is the remedy. A caller retrying every `AgenticExtractError` the same
    way would retry a 400 forever and give up on this one.
    """


def _as_uuid(value: UUID | str, what: str) -> UUID:
    """A job or batch id as the generated builder's path converter wants it.

    The builder calls `quote(str(value))`, so a plain string would reach the
    URL unvalidated and a typo would arrive at the server as a 404 rather than
    as a local error naming the argument.
    """
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError) as exc:
        raise AgenticExtractError(f"{what} is not a UUID: {value!r}") from exc


#: The name this exception shipped under. Aliased to the base, not a leaf, so
#: it keeps catching everything either client raises.
APIDeploymentsClientException = UnstractError


class _WaitRetryAfterOrExponentialJitter(wait_base):
    """Wait strategy that respects Retry-After on 429, else exponential jitter.

    For 429 responses with a valid ``Retry-After`` header the server-requested
    delay is used.  In every other case the strategy delegates to
    ``wait_exponential_jitter`` (additive jitter).
    """

    def __init__(
        self,
        initial: float,
        max: float,
        exp_base: float,
        jitter: float,
    ) -> None:
        super().__init__()
        self._exp_jitter = wait_exponential_jitter(
            initial=initial, max=max, exp_base=exp_base, jitter=jitter
        )

    def __call__(self, retry_state: RetryCallState) -> float:
        outcome = retry_state.outcome
        if outcome and not outcome.failed:
            response = outcome.result()
            if response is not None and getattr(response, "status_code", None) == 429:
                retry_after = response.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        return float(retry_after)
                    except (ValueError, TypeError):
                        pass
        return self._exp_jitter(retry_state)


#: Request fields this client generates itself. Any other field the generated
#: builder writes is reset to UNSET (body) or filtered out (query) before the
#: request goes out, so a new parameter must be added here to be sent at all.
#: This bounds what the client generates, not the whole outgoing query: the
#: status endpoint's own query is forwarded on top by design (see
#: ``_forwarded_query``).
_EXECUTE_SEND_ONLY = frozenset(
    {"timeout", "include_metadata", "files", "additional_properties"}
)
_STATUS_SEND_ONLY = frozenset({"execution_id", "include_metadata"})


class _HttpxFacade:
    """Transport shared by the clients in this module.

    The pooled transport, the retry policy and the translation of httpx
    failures into the ``requests`` types callers catch live here, so the
    clients cannot drift apart on them. A subclass sets ``base_url``,
    ``api_key``, ``verify``, ``transport_timeout`` and the retry knobs in its
    own ``__init__``, and ``_error_class`` to the exception it raises.
    """

    #: Exception raised for anything this transport reports. Subclasses narrow it.
    _error_class: type[UnstractError] = UnstractError

    def _is_retryable_status(self, status_code: int) -> bool:
        """Checks whether a status code should trigger a retry.

        Args:
            status_code (int): The HTTP status code to check.

        Returns:
            bool: True if the request should be retried.
        """
        return status_code >= 500 or status_code == 429

    @property
    def _transport(self) -> AuthenticatedClient:
        """The HTTP client and its connection pool, built on first use.

        Both the wrapper and the pool inside it are built under the lock. The
        pool is what holds sockets, and ``AuthenticatedClient`` builds it lazily
        without synchronising, so two threads racing the first call would
        otherwise each build one and drop the loser still holding its sockets.
        """
        if self._transport_client is None:
            with self._transport_lock:
                if self._transport_client is None:
                    transport = AuthenticatedClient(
                        base_url=self.base_url,
                        token=self.api_key,
                        verify_ssl=self.verify,
                        timeout=httpx.Timeout(self.transport_timeout),
                        raise_on_unexpected_status=False,
                        # The previous transport followed redirects. Without this
                        # a 30x from a load balancer is read as a terminal result
                        # with no status, which a poll loop reports as a
                        # finished-and-empty job.
                        follow_redirects=True,
                    )
                    transport.get_httpx_client()
                    self._transport_client = transport
        return self._transport_client

    def close(self) -> None:
        """Release the pooled connections this client holds.

        The transport is kept between calls so connections are reused; nothing
        else releases its sockets, and a client built per job would otherwise
        accumulate pools until each instance is collected. Safe to call more
        than once, and the next request builds a fresh transport.
        """
        with self._transport_lock:
            transport, self._transport_client = self._transport_client, None
        if transport is not None:
            transport.get_httpx_client().close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _send(self, method: str, url: str, **kwargs) -> httpx.Response:
        """Issue one request, translating transport failures on the way out.

        Translation happens here rather than around the retry loop, so
        the retry policy still sees the exception types it is configured
        to retry.

        The credential is read per request rather than captured with the
        transport, so assigning ``api_key`` takes effect on the next call the
        way it did when every call built its own header.
        """
        kwargs["headers"] = {
            **(kwargs.get("headers") or {}),
            "Authorization": f"Bearer {self.api_key}",
        }

        def _issue() -> httpx.Response:
            client = self._transport.get_httpx_client()
            try:
                return client.request(method, url, **kwargs)
            except RuntimeError as e:
                # A close on another thread mid-send. httpx raises a bare
                # RuntimeError for it, which the translator does not cover.
                if not client.is_closed:
                    raise
                raise ConnectionError(str(e)) from e

        return _translate_transport_errors(_issue)

    @staticmethod
    def _read_body(response):
        """Read the JSON body directly, never the generated response model.

        A model is only built for the statuses the spec declares, and error
        bodies are typed loosely, so an undeclared status or any error response
        has no usable model. ``None`` means there is nothing to read: either the
        body was not JSON, or it was the JSON literal ``null``.
        """
        try:
            return response.json()
        except ValueError:
            return None

    @staticmethod
    def _rewind_files(files):
        """Rewinds file objects so they can be re-sent on retry."""
        for file_tuple in files:
            file_obj = file_tuple[1]
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            elif isinstance(file_obj, tuple) and len(file_obj) >= 2:
                if hasattr(file_obj[1], "seek"):
                    file_obj[1].seek(0)

    def _request_with_retry(
        self, method: str, url: str, *, refusals_only: bool = False, **kwargs
    ) -> httpx.Response:
        """Makes an HTTP request with exponential backoff retry logic.

        Uses ``tenacity`` with additive jitter and Retry-After support.

        Args:
            method (str): The HTTP method (e.g., "GET", "POST").
            url (str): The request URL.
            refusals_only (bool): Retry ONLY a 429, and no transport failure.
                For a request that may have been carried out: a 429 is the
                server saying it did not accept the request, so replaying it
                cannot duplicate anything, while a 5xx or a dropped connection
                leaves that unknown and a retry can pay for the work twice.
            **kwargs: Additional keyword arguments passed to the transport.

        Returns:
            The response from the request.

        Raises:
            ConnectionError: If a connection error persists after all retries.
            Timeout: If a timeout persists after all retries.
        """
        files = kwargs.get("files")

        def _before_sleep(retry_state: RetryCallState):
            attempt = retry_state.attempt_number
            delay = retry_state.next_action.sleep
            outcome = retry_state.outcome
            if outcome.failed:
                exc = outcome.exception()
                self.logger.warning(
                    "%s during request to %s. Retrying in %.1fs (attempt %d/%d).",
                    type(exc).__name__,
                    url,
                    delay,
                    attempt,
                    self.max_retries,
                )
            else:
                response = outcome.result()
                self.logger.warning(
                    "Request to %s returned %d. Retrying in %.1fs (attempt %d/%d).",
                    url,
                    response.status_code,
                    delay,
                    attempt,
                    self.max_retries,
                )
            # Rewind file objects before next attempt
            if files:
                self._rewind_files(files)

        def _retry_error_callback(retry_state: RetryCallState):
            outcome = retry_state.outcome
            if outcome.failed:
                exc = outcome.exception()
                self.logger.warning(
                    "%s during request to %s. Retries exhausted (%d/%d).",
                    type(exc).__name__,
                    url,
                    self.max_retries,
                    self.max_retries,
                )
                raise exc
            response = outcome.result()
            self.logger.warning(
                "Request to %s returned %d. Retries exhausted (%d/%d).",
                url,
                response.status_code,
                self.max_retries,
                self.max_retries,
            )
            return response

        retrier = Retrying(
            stop=stop_after_attempt(self.max_retries + 1),
            wait=_WaitRetryAfterOrExponentialJitter(
                initial=self.initial_delay,
                max=self.max_delay,
                exp_base=self.backoff_factor,
                jitter=self.jitter,
            ),
            retry=(
                retry_if_result(lambda r: r.status_code == 429)
                if refusals_only
                else (
                    retry_if_result(lambda r: self._is_retryable_status(r.status_code))
                    | retry_if_exception_type((ConnectionError, Timeout))
                )
            ),
            before_sleep=_before_sleep,
            retry_error_callback=_retry_error_callback,
            sleep=time.sleep,
            reraise=False,
        )

        return retrier(self._send, method, url, **kwargs)


class APIDeploymentsClient(_HttpxFacade):
    """A class to invoke APIs deployed on the Unstract platform."""

    _error_class = APIDeploymentError

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger(__name__)
    log_stream_handler = logging.StreamHandler()
    log_stream_handler.setFormatter(formatter)
    logger.addHandler(log_stream_handler)

    api_key = ""
    api_timeout = 300
    in_progress_statuses = ["PENDING", "EXECUTING", "READY", "QUEUED", "INITIATED"]

    def __init__(
        self,
        api_url: str,
        api_key: str,
        api_timeout: int = 300,
        logging_level: str = "INFO",
        include_metadata: bool = False,
        verify: bool = True,
        max_retries: int = 4,
        initial_delay: float = 2.0,
        max_delay: float = 60.0,
        backoff_factor: float = 2.0,
        jitter: float = 1.0,
        *,
        transport_timeout: float | None = None,
    ):
        """Initializes the APIClient class.

        Args:
            api_key (str): The API key to authenticate the API request.
            api_timeout (int): Backend execution mode sent with the request —
                see ``timeout`` on ``structure_file``. ``0`` or below queues the
                execution and returns; above it the call runs synchronously and
                the value bounds how long the backend waits.
            logging_level (str): The logging level to log messages.
            max_retries (int): Maximum number of retry attempts for failed requests.
            initial_delay (float): Initial delay in seconds before the first retry.
            max_delay (float): Maximum delay in seconds between retries.
            backoff_factor (float): Multiplier applied to delay for each retry.
            jitter (float): Maximum additive jitter in seconds added to each delay.
            transport_timeout (float | None): Socket timeout in seconds. Unset
                means a stalled connection blocks forever, which is what the
                released client did; ``api_timeout`` cannot serve here because
                it is an execution mode, not a socket timeout.
        """
        if logging_level == "":
            logging_level = os.getenv("UNSTRACT_API_CLIENT_LOGGING_LEVEL", "INFO")
        if logging_level == "DEBUG":
            self.logger.setLevel(logging.DEBUG)
        elif logging_level == "INFO":
            self.logger.setLevel(logging.INFO)
        elif logging_level == "WARNING":
            self.logger.setLevel(logging.WARNING)
        elif logging_level == "ERROR":
            self.logger.setLevel(logging.ERROR)

        self.logger.debug("Logging level set to: " + logging_level)

        if api_key == "":
            self.api_key = os.getenv("UNSTRACT_API_DEPLOYMENT_KEY", "")
        else:
            self.api_key = api_key
        self.logger.debug("API key set to: " + UnstractUtils.redact_key(self.api_key))

        self.api_timeout = api_timeout
        self.api_url = api_url
        self.__save_base_url(api_url)
        self.include_metadata = include_metadata
        self.verify = verify
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter
        self.transport_timeout = transport_timeout
        self._transport_client = None
        self._transport_lock = threading.Lock()

    def __save_base_url(self, full_url: str):
        """Extracts the base URL from the full URL and saves it.

        Args:
            full_url (str): The full URL of the API.
        """
        parsed_url = urlparse(full_url)
        self.base_url = parsed_url.scheme + "://" + parsed_url.netloc
        self.logger.debug("Base URL: " + self.base_url)

    @property
    def _deployment_route(self) -> tuple[str, str]:
        """Organisation and API name, from the deployment URL's last two
        segments."""
        segments = urlparse(self.api_url).path.strip("/").split("/")
        if len(segments) < 2:
            raise APIDeploymentError(
                f"Cannot derive organisation and API name from api_url: {self.api_url}"
            )
        return segments[-2], segments[-1]

    def _spec_route(self) -> str:
        """The path the spec routes a poll to, or ``""`` when the deployment URL
        carries no organisation and API name to build one from.

        Built through the generated builder so it follows the spec rather than a
        copy of it.
        """
        try:
            org_name, api_name = self._deployment_route
        except APIDeploymentError:
            return ""
        return status._get_kwargs(org_name, api_name, execution_id="")["url"]

    def _status_url(self, endpoint: str) -> str:
        """Absolute URL to poll, under the deployment's own path prefix.

        ``base_url`` is scheme and host only, so a deployment served under a path
        prefix would execute -- the execute call sends the caller's URL verbatim
        -- and then never poll. The prefix is whatever precedes the spec route
        inside the deployment URL. Where the two do not line up there is no
        prefix to derive, and the path the service returned is used as it came:
        a guessed path polls nothing, and the execution behind it has already
        been paid for.

        A deployment URL with no organisation and API name in it -- an ingress
        rewrite short enough to have neither -- has no route to line up against
        and takes that same branch. The released client polled those, and the
        execution has already been submitted by the time this runs.

        Only the path is taken. A scheme and host in the reply would otherwise
        decide where the deployment key is sent, and the reply is not the thing
        that gets to choose that.
        """
        path = self._spec_route()
        route = path.rstrip("/")
        prefix = urlparse(self.api_url).path.rstrip("/")
        if route and prefix.endswith(route):
            return self.base_url + prefix[: -len(route)] + path
        # Joined rather than concatenated: the query travels as params.
        return urljoin(
            self.base_url,
            urlparse(endpoint)._replace(scheme="", netloc="", query="").geturl(),
        )

    def structure_file(
        self,
        file_paths: list[str],
        *,
        timeout: int | Unset = UNSET,
        include_metadata: bool | Unset = UNSET,
        include_metrics: bool | Unset = UNSET,
        include_extracted_text: bool | Unset = UNSET,
        tags: str | Unset = UNSET,
        llm_profile_id: str | None | Unset = UNSET,
        hitl_queue_name: str | None | Unset = UNSET,
        hitl_packet_id: str | None | Unset = UNSET,
        presigned_urls: list[str] | Unset = UNSET,
        custom_data: Any | Unset = UNSET,
    ) -> dict:
        """Invokes the API deployed on the Unstract platform.

        The keyword arguments are the request parameters the deployment accepts,
        named as the API names them. One left unset is not sent at all, so the
        server picks its own default; ``timeout`` and ``include_metadata`` fall
        back to the values given at construction.

        Args:
            file_paths (list[str]): The file path to the file to be uploaded.
            timeout (int): Execution mode — ``0`` or below queues the execution
                and returns immediately; above it the call runs synchronously.
            include_metadata (bool): Include metadata in the result.
            include_metrics (bool): Include metrics in the result.
            include_extracted_text (bool): Include the extracted text.
            tags (str): Comma-separated tag names.
            llm_profile_id (str): LLM profile to override the deployment's.
            hitl_queue_name (str): Human-in-the-loop queue to route the file to.
            hitl_packet_id (str): Human-in-the-loop packet to attach the file to.
            presigned_urls (list[str]): URLs to fetch the inputs from.
            custom_data (Any): Arbitrary JSON. The service returns it under
                each result item's ``metadata.custom_data``, which is server
                behaviour: the spec carries the field on the request only, so
                the round trip is not declared and nothing here pins it.
                Anything that is not already a string is serialised to JSON
                before it is sent.

        Returns:
            dict: The response from the API.
        """
        self.logger.debug("Invoking API: " + self.api_url)
        self.logger.debug("File paths: " + str(file_paths))

        requested = {
            "timeout": timeout,
            "include_metadata": include_metadata,
            "include_metrics": include_metrics,
            "include_extracted_text": include_extracted_text,
            "tags": tags,
            "llm_profile_id": llm_profile_id,
            "hitl_queue_name": hitl_queue_name,
            "hitl_packet_id": hitl_packet_id,
            "presigned_urls": presigned_urls,
            "custom_data": custom_data,
        }
        # ``None`` is dropped with ``UNSET``: these are optional overrides, and a
        # form field carries no null, so one would go out as the string "None"
        # for the service to look up.
        requested = {
            k: v
            for k, v in requested.items()
            if not isinstance(v, Unset) and v is not None
        }
        if "custom_data" in requested and not isinstance(requested["custom_data"], str):
            # A form field carries text, and the generated encoder writes
            # ``str(value)`` -- a Python repr, which the server's JSON field
            # cannot parse. Strings are passed through, so a caller already
            # serialising its own payload is unaffected.
            requested["custom_data"] = json.dumps(requested["custom_data"])
        params = {
            "timeout": self.api_timeout,
            "include_metadata": self.include_metadata,
            **requested,
        }
        send_only = _EXECUTE_SEND_ONLY | requested.keys()

        handles = []
        try:
            for file_path in file_paths:
                handles.append(open(file_path, "rb"))
        except OSError as e:
            # Every open failure, not just a missing file: a directory or an
            # unreadable path would otherwise leave the handles opened so far
            # held by the traceback, and reach the caller as a builtin rather
            # than the exception this class documents.
            for handle in handles:
                handle.close()
            reason = (
                "File not found"
                if isinstance(e, FileNotFoundError)
                else "Cannot read file"
            )
            raise APIDeploymentError(f"{reason}: {e}") from e

        body = ExecuteRequest(
            files=[
                File(
                    payload=handle,
                    file_name=ntpath.basename(file_path),
                    mime_type="application/octet-stream",
                )
                for file_path, handle in zip(file_paths, handles)
            ],
            **params,
        )
        # Only the fields this client sets are sent. Every other field carries the
        # spec's declared default, and sending a default is not the same as
        # omitting it: it pins a value the server would otherwise choose, and the
        # two diverge the moment the server's own default changes.
        for field in attrs.fields(ExecuteRequest):
            if field.name not in send_only:
                setattr(body, field.name, UNSET)

        # Placeholders: the generated builder only spends these on the URL, and
        # the URL is discarded below in favour of the caller's own. Deriving a
        # route here would reject deployment URLs the released client posted to.
        request_kwargs = execute._get_kwargs("", "", body=body)
        # The generated builder pins a fixed multipart boundary in the header. An
        # uploaded file containing those bytes would break the encoding, so let
        # the transport pick a random boundary instead.
        request_kwargs.get("headers", {}).pop("Content-Type", None)
        method = request_kwargs.pop("method")
        request_kwargs.pop("url")
        # The deployment URL is the caller's, sent back verbatim. Rebuilding it
        # from the spec's path template drops any prefix the deployment is
        # served under, which no route template can express.
        url = self.api_url

        try:
            if params["timeout"] <= 0:
                # Zero and below only queue the execution, so a 5xx means
                # queuing failed and retrying cannot duplicate work. ``-1`` is
                # the API's own default for this, so it has to take this branch
                # too.
                response = self._request_with_retry(method, url, **request_kwargs)
            else:
                # The request runs the execution, so a 5xx may mean it ran and
                # the response was lost: a retry would execute it twice.
                response = self._send(method, url, **request_kwargs)
        finally:
            for handle in handles:
                handle.close()
        self.logger.debug(response.status_code)
        self.logger.debug(response.text)
        # The returned object is wrapped in a "message" key.
        # Let's simplify the response.
        obj_to_return = {}

        response_data = self._read_body(response)
        if response_data is None:
            self.logger.error(
                "Failed to decode JSON response. Raw response: %s",
                response.text,
                exc_info=True,
            )
            obj_to_return = {
                "status_code": response.status_code,
                "pending": False,
                "execution_status": "",
                "error": "Invalid JSON response from API",
                "extraction_result": "",
            }
            return obj_to_return
        # An error body carries no success envelope, and the shapes the API
        # answers errors with put a string or a list where this reads a mapping.
        response_message = (
            response_data.get("message") if isinstance(response_data, dict) else None
        )
        if not isinstance(response_message, dict):
            response_message = {}

        # If the execution status is pending, extract the execution ID from
        # the response and return it in the response.
        # Later, users can use the execution ID to check the status of the execution.
        # The returned object is wrapped in a "message" key.
        # Let's simplify the response.
        # Construct response object
        execution_status = response_message.get("execution_status", "")
        error_message = response_message.get("error", "")
        extraction_result = response_message.get("result", "")
        status_api_endpoint = response_message.get("status_api")
        if (
            not error_message
            and not response_message
            and not 200 <= response.status_code < 300
        ):
            # Only a refused request needs this. A body carrying the endpoint's
            # own envelope has already been read for its reason above, and a
            # non-2xx that still carries one is reporting an execution state
            # rather than refusing the request.
            error_message = _error_text(response_data, response)

        obj_to_return = {
            "status_code": response.status_code,
            "pending": False,
            "execution_status": execution_status,
            "error": error_message,
            "extraction_result": extraction_result,
        }

        # Check if the status is pending or if it's successful but lacks a result.
        # The POST endpoint returns 200 for successful queuing (including
        # PENDING/EXECUTING) and 422 only on setup errors — guard against
        # incorrectly polling after an error response.
        if 200 <= response.status_code < 300:
            if execution_status in self.in_progress_statuses or (
                execution_status == "SUCCESS" and not extraction_result
            ):
                obj_to_return.update(
                    {
                        "status_check_api_endpoint": status_api_endpoint,
                        "pending": True,
                    }
                )

        return obj_to_return

    def check_execution_status(
        self,
        status_check_api_endpoint: str,
        *,
        include_metadata: bool | Unset = UNSET,
        include_metrics: bool | Unset = UNSET,
        include_extracted_text: bool | Unset = UNSET,
    ) -> dict:
        """Checks the status of the execution.

        The keyword arguments are the query parameters the endpoint accepts,
        named as the API names them. One left unset is not sent at all, so the
        server picks its own default; ``include_metadata`` falls back to the
        value given at construction.

        Args:
            status_check_api_endpoint (str):
                The API endpoint to check the status of the execution.
            include_metadata (bool): Include metadata in the result.
            include_metrics (bool): Include metrics in the result.
            include_extracted_text (bool): Include the extracted text.

        Returns:
            dict: The response from the API.
        """

        self.logger.debug(
            "Checking execution status via endpoint: " + status_check_api_endpoint
        )
        requested = {
            "include_metadata": include_metadata,
            "include_metrics": include_metrics,
            "include_extracted_text": include_extracted_text,
        }
        requested = {k: v for k, v in requested.items() if not isinstance(v, Unset)}
        params = {"include_metadata": self.include_metadata, **requested}

        # Placeholders: the generated builder only spends these on the URL, and
        # ``_status_url`` derives its own. Requiring a route here would refuse to
        # poll deployment URLs the released client polled, after the execution
        # behind them has already been submitted.
        request_kwargs = status._get_kwargs(
            "",
            "",
            execution_id=_query_value(status_check_api_endpoint, "execution_id"),
            **params,
        )
        # The generated builder writes every declared query parameter, including
        # ones this client has never sent. Keep only what was asked for.
        send_only = _STATUS_SEND_ONLY | requested.keys()
        # Booleans are spelled the way urlencoding a Python bool spells them,
        # which is what the released client sent. The service reads either, but
        # traffic diffed against the previous release should show no change.
        request_kwargs["params"] = {
            **_forwarded_query(status_check_api_endpoint),
            **{
                k: str(v) if isinstance(v, bool) else v
                for k, v in request_kwargs["params"].items()
                if k in send_only
            },
        }
        request_kwargs.pop("url")
        response = self._request_with_retry(
            request_kwargs.pop("method"),
            self._status_url(status_check_api_endpoint),
            **request_kwargs,
        )
        self.logger.debug(response.status_code)
        self.logger.debug(response.text)

        obj_to_return = {}

        response_data = self._read_body(response)
        if response_data is None:
            self.logger.error(
                "Failed to decode JSON response. Raw response: %s",
                response.text,
                exc_info=True,
            )
            obj_to_return = {
                "status_code": response.status_code,
                "pending": False,
                "execution_status": "",
                "error": "Invalid JSON response from API",
                "extraction_result": "",
            }
            return obj_to_return

        # Construct response object
        body = response_data if isinstance(response_data, dict) else {}
        execution_status = body.get("status", "")
        error_message = body.get("error", "")
        extraction_result = body.get("message", "")
        if not error_message and not 200 <= response.status_code < 300:
            if "status" in body:
                # The endpoint's own envelope. A non-2xx here reports an
                # execution state, not a refused request, and the only reason it
                # carries is a message that is text where a result would be a
                # list. Left under both keys a caller reads the error back as an
                # extraction.
                if isinstance(extraction_result, str) and extraction_result:
                    error_message, extraction_result = extraction_result, ""
            else:
                # A refused request answers in another shape entirely, and the
                # reason lives outside the fields read above. Without this a
                # failed poll is indistinguishable from a finished-and-empty one.
                error_message = _error_text(response_data, response)

        obj_to_return = {
            "status_code": response.status_code,
            "pending": False,
            "execution_status": execution_status,
            "error": error_message,
            "extraction_result": extraction_result,
        }

        # If the execution status is pending, extract the execution ID from the response
        # and return it in the response.
        # Later, users can use the execution ID to check the status of the execution.
        if obj_to_return["execution_status"] in self.in_progress_statuses:
            obj_to_return["pending"] = True
        elif self._is_retryable_status(response.status_code):
            obj_to_return["pending"] = True
            self.logger.warning(
                "Status check returned %d after retries; "
                "marking as pending to continue polling.",
                response.status_code,
            )

        return obj_to_return


class PlatformKeyClient(_HttpxFacade):
    """Read the account a platform API key belongs to, and its deployments.

    Separate from `APIDeploymentsClient` because the credential and the URL
    shape are both different: that class takes a deployment key and derives an
    organisation and API name from a deployment URL, while these operations take
    a platform key and address the account. Folding them together would mean a
    class whose required `api_url` is meaningless for half its methods.

    The transport, retry policy and error translation are the shared ones in
    `_HttpxFacade`, so a caller catching the `requests` exception types or
    relying on retries gets the same behaviour from either client.
    """

    _error_class = PlatformClientError

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        verify: bool = True,
        transport_timeout: float | None = None,
        logging_level: str = "INFO",
        max_retries: int = 4,
        initial_delay: float = 2.0,
        max_delay: float = 60.0,
        backoff_factor: float = 2.0,
        jitter: float = 1.0,
    ) -> None:
        """
        Args:
            base_url (str): Scheme and host of the Unstract deployment, e.g.
                ``https://us-central.unstract.com``. A path is ignored -- these
                operations carry their own, which httpx resolves against the
                origin -- and dropping a non-empty one is logged, because an
                install served under a path prefix is unreachable this way.
            api_key (str | None): Platform API key. Falls back to
                ``$UNSTRACT_PLATFORM_KEY``.
            verify (bool): Verify TLS certificates.
            transport_timeout (float | None): Seconds before a stalled
                connection is given up on. Unset means no bound.
            logging_level (str): Level for this client's logger.
            max_retries (int): Maximum number of retry attempts for failed requests.
            initial_delay (float): Initial delay in seconds before the first retry.
            max_delay (float): Maximum delay in seconds between retries.
            backoff_factor (float): Multiplier applied to delay for each retry.
            jitter (float): Maximum additive jitter in seconds added to each delay.
        """
        # Its own logger: the module one is shared, so levelling it here would
        # re-level a live instance of the sibling client.
        self.logger = logging.getLogger(f"{__name__}.PlatformKeyClient")
        self.logger.setLevel(getattr(logging, logging_level.upper(), logging.INFO))

        if api_key is None:
            self.api_key = os.getenv("UNSTRACT_PLATFORM_KEY", "")
        else:
            self.api_key = api_key
        if not self.api_key.strip():
            raise PlatformClientError(
                "A platform API key is required: pass api_key or set "
                "$UNSTRACT_PLATFORM_KEY."
            )
        self.logger.debug(
            "Platform key set to: " + UnstractUtils.redact_key(self.api_key)
        )

        parsed = urlparse(base_url)
        if not parsed.scheme or not parsed.netloc:
            raise PlatformClientError(
                f"base_url must include a scheme and host, got {base_url!r}."
            )
        if parsed.path.strip("/"):
            self.logger.warning(
                "Ignoring path %r on base_url: these operations carry their own. "
                "An install served under a path prefix is not reachable this way.",
                parsed.path,
            )
        self.base_url = parsed.scheme + "://" + parsed.netloc

        self.verify = verify
        self.transport_timeout = transport_timeout
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter
        self._transport_client: AuthenticatedClient | None = None
        self._transport_lock = threading.Lock()

    def _read_or_raise(
        self, response: httpx.Response, what: str, *, empty_ok: bool = False
    ) -> dict[str, Any]:
        """The JSON object of a 2xx, or an exception naming why it was refused.

        Read directly rather than through the generated model, which is built
        only for the statuses the spec declares and raises on any other body.

        ``empty_ok`` admits a 204, whose contract is to carry NO body: without
        it the bodyless success is read as an unreadable one and the caller is
        told its request failed after the server has already carried it out.
        Gated on the status rather than on the missing body, so a 200 whose
        body did not parse still raises.
        """
        body = self._read_body(response)
        self.logger.debug("%s returned %d", what, response.status_code)
        if not 200 <= response.status_code < 300:
            # The status and the code ride ON the exception as well as in its
            # message: a caller told to branch on `queue_full` rather than
            # retry blind cannot do it by matching the prose.
            error = self._error_class(
                f"{what} failed with {response.status_code}: "
                f"{_error_text(body, response)}"
            )
            error.status_code = response.status_code
            error.code = _error_code(body)
            raise error
        if empty_ok and response.status_code == 204:
            return {}
        if body is None:
            self.logger.error(
                "%s returned %d with a body that could not be read as JSON: %s",
                what,
                response.status_code,
                _error_text(None, response),
            )
            raise self._error_class(
                f"{what} returned {response.status_code} with an unreadable body "
                f"(content-type {response.headers.get('content-type')!r}): "
                f"{_error_text(None, response)}"
            )
        if not isinstance(body, dict):
            raise self._error_class(
                f"{what} returned {response.status_code} with a JSON "
                f"{type(body).__name__} where an object was expected: "
                f"{_error_text(None, response)}"
            )
        return body

    def whoami(self) -> dict[str, Any]:
        """The organisation this key belongs to, and the key's own scope.

        Returns:
            dict: ``organization_id``, ``organization_name``, ``permission``
                and ``key_name``, the shape `WhoAmIResponse` models. Use the
                ``organization_id`` as the ``org_id`` other operations take.
        """
        self.logger.debug("Resolving identity via the whoami operation")
        response = self._request_with_retry(**whoami._get_kwargs())
        return self._read_or_raise(response, "whoami")

    def list_deployments(
        self,
        org_id: str,
        *,
        api_name: str | None = None,
        search: str | None = None,
        ordering: str | None = None,
        page: int | None = None,
        page_size: int | None = None,
        workflow: UUID | str | None = None,
    ) -> dict[str, Any]:
        """The API deployments in one organisation, one page at a time.

        A filter left as ``None`` is not sent. Follow ``next`` rather than
        assuming ``results`` is the whole set.

        Args:
            org_id (str): Organisation to list within. `whoami` resolves this
                from the key.
            api_name (str): Return only the deployment with this exact API name.
            search (str): Free-text filter.
            ordering (str): Field to order by.
            page (int): 1-based page number.
            page_size (int): Rows per page.
            workflow (UUID | str): Return only deployments of this workflow.

        Returns:
            dict: ``count``, ``next``, ``previous`` and ``results``, the shape
                `PaginatedAPIDeploymentSummaryList` models.
        """
        if not org_id.strip():
            raise PlatformClientError(
                "org_id is required; whoami() resolves it from the key."
            )
        self.logger.debug("Listing deployments for organisation: %s", org_id)
        # Omitted rather than passed as None: the builder renders some
        # parameters before it filters None out, sending the string "None".
        filters = {
            "api_name": api_name,
            "search": search,
            "ordering": ordering,
            "page": page,
            "page_size": page_size,
            "workflow": workflow,
        }
        request_kwargs = list_deployments._get_kwargs(
            org_id, **{k: v for k, v in filters.items() if v is not None}
        )
        response = self._request_with_retry(**request_kwargs)
        return self._read_or_raise(response, "list_deployments")


#: The server's error text for a job it failed after it waited past
#: `AGENT_KV_MAX_QUEUE_WAIT_SECONDS`. Matched rather than inferred from the
#: status, because `FAILED` covers every other reason a job can end badly and a
#: caller needs to tell "resubmit later" from "the request was wrong".
#:
#: A STRING MATCH IS FRAGILE, and it is here because the wire carries nothing
#: better: the result's `error` is free text and there is no machine-readable
#: code on a failed job. If the server grows one, read that instead. A reworded
#: message degrades this to the base error, which is the safe direction -- a
#: caller still sees the failure, just without the "retry later" hint.
_QUEUE_TIMEOUT_ERROR = "waited too long for a free concurrency slot"

#: Terminal statuses. A poll loop stops on any of these.
AGENTIC_EXTRACT_TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})


class AgenticExtractClient(_HttpxFacade):
    """Run the Agentic Extraction API: submit documents, poll, read results.

    A subclass of the shared facade rather than a free-standing class, and
    rather than a method on `APIDeploymentsClient`, for the reason that split
    already exists: this API takes an **Agent-KV key**, which is neither a
    deployment key nor a platform key, and it addresses `/api/v1/agentic-extract`
    rather than a deployment URL. Folding it in would give a class whose
    required `api_url` means nothing to half its methods.

    The transport, the retry policy and the translation of httpx failures into
    the `requests` types callers catch are all inherited, so a caller already
    handling those from the sibling clients gets identical behaviour here.

    **Concurrency is the server's business now, not yours.** An organisation has
    a limit on concurrently-extracting jobs; submits past it are accepted and
    QUEUED (`PENDING`), then dispatched as slots free. So a batch does not need
    the caller to chase a full pool.

    A submit 429 carries `errors[0].code`, and the four values need different
    responses -- read it rather than retrying blind:

    * `key_rate_limit_exceeded` -- the per-key request rate (60/minute by
      default). Carries an exact `Retry-After`; the retry policy honours it.
    * `queue_full` -- the organisation is at its waiting-jobs bound. NO
      `Retry-After`: capacity frees as jobs finish, so poll a job you already
      hold instead of resubmitting.
    * `limiter_unavailable` -- a limiter backend is unreachable and the request
      was refused rather than run unmetered. A deployment problem, not yours.
    * `org_` / `platform_concurrency_limit_exceeded` -- a ceiling is full AND
      server-side queueing is disabled. Not sent in a default deployment.

    Status, result and log reads are not rate-limited, so a poll loop is safe.
    """

    _error_class = AgenticExtractError

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        verify: bool = True,
        transport_timeout: float | None = None,
        logging_level: str = "INFO",
        max_retries: int = 4,
        initial_delay: float = 2.0,
        max_delay: float = 60.0,
        backoff_factor: float = 2.0,
        jitter: float = 1.0,
    ) -> None:
        """
        Args:
            base_url (str): Scheme and host of the Unstract deployment, e.g.
                ``https://us-central.unstract.com``. A path is ignored -- these
                operations carry their own, which httpx resolves against the
                origin -- and dropping a non-empty one is logged, because an
                install served under a path prefix is unreachable this way.
            api_key (str | None): Agent-KV API key. Falls back to
                ``$UNSTRACT_AGENT_KV_KEY``.
            verify (bool): Verify TLS certificates.
            transport_timeout (float | None): Seconds before a stalled
                connection is given up on. Unset means no bound. Set one well
                above any ``timeout`` you pass to :meth:`submit`, which makes
                the server hold the request open.
            logging_level (str): Level for this client's logger.
            max_retries (int): Maximum number of retry attempts for failed requests.
            initial_delay (float): Initial delay in seconds before the first retry.
            max_delay (float): Maximum delay in seconds between retries.
            backoff_factor (float): Multiplier applied to delay for each retry.
            jitter (float): Maximum additive jitter in seconds added to each delay.
        """
        # Its own logger, like the sibling clients': the module one is shared,
        # so levelling it here would re-level a live instance of another client.
        self.logger = logging.getLogger(f"{__name__}.AgenticExtractClient")
        self.logger.setLevel(getattr(logging, logging_level.upper(), logging.INFO))

        if api_key is None:
            self.api_key = os.getenv("UNSTRACT_AGENT_KV_KEY", "")
        else:
            self.api_key = api_key
        if not self.api_key.strip():
            raise AgenticExtractError(
                "An Agent-KV API key is required: pass api_key or set "
                "$UNSTRACT_AGENT_KV_KEY."
            )
        self.logger.debug(
            "Agent-KV key set to: " + UnstractUtils.redact_key(self.api_key)
        )

        parsed = urlparse(base_url)
        if not parsed.scheme or not parsed.netloc:
            raise AgenticExtractError(
                f"base_url must include a scheme and host, got {base_url!r}."
            )
        if parsed.path.strip("/"):
            self.logger.warning(
                "Ignoring path %r on base_url: these operations carry their own. "
                "An install served under a path prefix is not reachable this way.",
                parsed.path,
            )
        self.base_url = parsed.scheme + "://" + parsed.netloc

        self.verify = verify
        self.transport_timeout = transport_timeout
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter
        # Required by `_HttpxFacade._transport`, which reads both off `self`.
        self._transport_client: AuthenticatedClient | None = None
        self._transport_lock = threading.Lock()

    # `PlatformKeyClient`'s implementation verbatim, and it is duplicated
    # rather than lifted into `_HttpxFacade` on purpose: `APIDeploymentsClient`
    # has its own `_read_or_raise` with different semantics, so moving this to
    # the base would change that class's behaviour as a side effect of adding
    # this one.
    _read_or_raise = PlatformKeyClient._read_or_raise

    @staticmethod
    def _only_requested(
        request_kwargs: dict[str, Any], requested: dict[str, Any]
    ) -> dict[str, Any]:
        """Drop query params the caller did not ask for.

        The generated builders materialise their own declared defaults into the
        query the same way the body model does -- `_get_kwargs` for result and
        submit emit `include_metadata=True`, `include_metrics=True` and
        `include_extracted_text=False` whether or not they were passed, because
        the spec declares those defaults and the generator renders a declared
        default as a value to send.

        Sending them is harmless TODAY, since they equal what the server would
        apply anyway. It is dropped regardless, for the reason the house rule
        exists: a param the caller never set should not pin a server default
        that may change, and `_EXECUTE_SEND_ONLY` above filters the sibling
        client's query for the same reason.
        """
        params = request_kwargs.get("params")
        if not isinstance(params, dict):
            return request_kwargs
        return {
            **request_kwargs,
            "params": {k: v for k, v in params.items() if k in requested},
        }

    @staticmethod
    def _as_file(document: Any) -> File:
        """One document, as the multipart part the transport wants.

        Accepts a path (`str` or `os.PathLike`), an already-open binary
        file-like, or a `File` the caller built itself. A path is OPENED HERE
        and deliberately not closed: the handle has to outlive this call,
        because the transport reads it while sending. Python closes it when the
        request is done with it and the object is collected; a caller who wants
        determinism opens the file themselves and keeps the handle.
        """
        if isinstance(document, File):
            return document
        if hasattr(document, "read"):
            name = ntpath.basename(str(getattr(document, "name", "") or "document"))
            return File(payload=document, file_name=name)
        path = os.fspath(document)
        # `ntpath.basename` rather than `os.path.basename`, matching
        # `APIDeploymentsClient`: it strips a Windows separator on POSIX too,
        # so a caller on Windows does not send `C:\docs\a.pdf` as the name.
        return File(payload=open(path, "rb"), file_name=ntpath.basename(path))

    def submit(
        self,
        extractors: list[str] | str,
        *,
        files: Any = None,
        presigned_urls: list[str] | None = None,
        custom_data: Any = None,
        extraction_priority: str | None = None,
        hitl_queue_name: str | None = None,
        hitl_packet_id: str | None = None,
        hitl_rules: Any = None,
        page_start: int | None = None,
        page_end: int | None = None,
        tags: list[str] | None = None,
        timeout: int | None = None,
        webhook_url: str | None = None,
        include_metadata: bool | None = None,
        include_metrics: bool | None = None,
        include_extracted_text: bool | None = None,
    ) -> dict[str, Any]:
        """Submit one or more documents for extraction.

        Args:
            extractors (list[str] | str): Which extractors to run, e.g.
                ``["kv"]``. A list is JSON-encoded for you; a string is sent
                as-is, so pass JSON if you pass a string.
            files: The documents. One path, file-like or ``File``, or a list of
                up to 32 of them. Combines with ``presigned_urls`` against the
                same cap.
            presigned_urls (list[str] | None): HTTPS presigned URLs the server
                fetches the documents from, instead of uploading them.
            custom_data: A JSON object echoed back on the result and shown to a
                reviewer. JSON-encoded for you.
            extraction_priority (str | None): ``"text"`` or ``"image"``. Left
                unset, nothing is sent and the server's own default (``text``)
                stands -- so a later change to that default reaches callers of
                this client instead of being pinned here.
            hitl_queue_name (str | None): Push the completed extraction to this
                human-review queue.
            hitl_packet_id (str | None): Put it in this review PACKET instead.
                Takes precedence over the queue and over any rules, so a packet
                push is unconditional -- and sending ``hitl_rules`` alongside it
                is a 400.
            hitl_rules: Which completed jobs to push. JSON-encoded for you.
            page_start (int | None): First page to read, 1-based.
            page_end (int | None): Last page to read.
            tags (list[str] | None): Your own labels, echoed back.
            timeout (int | None): Seconds to hold the request open waiting for
                the result. ``0`` or unset returns a handle immediately. Keep
                ``transport_timeout`` above this.
            webhook_url (str | None): Called when the job finishes, instead of
                polling.
            include_metadata (bool | None): Keep the per-key audit trail in the
                response. Defaults to true server-side.
            include_metrics (bool | None): Keep the token and page figures.
                Defaults to true server-side.
            include_extracted_text (bool | None): Include the document's OCR
                text. Defaults to false server-side -- it is the largest field
                a result can carry.

        Returns:
            dict: For one document, the job handle (``job_id``, ``status``).
                For several, a batch handle (``batch_id`` and a ``jobs`` list,
                one entry per document). With a ``timeout`` that the job
                finished inside, the result itself.

        Raises:
            AgenticExtractError: Any non-2xx, with the server's own message.
        """
        documents = [] if files is None else files
        if not isinstance(documents, (list, tuple)):
            documents = [documents]

        # ONE `file` part for a single document, `files` for several. Both are
        # accepted by the server and either would work, but a single-document
        # submit returns a bare job handle while a `files` submit returns a
        # BATCH handle -- so routing a one-document call through `files` would
        # change this method's documented return shape for the commonest case.
        #
        # NOT when `presigned_urls` are also sent: the server refuses `file`
        # "combines with nothing", so one upload alongside a URL is a 400 at
        # the door. That request IS a batch -- it carries two documents -- so
        # `files` is both what the server accepts and the shape it answers in.
        body_files: dict[str, Any] = {}
        if len(documents) == 1 and not presigned_urls:
            body_files["file"] = self._as_file(documents[0])
        elif documents:
            body_files["files"] = [self._as_file(d) for d in documents]

        # EVERY optional field is passed as UNSET unless the caller set one,
        # and that is load-bearing rather than tidiness. The generated model
        # materialises the spec's declared DEFAULTS into real multipart parts:
        # `hitl_queue_name=""`, `hitl_packet_id=""`, `page_start=1` and
        # `timeout=0` all go out on a bare `AgenticExtractSubmit(extractors=…)`.
        # The server declares both HITL fields `allow_blank=False`, so an empty
        # one is a 400 -- a submit built from the model's own defaults fails
        # every time.
        #
        # UNSET must be passed EXPLICITLY. Leaving the keyword out selects the
        # attrs default, which IS the materialised value, so "omit what the
        # caller did not set" is not enough on its own.
        body: dict[str, Any] = {
            name: UNSET
            for name in (
                "custom_data",
                # `default: "text"` in the spec, so it materialises into a real
                # multipart part like the four below rather than staying absent.
                "extraction_priority",
                "hitl_packet_id",
                "hitl_queue_name",
                "hitl_rules",
                "page_end",
                "page_start",
                "presigned_urls",
                "tags",
                "timeout",
                "webhook_url",
            )
        }
        body |= {
            # A list is the ergonomic form and the wire wants a JSON string.
            # `str(["kv"])` would send `['kv']`, which is not JSON.
            "extractors": extractors
            if isinstance(extractors, str)
            else json.dumps(extractors),
            **body_files,
        }
        # JSON-ENCODED HERE, not by the model. `to_multipart` sends these
        # through `str()`, so a dict goes out as its Python repr --
        # `{'a': 1}`, single quotes and all -- which the server cannot parse as
        # JSON. The spec types them as free-form, so the generator has nothing
        # better to do; this is the facade's job.
        for name, value in (("custom_data", custom_data), ("hitl_rules", hitl_rules)):
            if value is not None:
                body[name] = value if isinstance(value, str) else json.dumps(value)
        for name, value in (
            ("extraction_priority", extraction_priority),
            ("hitl_queue_name", hitl_queue_name),
            ("hitl_packet_id", hitl_packet_id),
            ("page_start", page_start),
            ("page_end", page_end),
            ("presigned_urls", presigned_urls),
            ("tags", tags),
            ("timeout", timeout),
            ("webhook_url", webhook_url),
        ):
            if value is not None:
                body[name] = value

        shape = {
            k: v
            for k, v in (
                ("include_metadata", include_metadata),
                ("include_metrics", include_metrics),
                ("include_extracted_text", include_extracted_text),
            )
            if v is not None
        }
        self.logger.debug(
            "Submitting %d document(s) and %d presigned URL(s)",
            len(documents),
            len(presigned_urls or []),
        )
        kwargs = self._only_requested(
            agentic_extract_submit._get_kwargs(
                body=AgenticExtractSubmit(**body), **shape
            ),
            shape,
        )
        # The generated builder pins `boundary=+++`. A document containing
        # those delimiter bytes would split into extra parts or truncate, so
        # let the transport pick a random boundary -- `structure_file` drops
        # the header for the same reason.
        kwargs.get("headers", {}).pop("Content-Type", None)
        # `structure_file`'s rule, for the same reason: a `timeout` above zero
        # holds the request open while the extraction RUNS, so a 5xx may mean
        # it ran and the response was lost, and a retry pays for every document
        # a second time. Without a timeout the request only enqueues, so a 5xx
        # means the enqueue failed and retrying cannot duplicate anything.
        #
        # A 429 is retried EITHER WAY: it is the server saying it refused the
        # request, so there is no extraction to pay for twice.
        return self._read_or_raise(
            self._request_with_retry(refusals_only=(timeout or 0) > 0, **kwargs),
            "agentic_extract_submit",
        )

    def status(self, job_id: UUID | str) -> dict[str, Any]:
        """One job's current status, progress and timings.

        Args:
            job_id (UUID | str): The job.

        Returns:
            dict: ``status`` plus whatever the job has reached so far.
        """
        kwargs = agentic_extract_status._get_kwargs(_as_uuid(job_id, "job_id"))
        return self._read_or_raise(
            self._request_with_retry(**kwargs), "agentic_extract_status"
        )

    def batch_status(self, batch_id: UUID | str) -> dict[str, Any]:
        """Every job in one batch, in one request.

        Args:
            batch_id (UUID | str): The ``batch_id`` a multi-document
                :meth:`submit` returned.

        Returns:
            dict: ``batch_id`` and a ``jobs`` list, one entry per document.
        """
        kwargs = agentic_extract_batch_status._get_kwargs(
            _as_uuid(batch_id, "batch_id")
        )
        return self._read_or_raise(
            self._request_with_retry(**kwargs), "agentic_extract_batch_status"
        )

    def result(
        self,
        job_id: UUID | str,
        *,
        include_metadata: bool | None = None,
        include_metrics: bool | None = None,
        include_extracted_text: bool | None = None,
    ) -> dict[str, Any]:
        """A finished job's extraction.

        The flags shape the RESPONSE, not the job, so the same job can be read
        twice at two shapes and nothing about it changes.

        Args:
            job_id (UUID | str): The job.
            include_metadata (bool | None): Keep the per-key audit trail.
                Defaults to true server-side.
            include_metrics (bool | None): Keep the token and page figures.
                Defaults to true server-side.
            include_extracted_text (bool | None): Include the document's OCR
                text. Defaults to false server-side.

        Returns:
            dict: The extraction, as ``extractors.<name>``.
        """
        shape = {
            k: v
            for k, v in (
                ("include_metadata", include_metadata),
                ("include_metrics", include_metrics),
                ("include_extracted_text", include_extracted_text),
            )
            if v is not None
        }
        kwargs = self._only_requested(
            agentic_extract_result._get_kwargs(_as_uuid(job_id, "job_id"), **shape),
            shape,
        )
        return self._read_or_raise(
            self._request_with_retry(**kwargs), "agentic_extract_result"
        )

    def logs(
        self,
        job_id: UUID | str,
        *,
        after: int | None = None,
        level: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """A job's log lines.

        Args:
            job_id (UUID | str): The job.
            after (int | None): Return lines after this sequence number, so a
                follower does not re-read what it has.
            level (str | None): Minimum level, e.g. ``"WARNING"``.
            limit (int | None): Most lines to return.

        Returns:
            dict: ``lines``, and the cursor to pass as ``after`` next time.
        """
        params = {
            k: v
            for k, v in (("after", after), ("level", level), ("limit", limit))
            if v is not None
        }
        kwargs = agentic_extract_logs._get_kwargs(_as_uuid(job_id, "job_id"), **params)
        return self._read_or_raise(
            self._request_with_retry(**kwargs), "agentic_extract_logs"
        )

    def cancel(self, job_id: UUID | str) -> dict[str, Any]:
        """Ask for a job to stop.

        Args:
            job_id (UUID | str): The job.

        Returns:
            dict: The job's status after the request.
        """
        kwargs = agentic_extract_cancel._get_kwargs(_as_uuid(job_id, "job_id"))
        return self._read_or_raise(
            self._request_with_retry(**kwargs), "agentic_extract_cancel"
        )

    def delete(self, job_id: UUID | str) -> dict[str, Any]:
        """Delete a finished job and its stored files.

        Args:
            job_id (UUID | str): The job.

        Returns:
            dict: Empty. The server answers 204 with no body; returning a dict
                keeps this method's shape with the others, and an empty one is
                the honest reading of a bodyless acknowledgement. The job row
                survives, so its status endpoint keeps answering.
        """
        kwargs = agentic_extract_delete._get_kwargs(_as_uuid(job_id, "job_id"))
        return self._read_or_raise(
            self._request_with_retry(**kwargs),
            "agentic_extract_delete",
            empty_ok=True,
        )

    def wait_for(
        self,
        job_id: UUID | str,
        *,
        poll_interval: float = 2.0,
        max_wait: float | None = None,
    ) -> dict[str, Any]:
        """Poll one job until it reaches a terminal status, then return it.

        Status reads are not rate-limited, so this loop is safe to run per job
        and in parallel across a batch. It does NOT fetch the result -- call
        :meth:`result` for that, with the shaping flags you want, which keeps
        this method's cost independent of the result's size.

        Args:
            job_id (UUID | str): The job.
            poll_interval (float): Seconds between status reads.
            max_wait (float | None): Give up after this long. Unset waits
                indefinitely, which is reasonable because the server bounds a
                job's own life (its queue wait and its execution timeout).

                CHECKED BETWEEN READS, not during one. A status read that
                stalls is bounded by ``transport_timeout`` (and by the retry
                policy above it), which defaults to no limit -- so with that
                unset the true bound is ``max_wait`` plus however long one read
                takes, not ``max_wait``. Set ``transport_timeout`` on the
                client if the overall wait has to be hard-bounded.

        Returns:
            dict: The final status document.

        Raises:
            AgenticExtractQueueTimeout: The job was failed because it waited
                past the server's queue bound. Nothing was wrong with the
                request; resubmit when the organisation is quieter.
            AgenticExtractError: ``max_wait`` elapsed, or a read was refused.
        """
        deadline = None if max_wait is None else time.monotonic() + max_wait
        while True:
            document = self.status(job_id)
            state = str(document.get("status") or "").upper()
            if state in AGENTIC_EXTRACT_TERMINAL_STATUSES:
                if _QUEUE_TIMEOUT_ERROR in str(document.get("error") or "").lower():
                    raise AgenticExtractQueueTimeout(
                        f"job {job_id} was failed after waiting for a free "
                        f"concurrency slot: {document.get('error')}"
                    )
                return document
            if deadline is not None and time.monotonic() >= deadline:
                # The JOB is still running -- only the wait ended. Said that
                # way because a caller who reads this as "the job failed" will
                # abandon work that is still being paid for and will finish.
                raise AgenticExtractError(
                    f"job {job_id} was still {state or 'unknown'} after "
                    f"{max_wait}s; it is still running -- poll it again or use "
                    f"a webhook_url"
                )
            # Clamped to what is left, so the last sleep does not overshoot the
            # deadline by a whole interval.
            remaining = poll_interval
            if deadline is not None:
                remaining = min(poll_interval, max(0.0, deadline - time.monotonic()))
            time.sleep(remaining)

    def bounded_submit(
        self,
        batches: list[dict[str, Any]],
        *,
        slots: int = 4,
    ) -> list[dict[str, Any]]:
        """Submit many requests through a bounded pool, in order.

        **This bounds SIMULTANEOUS submits, not the extraction concurrency and
        not the request rate.** The server queues jobs past an organisation's
        concurrency limit and dispatches them as slots free, so nothing here
        needs to chase a full pool. What `slots` does is keep a large batch
        from opening a connection per document; it REDUCES the request rate
        without capping it, so fast replies can still cross the per-key limit
        (60/minute by default) that submits count against. Catch that case
        rather than assuming it away -- `key_rate_limit_exceeded` carries an
        exact `Retry-After` and the retry policy honours it. Status, result and
        log reads are not rate-limited, so poll freely afterwards.

        **`slots` does not bound the QUEUE, and a long run can still be
        refused.** An organisation also has a bound on how many jobs may be
        waiting at once; past it a submit is refused with `queue_full` and no
        `Retry-After`, because capacity frees as jobs finish rather than after
        a fixed interval. Those come back as `{"error": ...}` entries like any
        other refusal, so check for them and drain before submitting more
        rather than reading a full return list as full acceptance. A 429 here
        is NOT always the request rate: the class docstring lists every code a
        submit 429 carries and what each one asks you to do, and the refusal's
        own `code` is on the exception this caught.

        Prefer ONE multi-document :meth:`submit` where you can: 32 documents in
        a single request is one submit against that limit, not 32. This is for
        more documents than that, or for submits whose arguments differ.

        Args:
            batches (list[dict]): One kwargs dict per :meth:`submit` call.
            slots (int): Submits in flight at once.

        Returns:
            list[dict]: One entry per input, in the SAME ORDER, each either the
                submit's response or ``{"error": "..."}`` for one that was
                refused. Malformed argument dictionaries are also returned as
                per-item errors, so one malformed item does not discard
                accepted submits. Transport failures and unexpected internal
                errors still propagate.
        """
        if slots < 1:
            raise AgenticExtractError(f"slots must be at least 1, got {slots}")

        from concurrent.futures import ThreadPoolExecutor
        from inspect import signature

        submit_signature = signature(self.submit)

        def _one(kwargs: dict[str, Any]) -> dict[str, Any]:
            # Bind before calling so argument mistakes are per-item errors,
            # without swallowing TypeErrors raised inside submit itself.
            try:
                submit_signature.bind(**kwargs)
            except TypeError as exc:
                self.logger.warning(
                    "a submit in the pool has invalid arguments: %s", exc
                )
                return {"error": str(exc)}

            try:
                return self.submit(**kwargs)
            except UnstractError as exc:
                # Caught per item, so one bad request does not discard the
                # accepted ones. The transport's own exceptions (the `requests`
                # types) are deliberately NOT caught: those are the caller's
                # network, not one item's problem, and swallowing them would
                # turn an unreachable host into 200 identical error dicts.
                self.logger.warning("a submit in the pool was refused: %s", exc)
                return {"error": str(exc)}
            except OSError as exc:
                # A path this item cannot open -- a typo, a directory, no read
                # permission. `submit` opens it, so the error escapes BEFORE
                # any request, and left uncaught it propagates out of
                # `pool.map` and discards every entry: the accepted submits
                # that already ran and are already billed included, with no
                # job ids for the caller to poll or cancel. One item's
                # unreadable file is per-item, exactly like a 400.
                #
                # `requests`'s own exceptions subclass `OSError`, so the rule
                # above would be reversed by a bare `except OSError`. Re-raised
                # here to keep it: an unreachable host is still the caller's.
                if isinstance(exc, RequestException):
                    raise
                self.logger.warning("a submit in the pool could not be read: %s", exc)
                return {"error": str(exc)}

        self.logger.debug(
            "Submitting %d request(s) through %d slot(s)", len(batches), slots
        )
        # `map` rather than `as_completed`: the results are returned in input
        # order, because a caller with 200 submits has no other way to pair a
        # response with the document it came from.
        with ThreadPoolExecutor(max_workers=slots) as pool:
            return list(pool.map(_one, batches))
