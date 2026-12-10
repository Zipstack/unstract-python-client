"""Parity tests against the last released client.

The transport underneath ``APIDeploymentsClient`` changed; its published
behaviour must not. These tests pin the seams where that could silently break:
the constructor and method signatures, what goes out on the wire, which
exceptions come back out, and the exact dict each method returns — the last one
by running the released client side by side over the same responses.

This suite exists for the transport migration, not forever: once the released
client it compares against is old enough that no caller is upgrading from it,
it should be dropped or re-baselined deliberately (``tools/refresh_baseline.sh``)
rather than edited case by case until it passes.

Differences from the baseline that are accepted rather than fixed are asserted
here explicitly, each in the test that would otherwise be blind to it — the
``User-Agent``, the per-part ``Content-Type`` on form fields, the error text now
reported for non-2xx bodies the baseline dropped, the retry boundary moving from
a timeout of exactly zero to at or below zero, and the exception class a
malformed deployment URL raises.
"""

import ast
import hashlib
import importlib.util
import inspect
import io
import json
import logging
import os
import re
import socket
import threading
import tomllib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import attrs
import httpx
import pytest
import requests
from requests.exceptions import (
    ConnectionError,
    ConnectTimeout,
    ContentDecodingError,
    InvalidHeader,
    MissingSchema,
    ProxyError,
    ReadTimeout,
    RequestException,
    Timeout,
    TooManyRedirects,
)

from unstract import api_deployments
from unstract.api_deployments import (
    PaginatedAPIDeploymentSummaryList,
    WhoAmIResponse,
)
from unstract.api_deployments._sdk_docstudio import AuthenticatedClient
from unstract.api_deployments._sdk_docstudio.models import ExecuteRequest
from unstract.api_deployments._sdk_docstudio.types import UNSET
from unstract.api_deployments.client import (
    _EXECUTE_SEND_ONLY,
    _STATUS_SEND_ONLY,
    APIDeploymentError,
    APIDeploymentsClient,
    APIDeploymentsClientException,
    PlatformClientError,
    PlatformKeyClient,
    UnstractError,
)

BASELINE_VERSION = "1.5.3"
BASELINE_PATH = Path(__file__).parent / "baseline" / "client_1_5_3.py"
BASELINE_SHA256 = "45201bb0de000e8f3a0e65f40cb0b08fec389514f7a17c8bb3410a3dc59229df"
SPEC_PATH = Path(__file__).parents[1] / "specs" / "docstudio-oss.json"
#: The one place the vendored spec's provenance is recorded.
GENERATOR_PATH = Path(__file__).parents[1] / "tools" / "gen_sdk.sh"

API_URL = "https://api.example.com/deployment/api/testorg/testapi/"
STATUS_ENDPOINT = "/deployment/api/testorg/testapi/?execution_id=exec-123"

#: Operations the facade wraps. The spec declares exactly these, and a new one
#: has to be added here deliberately rather than arriving unnoticed.
WRAPPED_OPERATIONS = frozenset({"execute", "status"})

#: The platform-key operations, kept apart from the set above rather than merged
#: into it. They take a different credential, reach a different facade class,
#: and declare a different error family -- `whoami` declares no `ErrorResponse`
#: at all, so the "both families are in play" assertion below is false for them
#: by construction. `_declared_responses` also cannot read them: their 500
#: carries no body, and it indexes `content` unconditionally.
PLATFORM_OPERATIONS = frozenset({"whoami", "list_deployments"})

#: The Agent-KV-key operations, a third credential and a third facade class
#: (`AgenticExtractClient`). Kept apart from the two sets above for the reason
#: they are kept apart from each other: the credential, the facade and the
#: declared error family all differ. These declare no `message`-carrying error
#: at all, and their 500 is their own body rather than the project-wide handler's.
AGENTIC_OPERATIONS = frozenset(
    {
        "agentic_extract_submit",
        "agentic_extract_status",
        "agentic_extract_delete",
        "agentic_extract_batch_status",
        "agentic_extract_result",
        "agentic_extract_logs",
        "agentic_extract_cancel",
    }
)

#: Every accepted divergence from the baseline, named as the module docstring
#: names it. A divergence pinned by a test but missing from that list is only
#: findable by reading all of them.
ACCEPTED_DIVERGENCES = (
    "User-Agent",
    "Content-Type",
    "error text",
    "retry boundary",
    "exception class",
)


def test_the_accepted_divergences_are_all_listed_up_front():
    """Each one is asserted in the test that would otherwise be blind to it, but
    that only makes it deliberate — the list is what makes it findable."""
    for phrase in ACCEPTED_DIVERGENCES:
        assert phrase in (__doc__ or ""), phrase


def _load_baseline():
    """Import the vendored released client under its own module name."""
    spec = importlib.util.spec_from_file_location("baseline_client", BASELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = _load_baseline()


@pytest.fixture
def sample_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"hello")
    return str(path)


def _client(**kwargs):
    kwargs.setdefault("api_url", API_URL)
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("logging_level", "ERROR")
    kwargs.setdefault("max_retries", 0)
    return APIDeploymentsClient(**kwargs)


def _baseline_client(**kwargs):
    kwargs.setdefault("api_url", API_URL)
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("logging_level", "ERROR")
    kwargs.setdefault("max_retries", 0)
    return baseline.APIDeploymentsClient(**kwargs)


def _httpx_response(status_code=200, json_data=None, text=None):
    if text is not None:
        return httpx.Response(status_code, text=text)
    return httpx.Response(status_code, json=json_data)


def _requests_response(status_code=200, json_data=None, text=None):
    response = MagicMock()
    response.status_code = status_code
    if text is not None:
        response.text = text
        response.json.side_effect = requests.exceptions.JSONDecodeError(
            "no json", text, 0
        )
    else:
        response.text = json.dumps(json_data)
        response.json.return_value = json_data
    response.headers = {}
    return response


# --------------------------------------------------------------------------
# Transport error translation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (httpx.ConnectTimeout("connect timed out"), ConnectTimeout),
        (httpx.ReadTimeout("read timed out"), ReadTimeout),
        # Neither had a Timeout equivalent: a send that failed and a pool that
        # could not hand out a connection both surfaced as ConnectionError.
        (httpx.WriteTimeout("write timed out"), ConnectionError),
        (httpx.PoolTimeout("pool timed out"), ConnectionError),
        (httpx.ConnectError("refused"), ConnectionError),
        (httpx.ReadError("reset"), ConnectionError),
        (httpx.WriteError("broken pipe"), ConnectionError),
        (httpx.ProtocolError("bad framing"), ConnectionError),
        (httpx.ProxyError("proxy exploded"), ProxyError),
        (httpx.UnsupportedProtocol("no scheme"), MissingSchema),
        (httpx.TooManyRedirects("looping"), TooManyRedirects),
        (httpx.DecodingError("bad gzip"), ContentDecodingError),
        # A request that cannot be written as composed -- an api_key carrying a
        # newline is the everyday cause -- is a client-side fault, not the
        # server-side framing failure its parent ProtocolError stands for.
        (httpx.LocalProtocolError("illegal header value"), InvalidHeader),
    ],
)
def test_transport_errors_are_translated(raised, expected):
    """Callers catch the ``requests`` classes; httpx's are not subclasses.

    ``ConnectTimeout`` is the case that makes ordering load-bearing, and it is
    also both a ``ConnectionError`` and a ``Timeout`` — the plain ``Timeout``
    that httpx's hierarchy implies would stop matching half the callers. The
    exact class matters too: a caller catching ``ReadTimeout`` sees nothing if
    a broader ``Timeout`` is raised in its place.
    """
    client = _client()
    with patch.object(
        client._transport.get_httpx_client(), "request", side_effect=raised
    ):
        with pytest.raises(expected) as caught:
            client._send("get", "/anything")
    assert type(caught.value) is expected


@pytest.mark.parametrize(
    ("api_url", "expected"),
    [
        ("::::", MissingSchema),
        ("/deployment/api/testorg/testapi/", MissingSchema),
        # Parity: the released client raised this one too.
        ("http://[bad", ValueError),
    ],
)
def test_a_malformed_deployment_url_raises_the_class_this_client_chose(
    api_url, expected
):
    """A deliberate divergence, pinned here so it stays deliberate.

    The released client answered the first two with ``InvalidSchema``. Both
    reach the transport here and come back as ``MissingSchema``, which names
    what is actually wrong -- a different class, but the same
    ``RequestException`` a caller wrapping construction already catches.
    """
    with pytest.raises(expected) as caught:
        client = _client(api_url=api_url)
        client.check_execution_status(STATUS_ENDPOINT)
    # MissingSchema is itself a ValueError, so the parity row can only tell the
    # two apart by the exact class.
    assert type(caught.value) is expected


def _httpx_request_errors():
    """Every httpx request failure, discovered rather than listed.

    A hand-written list is exactly as complete as it was the day it was
    written; this one grows when httpx does.
    """
    found, stack = [], [httpx.RequestError]
    while stack:
        cls = stack.pop()
        found.append(cls)
        stack.extend(cls.__subclasses__())
    return sorted(found, key=lambda cls: cls.__name__)


@pytest.mark.parametrize("cls", _httpx_request_errors(), ids=lambda cls: cls.__name__)
def test_no_httpx_failure_escapes_untranslated(cls):
    """An httpx class reaching a caller is a class no caller catches."""
    client = _client()
    with patch.object(
        client._transport.get_httpx_client(), "request", side_effect=cls("boom")
    ):
        with pytest.raises(RequestException):
            client._send("get", "/anything")


@pytest.mark.parametrize(
    ("raised", "retried"),
    [
        (httpx.PoolTimeout("pool timed out"), True),
        (httpx.ProxyError("proxy exploded"), True),
        # Retrying these cannot start working: the URL stays malformed, the
        # redirect chain stays a loop, the body stays undecodable, the header
        # stays illegal.
        (httpx.UnsupportedProtocol("no scheme"), False),
        (httpx.TooManyRedirects("looping"), False),
        (httpx.DecodingError("bad gzip"), False),
        (httpx.LocalProtocolError("illegal header value"), False),
    ],
)
def test_translation_decides_what_gets_retried(raised, retried):
    client = _client(max_retries=2, initial_delay=0, max_delay=0, jitter=0)
    with patch.object(
        client._transport.get_httpx_client(), "request", side_effect=raised
    ) as request:
        with pytest.raises(RequestException):
            client._request_with_retry("get", "/anything")
    assert (request.call_count > 1) is retried


def test_a_connect_timeout_is_still_a_connection_error():
    client = _client()
    with patch.object(
        client._transport.get_httpx_client(),
        "request",
        side_effect=httpx.ConnectTimeout("connect timed out"),
    ):
        with pytest.raises(ConnectionError):
            client._send("get", "/anything")
    with patch.object(
        client._transport.get_httpx_client(),
        "request",
        side_effect=httpx.ConnectTimeout("connect timed out"),
    ):
        with pytest.raises(Timeout):
            client._send("get", "/anything")


def test_translated_errors_keep_the_original_cause():
    client = _client()
    original = httpx.ConnectError("refused")
    with patch.object(
        client._transport.get_httpx_client(), "request", side_effect=original
    ):
        with pytest.raises(ConnectionError) as excinfo:
            client._send("get", "/anything")
    assert excinfo.value.__cause__ is original


def test_structure_file_raises_translated_error(sample_file):
    client = _client()
    with patch.object(
        client._transport.get_httpx_client(),
        "request",
        side_effect=httpx.ConnectError("refused"),
    ):
        with pytest.raises(ConnectionError):
            client.structure_file([sample_file])


def test_check_execution_status_raises_translated_error():
    client = _client()
    with patch.object(
        client._transport.get_httpx_client(),
        "request",
        side_effect=httpx.ReadTimeout("read timed out"),
    ):
        with pytest.raises(Timeout):
            client.check_execution_status(STATUS_ENDPOINT)


def test_translation_happens_inside_the_retried_call(sample_file):
    """Retry counts the transport failures, which requires translation first.

    ``_request_with_retry`` retries on the ``requests`` exception types. If the
    httpx exception escaped the retried callable untranslated it would never
    match, and transport-error retry would quietly stop working.
    """
    client = _client(api_timeout=0, max_retries=2, initial_delay=0.001, max_delay=0.002)
    with patch.object(
        client._transport.get_httpx_client(),
        "request",
        side_effect=httpx.ConnectError("refused"),
    ) as mock_request:
        with pytest.raises(ConnectionError):
            client.structure_file([sample_file])
    assert mock_request.call_count == 3


# --------------------------------------------------------------------------
# api_timeout is an execution mode, never a transport timeout
# --------------------------------------------------------------------------


@pytest.mark.parametrize("api_timeout", [-1, 0, 1, 300])
def test_api_timeout_never_configures_the_transport(api_timeout):
    """``api_timeout`` selects a backend execution mode.

    ``-1``/``0`` mean async;
    handing either to the transport fails inside the connection layer.
    """
    client = _client(api_timeout=api_timeout)
    assert client._transport.get_httpx_client().timeout == httpx.Timeout(None)


@pytest.mark.parametrize("api_timeout", [-1, 0, 300])
def test_api_timeout_never_reaches_the_transport_call(sample_file, api_timeout):
    client = _client(api_timeout=api_timeout)
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"message": {}})
        client.structure_file([sample_file])
    _, kwargs = mock_send.call_args
    assert "timeout" not in kwargs


# --------------------------------------------------------------------------
# What goes out on the wire
# --------------------------------------------------------------------------


def _captured_execute_kwargs(client, file_path, **request_params):
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"message": {}})
        client.structure_file([file_path], **request_params)
    return mock_send.call_args


def _execute_parts(client, file_path, **request_params):
    _, kwargs = _captured_execute_kwargs(client, file_path, **request_params)
    return {name: value for name, value in kwargs["files"]}


def test_execute_sends_only_the_fields_the_client_sets(sample_file):
    """A spec default written into the request pins a value the server would
    otherwise choose, and the two diverge the moment the server's default
    moves."""
    _, kwargs = _captured_execute_kwargs(_client(api_timeout=300), sample_file)
    assert {name for name, _ in kwargs["files"]} == {
        "files",
        "include_metadata",
        "timeout",
    }
    assert _EXECUTE_SEND_ONLY == {
        "files",
        "include_metadata",
        "timeout",
        "additional_properties",
    }


def test_execute_multipart_values_match_the_released_client(sample_file):
    _, kwargs = _captured_execute_kwargs(
        _client(api_timeout=300, include_metadata=True), sample_file
    )
    parts = {name: value for name, value in kwargs["files"]}
    assert parts["timeout"][1] == b"300"
    assert parts["include_metadata"][1] == b"True"
    assert parts["files"][0] == "sample.txt"
    assert parts["files"][2] == "application/octet-stream"


# --------------------------------------------------------------------------
# Request parameters, added as keyword-only arguments
# --------------------------------------------------------------------------


def _request_param_names():
    return [
        name
        for name, p in inspect.signature(
            APIDeploymentsClient.structure_file
        ).parameters.items()
        if p.kind is p.KEYWORD_ONLY
    ]


def test_request_parameters_are_named_as_the_spec_names_them():
    """A rename here would need a translation table in every caller."""
    spec = json.loads(SPEC_PATH.read_text())
    declared = set(spec["components"]["schemas"]["ExecuteRequest"]["properties"])
    # ``files`` is built from ``file_paths``, not passed through.
    assert set(_request_param_names()) == declared - {"files"}


def test_request_parameters_are_keyword_only(sample_file):
    with pytest.raises(TypeError):
        _client().structure_file([sample_file], 300)


def test_an_unset_parameter_is_not_sent(sample_file):
    """Sending a default pins a value the server would otherwise choose."""
    parts = _execute_parts(_client(api_timeout=300), sample_file)
    assert set(parts) == {"files", "include_metadata", "timeout"}


def test_a_requested_parameter_is_sent(sample_file):
    parts = _execute_parts(
        _client(api_timeout=300),
        sample_file,
        tags="a,b",
        llm_profile_id="profile-1",
    )
    assert parts["tags"][1] == b"a,b"
    assert parts["llm_profile_id"][1] == b"profile-1"


def test_the_withdrawn_option_is_refused_not_forwarded(sample_file):
    """`use_file_history` is internal-only and no longer in the published spec.
    Accepting it here would send a field the contract does not declare."""
    with pytest.raises(TypeError):
        _client().structure_file([sample_file], use_file_history=True)


def test_the_facade_neither_sends_nor_the_model_declares_the_withdrawn_option(
    sample_file,
):
    """The generated model still forwards any unknown key a direct caller puts
    in `additional_properties`; the claim here is only about the facade's
    request and the model's declared fields."""
    parts = _execute_parts(_client(api_timeout=300), sample_file)
    assert "use_file_history" not in parts
    assert "use_file_history" not in _EXECUTE_SEND_ONLY
    assert "use_file_history" not in attrs.fields_dict(ExecuteRequest)


@pytest.mark.parametrize(
    ("param", "value", "expected"),
    [
        ("timeout", 0, b"0"),
        ("include_metrics", False, b"False"),
        ("include_extracted_text", False, b"False"),
        ("tags", "", b""),
    ],
)
def test_a_falsy_parameter_is_still_sent(sample_file, param, value, expected):
    """``False``/``0``/``""`` are choices, not absences; a truthiness filter
    eats them and silently hands the decision back to the server."""
    parts = _execute_parts(_client(api_timeout=300), sample_file, **{param: value})
    assert parts[param][1] == expected


@pytest.mark.parametrize(
    "param", ["llm_profile_id", "hitl_queue_name", "hitl_packet_id"]
)
def test_an_explicit_none_is_not_sent(sample_file, param):
    """``None`` is how a caller forwards "no override" from its own optional
    config. A form field carries no null, so one sent at all goes out as the
    literal string ``"None"`` for the service to look up."""
    parts = _execute_parts(_client(api_timeout=300), sample_file, **{param: None})
    assert param not in parts


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"a": 1, "b": "x"}, b'{"a": 1, "b": "x"}'),
        ([1, 2], b"[1, 2]"),
        (True, b"true"),
        # Already a string: passed through, so a caller serialising its own
        # payload does not get it JSON-encoded a second time.
        ('{"a": 1}', b'{"a": 1}'),
    ],
)
def test_custom_data_goes_out_as_json(sample_file, value, expected):
    """The generated encoder writes ``str(value)``. For anything but a string
    that is a Python repr, which the server's JSON field cannot parse."""
    parts = _execute_parts(_client(api_timeout=300), sample_file, custom_data=value)
    assert parts["custom_data"][1] == expected


def test_custom_data_is_json_on_the_wire(tmp_path):
    """Read off the socket, not out of the kwargs: the encoding step between
    the two is where a repr would survive unnoticed."""
    path = tmp_path / "sample.txt"
    path.write_bytes(b"hello")

    (raw,) = _wire_requests(
        lambda url: _client(api_url=url, api_timeout=300).structure_file(
            [str(path)], custom_data={"a": 1, "b": "x"}
        )
    )
    sent = {
        field: content for field, _filename, content, _headers in _multipart_parts(raw)
    }
    assert json.loads(sent["custom_data"]) == {"a": 1, "b": "x"}


def test_a_requested_parameter_overrides_the_constructor(sample_file):
    parts = _execute_parts(
        _client(api_timeout=300, include_metadata=False),
        sample_file,
        timeout=-1,
        include_metadata=True,
    )
    assert parts["timeout"][1] == b"-1"
    assert parts["include_metadata"][1] == b"True"


@pytest.mark.parametrize("timeout", [0, -1, 300])
def test_a_requested_timeout_selects_the_execution_mode(sample_file, timeout):
    """``timeout`` is an execution mode: at or below zero the request only
    queues, so a 5xx is safe to retry; above it the request runs the execution
    and a retry would run it twice.

    ``-1`` is the API's own default for queue-only, so it belongs on the retried
    side even though the released client tested for exactly ``0``. Passing the
    mode per request has to move the decision with it.
    """
    queues = timeout <= 0
    with patch.object(APIDeploymentsClient, "_request_with_retry") as retried:
        with patch.object(APIDeploymentsClient, "_send") as sent:
            retried.return_value = sent.return_value = _httpx_response(
                200, {"message": {}}
            )
            # Constructor set the other way round, so only the per-request
            # value can be what decided this.
            _client(api_timeout=300 if queues else 0).structure_file(
                [sample_file], timeout=timeout
            )
            assert retried.called is queues
            assert sent.called is not queues


@pytest.mark.parametrize("api_timeout", [0, -1])
def test_a_queue_only_execution_is_retried(sample_file, api_timeout):
    """A 5xx on a queue-only request means queuing failed; retrying cannot
    duplicate work, and not retrying hands back a finished-looking result with
    no execution behind it."""
    client = _client(api_timeout=api_timeout, max_retries=2, initial_delay=0, jitter=0)
    with patch.object(APIDeploymentsClient, "_send") as sent:
        sent.return_value = _httpx_response(503, {"message": {}})
        client.structure_file([sample_file])
    assert sent.call_count == 3


def test_multipart_boundary_is_random_and_matches_the_body(sample_file):
    """The generated builder pins ``boundary=+++`` in the header. A PDF
    containing those bytes would corrupt the encoding, so the header is dropped
    and the transport picks the boundary — as the released client did.

    Encoding happens inside the send, while the file handles are still
    open.
    """
    encoded = []

    def encode(method, url, **kwargs):
        assert "Content-Type" not in kwargs.get("headers", {})
        transport = httpx.Client(base_url="https://api.example.com")
        request = transport.build_request(method, url, **kwargs)
        encoded.append((request.headers["content-type"], request.read()))
        return _httpx_response(200, {"message": {}})

    with patch.object(APIDeploymentsClient, "_send", side_effect=encode):
        _client().structure_file([sample_file])
        _client().structure_file([sample_file])

    boundaries = []
    for content_type, body in encoded:
        header_boundary = content_type.split("boundary=")[1]
        assert body.split(b"\r\n")[0] == b"--" + header_boundary.encode()
        assert header_boundary != "+++"
        boundaries.append(header_boundary)
    assert boundaries[0] != boundaries[1]


def _captured_status_params(client=None, endpoint=STATUS_ENDPOINT, **request_params):
    client = client or _client()
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"status": "COMPLETED"})
        client.check_execution_status(endpoint, **request_params)
    return mock_send.call_args[1]["params"]


def test_status_sends_only_the_fields_the_client_sets():
    assert set(_captured_status_params()) == {"execution_id", "include_metadata"}


@pytest.mark.parametrize(
    ("api_url", "expected"),
    [
        (API_URL, "https://api.example.com/deployment/api/testorg/testapi/"),
        (
            "https://api.example.com/unstract/deployment/api/testorg/testapi/",
            "https://api.example.com/unstract/deployment/api/testorg/testapi/",
        ),
    ],
)
def test_status_is_polled_under_the_deployment_urls_own_prefix(api_url, expected):
    """A poll that misses is a paid execution whose result is never collected."""
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"status": "COMPLETED"})
        _client(api_url=api_url).check_execution_status(STATUS_ENDPOINT)
    assert mock_send.call_args[0][1] == expected


def test_the_status_endpoints_own_query_parameters_are_forwarded():
    """The endpoint is the service's instruction for reaching this execution.

    A region hint or a signature dropped from it polls somewhere the execution
    is not, and the execution has already been paid for.
    """
    params = _captured_status_params(
        client=_client(),
        endpoint=STATUS_ENDPOINT + "&region=eu&sig=abc123",
    )
    assert params["region"] == "eu"
    assert params["sig"] == "abc123"
    assert params["execution_id"] == "exec-123"


def test_a_deployment_url_without_the_spec_route_polls_the_endpoint_as_returned():
    """No prefix can be derived from a rewritten URL, and a guessed path polls
    nothing."""
    client = _client(api_url="https://gw.example.com/v1/testorg/testapi/")
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"status": "COMPLETED"})
        client.check_execution_status("/v1/testorg/testapi/?execution_id=exec-123")
    assert mock_send.call_args[0][1] == "https://gw.example.com/v1/testorg/testapi/"


def test_status_request_parameters_are_named_as_the_spec_names_them():
    """A rename here would need a translation table in every caller."""
    spec = json.loads(SPEC_PATH.read_text())
    execute = "/deployment/api/{org_name}/{api_name}/"
    declared = {
        p["name"]
        for p in spec["paths"][execute]["get"]["parameters"]
        if p["in"] == "query"
    }
    accepted = {
        name
        for name, p in inspect.signature(
            APIDeploymentsClient.check_execution_status
        ).parameters.items()
        if p.kind is p.KEYWORD_ONLY
    }
    # `execution_id` is read out of the endpoint URL the server handed back.
    assert accepted == declared - {"execution_id"}


def test_status_request_parameters_are_keyword_only():
    with pytest.raises(TypeError):
        _client().check_execution_status(STATUS_ENDPOINT, True)


def test_a_requested_status_parameter_is_sent():
    params = _captured_status_params(include_metrics=True, include_extracted_text=False)
    assert params["include_metrics"] == "True"
    # False is a choice; a truthiness filter would drop it and hand the decision
    # back to the server.
    assert params["include_extracted_text"] == "False"


def test_a_requested_status_parameter_overrides_the_constructor():
    params = _captured_status_params(
        _client(include_metadata=False), include_metadata=True
    )
    assert params["include_metadata"] == "True"
    assert _STATUS_SEND_ONLY == {"execution_id", "include_metadata"}


def test_status_url_matches_the_released_client():
    """The status URL is rebuilt from the spec route plus the execution id
    instead of concatenating the server-supplied path.

    Same request either way, which is what this pins.
    """
    client = _client(include_metadata=True)
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"status": "COMPLETED"})
        client.check_execution_status(STATUS_ENDPOINT)
    args, kwargs = mock_send.call_args
    # Encoded by the transport that will send it, rather than stringified here:
    # httpx renders a bool as `true` where urlencoding one gives `True`, and
    # normalising both sides is how a comparison stops seeing the difference.
    sent = httpx.URL(client.base_url).join(args[1]).copy_merge_params(kwargs["params"])
    ours = urlparse(str(sent))
    ours_query = parse_qs(ours.query)

    published = urlparse(client.base_url + STATUS_ENDPOINT)
    published_query = {
        **parse_qs(published.query),
        "include_metadata": [str(client.include_metadata)],
    }

    assert args[0].lower() == "get"
    assert (ours.scheme, ours.netloc, ours.path) == (
        published.scheme,
        published.netloc,
        published.path,
    )
    assert ours_query == published_query


@pytest.mark.parametrize(
    "endpoint",
    [
        # What the server actually returns, and the only spelling the released
        # client handled: it concatenated base URL and endpoint, so an absolute
        # one produced `https://hosthttps://host/...` and a relative one with
        # no leading slash produced `https://hostdeployment/...`.
        "/deployment/api/testorg/testapi/?execution_id=exec-123",
        "https://api.example.com/deployment/api/testorg/testapi/?execution_id=exec-123",
        "deployment/api/testorg/testapi/?execution_id=exec-123",
    ],
)
def test_the_status_endpoint_is_read_not_concatenated(endpoint):
    """Only the execution id is taken from the server's endpoint; the route
    comes from the spec. Every spelling therefore resolves to one request."""
    client = _client()
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"status": "COMPLETED"})
        client.check_execution_status(endpoint)
    args, kwargs = mock_send.call_args
    assert args[0].lower() == "get"
    assert str(httpx.URL(client.base_url).join(args[1])) == API_URL
    assert kwargs["params"]["execution_id"] == "exec-123"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://attacker.example/deployment/api/testorg/testapi/",
        # A host can be spelled without a scheme, and a path beginning `//` is
        # read as one by anything that resolves a reference.
        "//attacker.example/deployment/api/testorg/testapi/",
        "///attacker.example/deployment/api/testorg/testapi/",
        "////attacker.example/deployment/api/testorg/testapi/",
        "https:////attacker.example/deployment/api/testorg/testapi/",
        "https://api.example.com//attacker.example/deployment/api/testorg/testapi/",
    ],
)
def test_a_status_endpoint_naming_another_host_is_not_polled(endpoint):
    """The reply names the path to poll. It does not get to name the host the
    deployment key is sent to.

    The deployment URL here carries a prefix the spec route cannot account for,
    which is the branch that reads the endpoint rather than rebuilding it.
    """
    client = _client(api_url="https://api.example.com/other/testorg/testapi/")
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"status": "COMPLETED"})
        client.check_execution_status(f"{endpoint}?execution_id=exec-123")
    args, _ = mock_send.call_args
    sent = httpx.URL(client.base_url).join(args[1])

    assert sent.host == "api.example.com"


def test_the_key_is_read_at_call_time():
    """A rotated key reaches the next request.

    The released client built its header on every call, so assigning ``api_key``
    took effect immediately; a transport that captured it once would answer with
    the old one until the client was rebuilt.
    """
    client = _client()
    with patch.object(client._transport.get_httpx_client(), "request") as request:
        request.return_value = _httpx_response(200, {})
        client._send("GET", API_URL)
        before = request.call_args.kwargs["headers"]["Authorization"]
        client.api_key = "rotated-key"
        client._send("GET", API_URL)
        after = request.call_args.kwargs["headers"]["Authorization"]

    assert before == "Bearer test-key"
    assert after == "Bearer rotated-key"


@pytest.mark.parametrize(
    "api_url",
    [
        API_URL,
        # Nothing normalises the deployment URL on the way in, so whatever the
        # caller registered is what the released client posted to.
        API_URL.rstrip("/"),
        "https://api.example.com/unstract/deployment/api/testorg/testapi/",
        "https://api.example.com/deployment/api/TestOrg/testapi/",
    ],
)
def test_execute_url_matches_the_deployment_url(api_url):
    """The deployment URL goes back out as given.

    A path prefix — an ingress route, an on-prem reverse proxy — is part of it
    and no route template can carry it, so the URL cannot be rebuilt from one.
    """
    client = _client(api_url=api_url)
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"message": {}})
        with patch("builtins.open", return_value=io.BytesIO(b"x")):
            client.structure_file(["sample.txt"])
    args, _ = mock_send.call_args

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.post.return_value = _requests_response(200, {"message": {}})
        with patch("builtins.open", return_value=io.BytesIO(b"x")):
            _baseline_client(api_url=api_url).structure_file(["sample.txt"])

    assert args[0].lower() == "post"
    assert args[1] == api_url == mock_requests.post.call_args[0][0]


def _wire_requests(*calls, reply=b'{"status":"COMPLETED","message":{}}'):
    """Run each call against a loopback server and return the raw requests.

    Below the client, the transport adds headers of its own -- and drops none
    of them into any object the client can be asked for. A socket is the only
    place both clients can be compared on what they actually send. One server
    serves every call, so the ``Host`` header is the same for all of them.
    """
    raw = []
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(len(calls))

    def serve():
        for _ in calls:
            conn, _address = server.accept()
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            # The body has to be drained too: a client whose upload is never
            # read can block on the socket instead of returning.
            head, _, rest = data.partition(b"\r\n\r\n")
            declared = _header_value(head, "content-length")
            while declared and len(rest) < int(declared):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                rest += chunk
            raw.append(head + b"\r\n\r\n" + rest)
            body = reply
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                b"Content-Length: %d\r\n\r\n%s" % (len(body), body)
            )
            conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.getsockname()[1]}/deployment/api/org/name/"
        for call in calls:
            call(url)
    finally:
        thread.join(timeout=10)
        server.close()

    return raw


def _headers(head: bytes) -> dict[str, str]:
    return {
        name.lower(): value.strip()
        for name, _, value in (
            line.partition(":") for line in head.decode().split("\r\n")[1:]
        )
    }


def _header_value(head: bytes, name: str) -> str:
    return _headers(head).get(name, "")


def _wire_heads(*calls):
    """The request headers each call put on the wire."""
    return [_headers(raw.split(b"\r\n\r\n")[0]) for raw in _wire_requests(*calls)]


def _multipart_parts(raw: bytes) -> list[tuple[str, str, bytes, tuple]]:
    """``(field, filename, content, headers)`` for every part of a multipart
    request.

    The headers are carried too: a difference in them is invisible to a
    comparison of what the parts contain, and the parts of this request do
    differ from the released client's there.

    The boundary itself is deliberately not compared: it is random per request
    in both clients, so only what it delimits can be.
    """
    head, _, body = raw.partition(b"\r\n\r\n")
    boundary = _header_value(head, "content-type").partition("boundary=")[2]
    parts = []
    for chunk in body.split(b"--" + boundary.encode()):
        headers, _, content = chunk.partition(b"\r\n\r\n")
        disposition = headers.decode("utf-8", errors="replace")
        if "content-disposition" not in disposition.lower():
            continue
        field = re.search(r'name="([^"]*)"', disposition)
        filename = re.search(r'filename="([^"]*)"', disposition)
        parts.append(
            (
                field.group(1) if field else "",
                filename.group(1) if filename else "",
                content.removesuffix(b"\r\n"),
                tuple(
                    line.split(":", 1)[0].strip().lower()
                    for line in disposition.strip().splitlines()
                    if ":" in line
                ),
            )
        )
    return parts


def test_wire_headers_match_the_released_client():
    """The headers no caller sets are still on the wire.

    ``Accept-Encoding`` is the load-bearing one: it decides whether responses
    come back compressed at all.
    """
    ours, theirs = _wire_heads(
        lambda url: _client(api_url=url).check_execution_status(STATUS_ENDPOINT),
        lambda url: _baseline_client(api_url=url).check_execution_status(
            STATUS_ENDPOINT
        ),
    )

    assert {name: ours[name] for name in theirs if name != "user-agent"} == {
        name: value for name, value in theirs.items() if name != "user-agent"
    }
    assert ours.keys() == theirs.keys()
    # The one accepted difference: the transport names itself, and nothing on
    # the wire branches on it.
    assert ours["user-agent"].startswith("python-httpx/")


def test_a_multi_file_upload_matches_the_released_client(tmp_path):
    """The method takes a list, and the second file is where a transport swap
    diverges: one part written, one dropped, or two parts sharing a name the
    server then reads as one."""
    paths = []
    for name, content in (("first.txt", b"one"), ("second.txt", b"two")):
        path = tmp_path / name
        path.write_bytes(content)
        paths.append(str(path))

    ours, theirs = _wire_requests(
        lambda url: _client(api_url=url, api_timeout=300).structure_file(paths),
        lambda url: _baseline_client(api_url=url, api_timeout=300).structure_file(
            paths
        ),
    )

    # Sorted: the two clients order the fields differently, which no multipart
    # parser reads as meaning. The order of the files among themselves is the
    # part that carries meaning, and it is pinned below.
    assert sorted(part[:3] for part in _multipart_parts(ours)) == sorted(
        part[:3] for part in _multipart_parts(theirs)
    )
    uploaded = [part for part in _multipart_parts(ours) if part[0] == "files"]
    assert [(part[1], part[2]) for part in uploaded] == [
        ("first.txt", b"one"),
        ("second.txt", b"two"),
    ]

    # The one accepted difference in the parts themselves: the released client
    # sent scalars through `requests`' `data=`, which writes only a
    # Content-Disposition, while the generated encoder types every scalar as
    # text/plain. Django routes on the presence of `filename`, so nothing
    # downstream reads the extra header -- but it is a real difference and it
    # is asserted rather than left invisible.
    scalar_headers = {
        part[0]: part[3] for part in _multipart_parts(ours) if part[0] != "files"
    }
    assert scalar_headers
    assert all(
        headers == ("content-disposition", "content-type")
        for headers in scalar_headers.values()
    )
    assert all(
        part[3] == ("content-disposition",)
        for part in _multipart_parts(theirs)
        if part[0] != "files"
    )


def test_redirects_are_followed():
    """The released client followed them on both verbs.

    Not following one turns a load balancer's 307 into a body the poll loop
    reads as a finished execution with no status.
    """
    assert _client()._transport.get_httpx_client().follow_redirects is True


def test_a_status_endpoint_without_an_execution_id_is_refused():
    """Polling with a blank id asks the service about an execution nobody has;
    what it answers is not this execution's state."""
    with pytest.raises(APIDeploymentsClientException):
        _client().check_execution_status("/deployment/api/testorg/testapi/")


def test_the_transport_is_untimed_by_default():
    """A connection that stalls forever is what the released client did.

    Bounding it by default would turn a hang into an exception callers have
    never had to handle, and ``api_timeout`` cannot serve: it is an execution
    mode the backend reads, not a socket timeout.
    """
    assert _client()._transport.get_httpx_client().timeout == httpx.Timeout(None)


def test_transport_timeout_is_what_the_transport_uses():
    assert _client(transport_timeout=5)._transport.get_httpx_client().timeout == (
        httpx.Timeout(5)
    )


def test_transport_timeout_bounds_a_stalled_connection():
    """The call is made off the test thread, so the failure this pins -- a
    request that never returns -- fails the test instead of hanging the run."""
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    accepted, outcome = [], []

    def stall():
        conn, _address = server.accept()
        accepted.append(conn)  # held open, and answered by nobody

    def call():
        url = f"http://127.0.0.1:{server.getsockname()[1]}/deployment/api/org/name/"
        client = _client(api_url=url, transport_timeout=0.2)
        try:
            client.check_execution_status(STATUS_ENDPOINT)
            outcome.append(None)
        except BaseException as e:  # noqa: BLE001 - reported, not handled
            outcome.append(e)

    stalling = threading.Thread(target=stall, daemon=True)
    calling = threading.Thread(target=call, daemon=True)
    stalling.start()
    calling.start()
    try:
        calling.join(timeout=10)
        assert outcome, "the request never returned"
        assert isinstance(outcome[0], ReadTimeout)
    finally:
        stalling.join(timeout=5)
        for conn in accepted:
            conn.close()
        server.close()


@pytest.mark.parametrize(
    "api_url", ["https://gw.example.com/extract/", "https://api.example.com/onlyone"]
)
def test_a_deployment_url_with_no_route_in_it_is_still_polled(api_url):
    """Deriving the route is only load-bearing where the deployment URL carries
    the spec route as a suffix. A URL too short to have an organisation and API
    name in it -- an ingress rewrite -- takes the branch that reads the endpoint
    the service returned, which is the one the released client polled.

    Submitting on these already works, so refusing to poll them strands an
    execution that has been paid for.
    """
    client = _client(api_url=api_url)
    with pytest.raises(APIDeploymentsClientException):
        _ = client._deployment_route

    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"status": "COMPLETED"})
        ours = client.check_execution_status(STATUS_ENDPOINT)

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.request.return_value = _requests_response(
            200, {"status": "COMPLETED"}
        )
        theirs = _baseline_client(api_url=api_url).check_execution_status(
            STATUS_ENDPOINT
        )

    assert ours == theirs

    args, kwargs = mock_send.call_args
    sent = httpx.URL(client.base_url).join(args[1]).copy_merge_params(kwargs["params"])
    published = urlparse(client.base_url + STATUS_ENDPOINT)
    assert args[0].lower() == "get"
    assert (sent.scheme, sent.host, sent.path) == (
        published.scheme,
        published.hostname,
        published.path,
    )
    assert parse_qs(str(sent.params)) == {
        **parse_qs(published.query),
        "include_metadata": [str(client.include_metadata)],
    }


@pytest.mark.parametrize(
    "api_url", ["https://gw.example.com/extract/", "https://api.example.com/myapi/"]
)
def test_execute_does_not_need_a_derivable_route(sample_file, api_url):
    """The route is only ever spent on a URL execute then discards, so requiring
    one would reject deployment URLs the released client posted to -- an ingress
    or reverse-proxy rewrite short enough to have no org/API pair in it.

    Only ``check_execution_status``, which rebuilds the poll path, needs it.
    """
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"message": {}})
        _client(api_url=api_url).structure_file([sample_file])

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.post.return_value = _requests_response(200, {"message": {}})
        _baseline_client(api_url=api_url).structure_file([sample_file])

    assert mock_send.call_args[0][1] == mock_requests.post.call_args[0][0] == api_url


def test_the_client_releases_its_connections():
    """The transport is pooled and kept between calls; nothing else closes it,
    so a client built per job would accumulate pools until collected."""
    client = _client()
    httpx_client = client._transport.get_httpx_client()
    client.close()
    assert httpx_client.is_closed
    assert client._transport_client is None
    # Idempotent, and the next call builds a fresh transport rather than
    # reaching into a closed pool.
    client.close()
    assert client._transport.get_httpx_client() is not httpx_client


def test_the_client_is_a_context_manager():
    with _client() as client:
        httpx_client = client._transport.get_httpx_client()
    assert httpx_client.is_closed


def test_the_transport_is_built_once_under_contention():
    """Two threads racing the first call would otherwise each build a pool, and
    the one that lost would be dropped still holding its sockets."""
    client = _client()
    built = []
    barrier = threading.Barrier(8)

    def race():
        barrier.wait()
        built.append(client._transport)

    threads = [threading.Thread(target=race) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(set(map(id, built))) == 1


# --------------------------------------------------------------------------
# Return shape, compared against the released client over the same responses
# --------------------------------------------------------------------------


def _message(**fields):
    return {"message": fields}


EXECUTE_CASES = [
    ("pending", 200, _message(execution_status="PENDING", status_api=STATUS_ENDPOINT)),
    (
        "executing",
        200,
        _message(execution_status="EXECUTING", status_api=STATUS_ENDPOINT),
    ),
    ("success", 200, _message(execution_status="SUCCESS", result=[{"file": "a"}])),
    (
        "success_without_result",
        200,
        _message(execution_status="SUCCESS", status_api=STATUS_ENDPOINT),
    ),
    ("error", 200, _message(execution_status="ERROR", error="boom")),
    ("unauthorized", 401, {"errors": [{"detail": "Invalid token"}]}),
    ("unprocessable", 422, _message(execution_status="ERROR", error="bad input")),
    ("server_error", 500, _message(execution_status="ERROR", error="oops")),
]


@pytest.mark.parametrize(
    ("name", "status_code", "body"), EXECUTE_CASES, ids=[c[0] for c in EXECUTE_CASES]
)
def test_structure_file_returns_what_the_released_client_returned(
    sample_file, name, status_code, body
):
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(status_code, body)
        ours = _client(api_timeout=300).structure_file([sample_file])

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.post.return_value = _requests_response(status_code, body)
        theirs = _baseline_client(api_timeout=300).structure_file([sample_file])

    assert ours == theirs


def test_structure_file_matches_on_a_non_json_body(sample_file):
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(502, text="<html>gateway</html>")
        ours = _client(api_timeout=300).structure_file([sample_file])

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.post.return_value = _requests_response(
            502, text="<html>gateway</html>"
        )
        theirs = _baseline_client(api_timeout=300).structure_file([sample_file])

    assert ours == theirs


def test_structure_file_missing_file_still_raises(sample_file):
    with pytest.raises(APIDeploymentsClientException) as caught:
        _client().structure_file(["/nonexistent/file.txt"])
    assert "File not found" in str(caught.value)
    with pytest.raises(baseline.APIDeploymentsClientException):
        _baseline_client().structure_file(["/nonexistent/file.txt"])


def test_an_unreadable_file_raises_the_documented_exception(tmp_path, sample_file):
    """Not only a missing one: a directory or an unreadable path reached the
    caller as a raw builtin, past the handles already opened for the files
    before it."""
    opened = []
    real_open = open

    def tracking_open(*args, **kwargs):
        handle = real_open(*args, **kwargs)
        opened.append(handle)
        return handle

    directory = tmp_path / "adir"
    directory.mkdir()
    with patch("builtins.open", side_effect=tracking_open):
        with pytest.raises(APIDeploymentsClientException) as caught:
            _client().structure_file([sample_file, str(directory)])

    assert "File not found" not in str(caught.value)
    assert opened and all(handle.closed for handle in opened)


# Error shapes the API answers with, each one a body the service actually
# builds. Two families coexist on these endpoints and the spec models both: the
# statuses routed through the project's exception handler answer with
# ``{"type", "errors": [{"code", "detail", "attr"}]}``, while the ones the views
# build by hand answer in the endpoint's own envelope -- ``{"message": {...}}``
# on execute, ``{"status", "message"}`` on the status endpoint. The baseline read
# the reason out of neither, so a caller saw an empty error next to a status
# code -- an accepted difference from parity, and the reason for these tests.
#
# Which family a status answers with is a property of the status, not of the
# endpoint, so a case belongs to whichever operation reaches it.
ERROR_BODY_CASES = [
    (
        "validation",
        "execute",
        400,
        {
            "type": "validation_error",
            "errors": [
                {
                    "code": "invalid",
                    "detail": "Queue 'nope' does not exist",
                    "attr": "hitl_queue_name",
                }
            ],
        },
        "Queue 'nope' does not exist",
    ),
    (
        "validation_multiple",
        "execute",
        400,
        {
            "type": "validation_error",
            "errors": [
                {"code": "invalid", "detail": "first", "attr": "a"},
                {"code": "invalid", "detail": "second", "attr": "b"},
            ],
        },
        "first; second",
    ),
    (
        "unauthorized",
        "execute",
        401,
        {
            "type": "client_error",
            "errors": [{"code": "error", "detail": "Unauthorized", "attr": None}],
        },
        "Unauthorized",
    ),
    (
        "not_found",
        "status",
        404,
        {
            "type": "client_error",
            "errors": [
                {
                    "code": "error",
                    "detail": "Execution with ID 'exec-123' does not exist.",
                    "attr": None,
                }
            ],
        },
        "Execution with ID 'exec-123' does not exist.",
    ),
    (
        "hand_built_acknowledged",
        "status",
        406,
        {"status": "COMPLETED", "message": "Result already acknowledged"},
        "Result already acknowledged",
    ),
    (
        "hand_built_execution_failed",
        "execute",
        422,
        {
            "message": {
                "execution_id": "exec-123",
                "execution_status": "ERROR",
                "error": "Tool run failed",
                "result": None,
            }
        },
        "Tool run failed",
    ),
]

#: Bodies carrying nothing readable, which is what a proxy or gateway in front
#: of the service answers with -- the application's own two families always
#: carry one. Neither may crash, and the body itself is more use to a caller
#: than an empty string.
UNREADABLE_ERROR_BODIES = [
    ("no_detail", 500, {"type": "server_error", "errors": []}),
    ("a_list", 502, [1, 2]),
    ("a_string", 403, "forbidden"),
]


def _report(operation, status_code, body, sample_file=None):
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(status_code, body)
        if operation == "execute":
            return _client(api_timeout=300).structure_file([sample_file])
        return _client().check_execution_status(STATUS_ENDPOINT)


@pytest.mark.parametrize(
    ("name", "operation", "status_code", "body", "expected"),
    ERROR_BODY_CASES,
    ids=[c[0] for c in ERROR_BODY_CASES],
)
def test_the_reason_an_error_carries_is_reported(
    sample_file, name, operation, status_code, body, expected
):
    """The facade reads these as raw dicts on purpose. The generated models are
    built per declared status and per declared shape, and the two families above
    put the reason in different places, so bridging them is the facade's job and
    a model can only ever cover one side of it."""
    result = _report(operation, status_code, body, sample_file)

    assert result["error"] == expected
    assert result["status_code"] == status_code
    assert result["pending"] is False
    # The reason is not also handed back as an extraction: one of these shapes
    # carries it under the key a success puts the result under.
    assert result["extraction_result"] in ("", None)


def test_both_calls_are_covered_by_the_error_bodies_above():
    """A shape belongs to whichever operation reaches it, so the table only
    exercises both readers while it names both."""
    assert {case[1] for case in ERROR_BODY_CASES} == WRAPPED_OPERATIONS


def test_an_execution_that_failed_without_a_reason_is_not_given_one(sample_file):
    """Both endpoints can answer a non-2xx with their own envelope and no reason
    in it -- a failed execution whose per-file entries carry the detail. The
    envelope has already been read, so nothing is invented out of the raw body
    the way a refused request needs."""
    body = {
        "message": {
            "execution_id": "exec-123",
            "execution_status": "ERROR",
            "error": "",
            "result": None,
        }
    }
    ours = _report("execute", 422, body, sample_file)

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.post.return_value = _requests_response(422, body)
        theirs = _baseline_client(api_timeout=300).structure_file([sample_file])

    assert ours == theirs
    assert ours["error"] == ""


@pytest.mark.parametrize(
    ("name", "status_code", "body"),
    UNREADABLE_ERROR_BODIES,
    ids=[c[0] for c in UNREADABLE_ERROR_BODIES],
)
def test_an_unreadable_error_body_is_reported_not_raised(
    sample_file, name, status_code, body
):
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(status_code, body)
        executed = _client(api_timeout=300).structure_file([sample_file])

    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(status_code, body)
        polled = _client().check_execution_status(STATUS_ENDPOINT)

    for result in (executed, polled):
        assert result["status_code"] == status_code
        assert json.loads(result["error"]) == body


def _declared_responses(operation_id: str) -> dict[int, str]:
    """``{status: schema name}`` for one operation, read out of the spec."""
    spec = json.loads(SPEC_PATH.read_text())
    for path in spec["paths"].values():
        for method, operation in path.items():
            if method not in {"get", "post"}:
                continue
            if operation["operationId"] != operation_id:
                continue
            return {
                int(code): body["content"]["application/json"]["schema"]["$ref"].split(
                    "/"
                )[-1]
                for code, body in operation["responses"].items()
            }
    raise AssertionError(f"{operation_id} not declared in the spec")


def _body_for(schema: str) -> tuple[dict, str]:
    """A body of the shape the spec declares, and the reason a caller gets back.

    Built from the schema name rather than hardcoded per status, so a spec that
    re-points a status at another shape is exercised as the new shape without
    this table being touched.
    """
    if schema == "ErrorResponse":
        return {
            "type": "client_error",
            # `code` is free-form here, deliberately not an enum: the server
            # emits "error" for statuses the handler routes without a subtype.
            "errors": [{"code": "error", "detail": "the reason", "attr": None}],
        }, "the reason"
    if schema == "DeploymentErrorResponse":
        # `ErrorResponse` plus `message`, which OSS #2334 added so a client can
        # read an execute failure out of the key an execution reports its own
        # in. Both are populated because the server populates both -- `error`
        # is described as "every problem in `errors`, as one readable string" --
        # so this exercises the real wire shape rather than a hypothetical body
        # carrying one half.
        return {
            "type": "client_error",
            "errors": [{"code": "error", "detail": "the reason", "attr": None}],
            "message": {"execution_status": "ERROR", "error": "the reason"},
        }, "the reason"
    if schema == "ExecuteResponse":
        return {
            "message": {
                "execution_id": "exec-123",
                "execution_status": "ERROR",
                "error": "the reason",
                "result": None,
            }
        }, "the reason"
    if schema == "AcknowledgedResponse":
        return {"status": "COMPLETED", "message": "the reason"}, "the reason"
    if schema == "PlatformKeyError":
        # What CustomAuthMiddleware sends: a bare {"message": ...}, before DRF
        # is entered, so it never carries the handler's {type, errors[]} shape.
        return {"message": "the reason"}, "the reason"
    if schema == "StatusResponse":
        # The status endpoint's own envelope carries per-file results, never a
        # reason: on these statuses the execution's state is the answer, and any
        # reason is inside a file's own entry.
        return {"status": "ERROR", "message": [{"file": "a.pdf", "error": "boom"}]}, ""
    # EXPLICIT, because the fall-through used to be this StatusResponse body.
    # A spec that re-points a status at a shape with no branch here was then
    # exercised as a status envelope and asserted to carry no reason -- the
    # failure read as "the client lost the error" when the truth was "this table
    # has not been told about the new shape". Measured: that is exactly how
    # `DeploymentErrorResponse` arrived.
    raise AssertionError(
        f"no body shape is defined for the {schema!r} component; add a branch "
        f"above rather than letting it be tested as a status envelope"
    )


#: Every error status each operation declares, pinned. Read straight off the
#: spec, the coverage below shrinks in silence when the spec stops declaring one
#: -- which is the direction that costs a caller an unreported status.
DECLARED_ERROR_STATUSES = {
    "execute": {400, 401, 403, 404, 413, 422, 429, 500, 502, 504},
    "status": {400, 401, 403, 404, 406, 422, 500},
}

#: Statuses the client does something bespoke for -- ``Retry-After`` on 429, a
#: retry on each of the 5xx the deployment answers with.
SPECIAL_CASED_STATUSES = {429, 500, 502, 504}


@pytest.mark.parametrize("operation", sorted(WRAPPED_OPERATIONS))
def test_every_error_status_the_spec_declares_is_reported(sample_file, operation):
    """The spec and this client have to agree on the error body, and they
    disagreed once: the facade read one shape while the spec declared another.

    Every declared shape is read here, and a status the spec adds arrives as a
    case rather than as an empty ``error`` in production. A status it drops
    fails the manifest above instead of quietly leaving this loop.
    """
    declared = _declared_responses(operation)
    errors = {code: schema for code, schema in declared.items() if code != 200}
    assert set(errors) == DECLARED_ERROR_STATUSES[operation], operation
    # MORE THAN ONE SHAPE is actually in play; a regression to a single one is
    # a narrowing this would otherwise not notice.
    #
    # Written as a count rather than as `> {"ErrorResponse"}`, which is what it
    # said until the spec upgrade that added the agentic operations. The
    # deployment operations stopped referencing `ErrorResponse` in OSS #2334
    # (Oct 2026) and now reference `DeploymentErrorResponse`, which carries
    # `message.error` as well -- a change this repo's vendored spec was behind
    # by two months and picked up with that upgrade. Naming a component here
    # pinned the component rather than the property, and `ErrorResponse` still
    # exists, so the old form would have gone on failing for a spec that is
    # correct.
    assert len(set(errors.values())) > 1

    for status_code, schema in errors.items():
        body, expected = _body_for(schema)
        with patch.object(APIDeploymentsClient, "_send") as mock_send:
            mock_send.return_value = _httpx_response(status_code, body)
            if operation == "execute":
                result = _client(api_timeout=300).structure_file([sample_file])
            else:
                result = _client().check_execution_status(STATUS_ENDPOINT)

        assert result["status_code"] == status_code, (operation, status_code)
        assert result["error"] == expected, (operation, status_code, schema)


def test_the_statuses_the_client_handles_specially_are_declared():
    """A status carrying dedicated handling that no operation declares is either
    dead code here or a gap in the spec, and nothing else would say which."""
    client = _client()
    assert all(client._is_retryable_status(code) for code in SPECIAL_CASED_STATUSES)
    declared = set().union(*DECLARED_ERROR_STATUSES.values())
    assert SPECIAL_CASED_STATUSES <= declared


def test_the_generated_models_read_the_bodies_the_server_sends():
    """The generated models are an implementation detail, but a wrong one is a
    trap for anyone who imports them: the facade would keep working while the
    models silently lost the payload."""
    from unstract.api_deployments._sdk_docstudio.models import (
        ErrorResponse,
        ExecutionMessage,
        FileResult,
    )

    error = ErrorResponse.from_dict(_body_for("ErrorResponse")[0])
    assert [detail.detail for detail in error.errors] == ["the reason"]
    assert error.type_ == "client_error"
    assert not error.additional_properties

    # `error` and `status_api` are absent on a success and null on a failure;
    # declared required, either one raised a bare KeyError.
    message = ExecutionMessage.from_dict(
        {"execution_id": "exec-123", "execution_status": "SUCCESS"}
    )
    assert message.error is UNSET and message.status_api is UNSET

    # `metrics` is not a field here and should not be: `include_metrics` turns
    # it on inside the untyped `result` payload, which the spec declares as
    # opaque, so it never reached the top level of a file result.
    result = FileResult.from_dict(
        {
            "file": "a.pdf",
            "status": "SUCCESS",
            "extracted_text": "hello",
            "result": {"output": {}, "metrics": {"elapsed": 1}},
        }
    )
    assert result.extracted_text == "hello"
    assert result.result["metrics"] == {"elapsed": 1}
    assert not result.additional_properties
    assert not hasattr(result, "metrics")


def test_the_custom_data_round_trip_is_documented_as_undeclared():
    """``structure_file`` documents ``custom_data`` coming back under each result
    item's ``metadata.custom_data``. That is what the service does, and it is
    worth documenting -- but nothing the EXECUTE operation can answer with
    declares the field, so nothing here pins the round trip and the docstring
    has to say so.

    Scoped to the execute operation's own response schemas, transitively. It
    used to assert that no schema in the spec but `ExecuteRequest` carried the
    field, which was true when `structure_file` was the only thing in the spec
    that took `custom_data`, and stopped being true with the spec upgrade that
    added the agentic operations: those DO declare it on their responses, so
    the global form failed on a spec that is correct and the agentic client
    correspondingly does not need the caveat. The second half pins that
    difference rather than leaving it as the reason this test was loosened.
    """
    spec = json.loads(SPEC_PATH.read_text())
    schemas = spec["components"]["schemas"]

    def _reachable(name, seen=None):
        """`name` and every component reachable from it.

        Transitive, because `custom_data` could be declared on a nested piece of
        the response rather than on its top-level schema -- `metadata.custom_data`
        is exactly that shape -- and a direct check would read as a pass.
        """
        seen = set() if seen is None else seen
        if name in seen or name not in schemas:
            return seen
        seen.add(name)

        def walk(node):
            if isinstance(node, dict):
                if (ref := node.get("$ref")) :
                    _reachable(ref.rsplit("/", 1)[-1], seen)
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(schemas[name])
        return seen

    def _response_schemas(path, method):
        names = set()
        for response in spec["paths"][path][method]["responses"].values():
            schema = response.get("content", {}).get("application/json", {}).get(
                "schema", {}
            )
            if "$ref" in schema:
                names |= _reachable(schema["$ref"].rsplit("/", 1)[-1])
        return names

    def _carriers(names):
        return {n for n in names if "custom_data" in schemas[n].get("properties", {})}

    assert "custom_data" in schemas["ExecuteRequest"]["properties"]
    execute = _response_schemas("/deployment/api/{org_name}/{api_name}/", "post")
    assert "ExecuteResponse" in execute, execute
    assert not _carriers(execute), (
        f"{sorted(_carriers(execute))} declare custom_data on an execute "
        f"response -- the round trip IS pinned by the spec now, and "
        f"structure_file's docstring should stop saying it is not"
    )

    # The agentic operations are the other way round, and that is the contrast
    # worth keeping: their result and status DO declare the field, so
    # `AgenticExtractClient` carries no such caveat and must not grow one.
    result = _response_schemas("/api/v1/agentic-extract/{job_id}/result", "get")
    assert "ResultResponse" in _carriers(result), sorted(result)


def test_a_success_envelope_is_never_read_as_an_error(sample_file):
    """The fallback only fires where the envelope had nothing: a non-2xx that
    still carries one is read out of it, the way the released client did."""
    body = {"message": {"execution_status": "ERROR", "error": "bad input"}}
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(422, body)
        ours = _client(api_timeout=300).structure_file([sample_file])

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.post.return_value = _requests_response(422, body)
        theirs = _baseline_client(api_timeout=300).structure_file([sample_file])

    assert ours == theirs
    assert ours["error"] == "bad input"


def test_a_status_endpoint_without_an_execution_id_does_not_report_its_query():
    """The documented usage prints this exception straight to a log, and the
    query is the service's to shape."""
    with pytest.raises(APIDeploymentsClientException) as caught:
        _client().check_execution_status(
            "/deployment/api/testorg/testapi/?token=s3cret-signature"
        )
    assert "s3cret-signature" not in str(caught.value)
    assert "/deployment/api/testorg/testapi/" in str(caught.value)


def test_structure_file_closes_its_handles(sample_file):
    """The released client leaked these; closing them is invisible to
    callers."""
    opened = []
    real_open = open

    def tracking_open(*args, **kwargs):
        handle = real_open(*args, **kwargs)
        opened.append(handle)
        return handle

    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(200, {"message": {}})
        with patch("builtins.open", side_effect=tracking_open):
            _client().structure_file([sample_file])

    assert opened and all(handle.closed for handle in opened)


#: What the status endpoint answers with, in the shape it builds them: the
#: execution's state plus its per-file results, and 200 only once the execution
#: has completed -- an in-progress poll is a 422 carrying the same envelope. The
#: reason a failed execution carries lives in a file's own entry, not beside the
#: envelope, so none of these is read as a refused request.
STATUS_CASES = [
    ("completed", 200, {"status": "COMPLETED", "message": [{"file": "a.pdf"}]}),
    ("executing", 422, {"status": "EXECUTING", "message": None}),
    ("queued", 422, {"status": "QUEUED", "message": None}),
    (
        "error",
        422,
        {"status": "ERROR", "message": [{"file": "a.pdf", "error": "boom"}]},
    ),
    (
        "tool_not_found",
        500,
        {"status": "ERROR", "message": [{"file": "a.pdf", "error": "no such tool"}]},
    ),
]


@pytest.mark.parametrize(
    ("name", "status_code", "body"), STATUS_CASES, ids=[c[0] for c in STATUS_CASES]
)
def test_check_execution_status_returns_what_the_released_client_returned(
    name, status_code, body
):
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(status_code, body)
        ours = _client().check_execution_status(STATUS_ENDPOINT)

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.request.return_value = _requests_response(status_code, body)
        theirs = _baseline_client().check_execution_status(STATUS_ENDPOINT)

    assert ours == theirs


def test_check_execution_status_matches_on_a_non_json_body():
    with patch.object(APIDeploymentsClient, "_send") as mock_send:
        mock_send.return_value = _httpx_response(502, text="<html>gateway</html>")
        ours = _client().check_execution_status(STATUS_ENDPOINT)

    with patch.object(baseline, "requests") as mock_requests:
        mock_requests.request.return_value = _requests_response(
            502, text="<html>gateway</html>"
        )
        theirs = _baseline_client().check_execution_status(STATUS_ENDPOINT)

    assert ours == theirs


# --------------------------------------------------------------------------
# Construction and surface
# --------------------------------------------------------------------------


def _baseline_class_node():
    tree = ast.parse(BASELINE_PATH.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "APIDeploymentsClient":
            return node
    raise AssertionError("APIDeploymentsClient not found in the baseline")


def _baseline_init_params():
    """Constructor parameters and defaults, read out of the baseline source.

    Parsed rather than imported so the comparison is against the
    released text, not against whatever a shared import happened to
    bind.
    """
    for node in _baseline_class_node().body:
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            args = node.args.args[1:]
            defaults = [None] * (len(args) - len(node.args.defaults)) + [
                ast.literal_eval(d) for d in node.args.defaults
            ]
            return list(zip([a.arg for a in args], defaults))
    raise AssertionError("__init__ not found in the baseline")


def test_constructor_parameters_are_unchanged():
    """Names, order and defaults all matter: callers pass some positionally."""
    live = inspect.signature(APIDeploymentsClient.__init__).parameters
    live_params = [
        (name, None if p.default is inspect.Parameter.empty else p.default)
        for name, p in live.items()
        # Keyword-only parameters are excluded: they cannot be reached by any
        # existing call, so adding one leaves every released call shape intact.
        if name != "self" and p.kind is not p.KEYWORD_ONLY
    ]
    assert live_params == _baseline_init_params()


def test_public_methods_are_unchanged():
    baseline_methods = {
        node.name: node
        for node in _baseline_class_node().body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    }
    assert baseline_methods

    for name, node in baseline_methods.items():
        live = getattr(APIDeploymentsClient, name, None)
        assert live is not None, f"{name} disappeared from the client"
        # Keyword-only parameters are excluded: they cannot be reached by any
        # existing call, so adding one leaves every released call shape intact.
        live_args = [
            arg
            for arg, p in inspect.signature(live).parameters.items()
            if arg not in ("self", "cls") and p.kind is not p.KEYWORD_ONLY
        ]
        assert live_args == [a.arg for a in node.args.args[1:]], name


def test_class_attributes_are_unchanged():
    compared = 0
    for node in _baseline_class_node().body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            continue  # logger and friends: identity, not value
        for target in node.targets:
            assert getattr(APIDeploymentsClient, target.id) == value, target.id
            compared += 1
    # A parse that matches no node asserts nothing and still reports green.
    assert compared


def test_module_level_names_are_unchanged():
    import unstract.api_deployments.client as live

    tree = ast.parse(BASELINE_PATH.read_text())
    names = [
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    ]
    assert names
    for name in names:
        assert hasattr(live, name), name


#: What an install of this package puts on the path. A removal here is a
#: breaking change for anyone whose deploy runs the command or imports the
#: module, so it has to be made in the same diff that moves this list.
INSTALLED_CONSOLE_SCRIPTS: dict[str, str] = {}
INSTALLED_TOP_LEVEL_MODULES = {"unstract.api_deployments", "unstract.clone"}

#: What the released baseline's install put on the path. Everything the wheel
#: ships comes from ``src/unstract``, and this is smaller now.
BASELINE_CONSOLE_SCRIPTS = {"unstract": "unstract.cli:main"}


def test_the_packaging_surface_is_what_it_claims():
    """The wire behaviour above is all pinned against the baseline and stays
    green through a console script being deleted, which is the one published
    contract this change does break.

    Every entry under ``src/unstract`` counts, not just the packages: the build
    ships the directory whole, so a top-level module dropped beside them is
    installed as ``unstract.<name>`` without appearing as a package at all.
    """
    pyproject = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text()
    )
    assert pyproject["project"].get("scripts", {}) == INSTALLED_CONSOLE_SCRIPTS

    src = Path(__file__).parents[1] / "src" / "unstract"
    packaged = {
        f"unstract.{path.stem}"
        for path in src.iterdir()
        if path.name != "__pycache__"
        and (path.is_dir() or path.suffix in {".py", ".pyi"})
    }
    assert packaged == INSTALLED_TOP_LEVEL_MODULES

    for module in INSTALLED_TOP_LEVEL_MODULES:
        assert importlib.util.find_spec(module) is not None, module


def test_a_shrinking_packaging_surface_cannot_ship_as_a_patch():
    """The release workflow does not publish the version recorded here: it reads
    it as the last released one and applies the bump chosen at dispatch. So this
    still reads the baseline's version until a release runs, and once one does,
    a surface smaller than that baseline's cannot have been published as a patch
    over it.
    """
    assert set(BASELINE_CONSOLE_SCRIPTS) - set(INSTALLED_CONSOLE_SCRIPTS)

    ours = tuple(int(part) for part in api_deployments.__version__.split("."))
    theirs = tuple(int(part) for part in BASELINE_VERSION.split("."))
    assert ours >= theirs
    assert ours == theirs or ours[:2] > theirs[:2], api_deployments.__version__


def test_the_vendored_spec_is_the_revision_the_generator_pins():
    """The provenance pin is a comment, and a comment is enforced by nothing: a
    spec edited in place goes on claiming the upstream revision it is no longer
    a copy of, and the drift gate reports clean either way."""
    pinned = re.search(r"sha256 ([0-9a-f]{64})", GENERATOR_PATH.read_text())
    assert pinned, GENERATOR_PATH
    assert hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest() == pinned.group(1)


def test_every_declared_operation_is_wrapped():
    """A new spec operation shows up here as a failure, not as silence.

    Compared whole rather than after subtracting an exception list: an entry
    excusing an operation the spec no longer declares keeps passing forever, and
    nothing about a green run says the list is still describing anything.

    Three sets, unioned, because the spec serves three credentials: the
    deployment-key operations reached through `APIDeploymentsClient`, the
    platform-key ones through `PlatformKeyClient`, and the Agent-KV-key ones
    through `AgenticExtractClient`. The union keeps the whole comparison intact
    -- an operation belonging to none still fails here.
    """
    spec = json.loads(SPEC_PATH.read_text())
    declared = {
        operation["operationId"]
        for path in spec["paths"].values()
        for method, operation in path.items()
        if method in {"get", "post", "put", "patch", "delete"}
    }
    assert declared == WRAPPED_OPERATIONS | PLATFORM_OPERATIONS | AGENTIC_OPERATIONS


def test_the_baseline_is_the_released_client_unmodified():
    # A digest, not a version string in a comment: an edited baseline can claim
    # any provenance it likes, and every parity test here would still pass.
    assert BASELINE_PATH.name == f"client_{BASELINE_VERSION.replace('.', '_')}.py"
    assert hashlib.sha256(BASELINE_PATH.read_bytes()).hexdigest() == BASELINE_SHA256


# --------------------------------------------------------------------------- #
# The platform-key facade
# --------------------------------------------------------------------------- #

#: Every error status each platform operation declares, and the shape it carries.
#: A bodyless status maps to None -- the spec declares a 500 with no content on
#: both, so there is nothing for a caller to parse and nothing to assert a reason
#: from. Kept explicit rather than derived so a spec that starts declaring a body
#: there fails here instead of silently gaining an unread branch.
PLATFORM_ERROR_STATUSES = {
    "whoami": {401: "PlatformKeyError", 500: None},
    "list_deployments": {
        400: "ErrorResponse",
        401: "PlatformKeyError",
        403: "PlatformKeyError",
        500: None,
    },
}


def _platform_declared(operation_id: str) -> dict[int, str | None]:
    """``{status: schema name or None}`` for one platform operation.

    Separate from `_declared_responses` because that one indexes `content`
    unconditionally and these operations declare a bodyless 500.
    """
    spec = json.loads(SPEC_PATH.read_text())
    for path in spec["paths"].values():
        for method, operation in path.items():
            if method != "get" or operation.get("operationId") != operation_id:
                continue
            out: dict[int, str | None] = {}
            for code, body in operation["responses"].items():
                ref = (
                    body.get("content", {})
                    .get("application/json", {})
                    .get("schema", {})
                    .get("$ref", "")
                )
                out[int(code)] = ref.split("/")[-1] or None
            return out
    raise AssertionError(f"{operation_id} not declared in the spec")


def _deployment_page() -> dict:
    """One page of the listing, with every field `APIDeploymentSummary` requires.

    Shared so the facade test and the generated-model tests read the same body:
    a row that satisfies one and not the other would prove nothing about either.
    """
    return {
        "count": 1,
        "next": None,
        "previous": None,
        "results": [
            {
                "id": "11111111-1111-1111-1111-111111111111",
                "api_name": "invoice-parser",
                "display_name": "Invoice Parser",
                "description": "",
                "is_active": True,
                "api_endpoint": (
                    "https://example.unstract.com/deployment/api/org-a/invoice-parser/"
                ),
                "workflow": "22222222-2222-2222-2222-222222222222",
                "workflow_name": "wf",
                "created_by": 1,
                "created_by_email": "a@b.c",
                "co_owners_count": 0,
                "is_owner": True,
                "owner_emails": ["a@b.c"],
                "last_run_time": None,
                "run_count": 0,
                "last_5_run_statuses": [],
            }
        ],
    }


def _identity_body() -> dict:
    """The identity body `whoami` answers with, in the shape the spec declares."""
    return {
        "organization_id": "org-a",
        "organization_name": "Org A",
        "permission": "read",
        "key_name": "cli-key",
    }


@contextmanager
def caplog_at_error():
    """Collect this client's own ERROR records.

    `PlatformKeyClient` configures its logger itself, so the level and handlers
    are not the ones `caplog` attaches to the root.
    """
    records = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Collect()
    logger = logging.getLogger(f"{PlatformKeyClient.__module__}.PlatformKeyClient")
    logger.addHandler(handler)
    try:
        yield records
    finally:
        logger.removeHandler(handler)


def _platform_client(**kwargs):
    kwargs.setdefault("base_url", "https://example.unstract.com")
    kwargs.setdefault("api_key", "pk-test")
    kwargs.setdefault("logging_level", "ERROR")
    # Retries off by default: the error statuses exercised below include ones
    # the client retries, and the backoff is real time.
    kwargs.setdefault("max_retries", 0)
    return PlatformKeyClient(**kwargs)


@contextmanager
def _platform_reply(status_code, json_data):
    """Answer the next generated request with this response.

    Patched at `get_httpx_client`, the lowest seam the facade owns, so the URL
    the generated `_get_kwargs` built and the header `_send` attached are both
    real and observable on `transport.request`.

    It does **not** exercise the generated `_parse_response` or the response
    models: `PlatformKeyClient` reads the body itself, deliberately, because
    those parsers raise on an error body the spec did not declare. Their
    coverage is `test_the_generated_platform_models_read_the_bodies_the_server_sends`
    and `test_the_generated_platform_parsers_read_a_declared_response`.
    """
    transport = MagicMock()
    transport.request.return_value = _httpx_response(status_code, json_data)
    with patch.object(AuthenticatedClient, "get_httpx_client", return_value=transport):
        yield transport


#: How each platform operation is reached on the facade. Kept beside the
#: manifest and asserted against it: dispatching on a name meant an operation
#: with no method behind it could be listed and silently never called.
PLATFORM_CALLS = {
    "whoami": lambda client: client.whoami(),
    "list_deployments": lambda client: client.list_deployments("org-a"),
}


def test_every_platform_operation_has_a_method_behind_it():
    assert set(PLATFORM_CALLS) == PLATFORM_OPERATIONS
    assert not (WRAPPED_OPERATIONS & PLATFORM_OPERATIONS)


@pytest.mark.parametrize("operation", sorted(PLATFORM_OPERATIONS))
def test_the_platform_operations_declare_the_statuses_pinned_here(operation):
    """The spec is the source; this manifest is the pin. A status the spec adds
    or drops arrives as a failure rather than as an unread branch."""
    declared = _platform_declared(operation)
    errors = {code: schema for code, schema in declared.items() if code != 200}
    assert errors == PLATFORM_ERROR_STATUSES[operation], operation


@pytest.mark.parametrize("operation", sorted(PLATFORM_OPERATIONS))
def test_every_platform_error_status_is_reported_with_its_reason(operation):
    """A refusal has to reach the caller as an exception naming the reason.

    `raise_on_unexpected_status` is off on the shared transport, so a non-2xx
    arrives as an ordinary response; without the facade's own check a 401 would
    read as an empty result rather than a rejected key.
    """
    for status_code, schema in PLATFORM_ERROR_STATUSES[operation].items():
        body, expected = _body_for(schema) if schema else (None, "")
        with _platform_reply(status_code, body):
            with pytest.raises(APIDeploymentsClientException) as caught:
                PLATFORM_CALLS[operation](_platform_client())
        message = str(caught.value)
        assert str(status_code) in message, (operation, status_code)
        if expected:
            assert expected in message, (operation, status_code, schema)


def test_whoami_returns_the_four_fields_the_spec_declares():
    """The organisation is read from the key server-side, so this is the call
    that turns a bare key into the `org_id` every other operation needs."""
    with _platform_reply(200, _identity_body()) as transport:
        result = _platform_client().whoami()

    assert result == _identity_body()
    # Issued through `_send`, which passes method and url positionally the way
    # the sibling client does.
    method, url = transport.request.call_args.args[:2]
    assert method == "get", method
    # No organisation segment: putting one there would defeat the point.
    assert url.endswith("/api/v1/unstract/whoami/"), url
    sent = transport.request.call_args.kwargs["headers"]["Authorization"]
    assert sent == "Bearer pk-test", sent


def test_list_deployments_sends_the_organisation_and_reads_the_page():
    page = _deployment_page()
    with _platform_reply(200, page) as transport:
        result = _platform_client().list_deployments("org-a", api_name="invoice-parser")

    assert result["count"] == 1
    assert result["results"][0]["api_name"] == "invoice-parser"
    url = transport.request.call_args.args[1]
    assert "/org-a/" in url, url
    assert transport.request.call_args.kwargs["params"]["api_name"] == "invoice-parser"


def test_a_missing_platform_key_is_refused_at_construction():
    """Rather than at the first call, where it would look like a server refusal."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(APIDeploymentsClientException) as caught:
            PlatformKeyClient(base_url="https://example.unstract.com")
    assert "UNSTRACT_PLATFORM_KEY" in str(caught.value)


def test_the_platform_key_is_taken_from_the_environment_when_unset():
    with patch.dict(os.environ, {"UNSTRACT_PLATFORM_KEY": "pk-from-env"}, clear=True):
        client = PlatformKeyClient(base_url="https://example.unstract.com")
    assert client.api_key == "pk-from-env"


def test_a_base_url_without_a_host_is_refused():
    with pytest.raises(APIDeploymentsClientException):
        _platform_client(base_url="not-a-url")


@pytest.mark.parametrize(
    ("label", "body_text"),
    [
        ("gateway_html", "<html><body>401 Unauthorized</body></html>"),
        ("drf_shaped", '{"detail": "Invalid token."}'),
        ("empty", ""),
    ],
)
def test_an_error_body_the_model_cannot_parse_is_still_reported(label, body_text):
    """The generated `_parse_response` builds `PlatformKeyError.from_dict(...)`
    on a 401 with no guard: HTML raises `JSONDecodeError` and a DRF-shaped body
    raises `KeyError: 'message'`, both out of the parser and before the facade
    sees the response. Reading the body directly is what keeps a refused key a
    reported refusal rather than a crash.
    """
    transport = MagicMock()
    transport.request.return_value = httpx.Response(401, text=body_text)
    with patch.object(AuthenticatedClient, "get_httpx_client", return_value=transport):
        with pytest.raises(APIDeploymentsClientException) as caught:
            _platform_client().whoami()
    assert "401" in str(caught.value), label


def test_a_transport_failure_arrives_as_the_requests_exception(monkeypatch):
    """`APIDeploymentsClient` routes every request through
    `_translate_transport_errors` so callers catch the `requests` classes they
    document. Calling the generated `sync_detailed` directly would let raw
    `httpx.ConnectError` escape, contradicting the module docstring.
    """
    transport = MagicMock()
    transport.request.side_effect = httpx.ConnectError("nope")
    with patch.object(AuthenticatedClient, "get_httpx_client", return_value=transport):
        with pytest.raises(ConnectionError):
            _platform_client().whoami()


def test_the_platform_key_is_read_per_request_not_captured():
    """`AuthenticatedClient` bakes its auth header on first use, so a key
    reassigned after the transport was built would silently keep sending the
    old one. `_send` sets the header per call for exactly this reason.
    """
    identity = {
        "organization_id": "org-a",
        "organization_name": "Org A",
        "permission": "read",
        "key_name": "k",
    }
    client = _platform_client(api_key="pk-first")
    transport = MagicMock()
    transport.request.return_value = _httpx_response(200, identity)
    with patch.object(AuthenticatedClient, "get_httpx_client", return_value=transport):
        client.whoami()
        first = transport.request.call_args.kwargs["headers"]["Authorization"]
        client.api_key = "pk-second"
        client.whoami()
        second = transport.request.call_args.kwargs["headers"]["Authorization"]

    assert first == "Bearer pk-first"
    assert second == "Bearer pk-second"


def test_close_releases_the_pool_and_the_next_call_rebuilds_it():
    """Nothing else releases the transport's sockets, and the CLI builds one
    client per job."""
    client = _platform_client()
    inner = MagicMock()
    with patch.object(AuthenticatedClient, "get_httpx_client", return_value=inner):
        assert client._transport is not None
        client.close()
        inner.close.assert_called_once()
    assert client._transport_client is None
    # Safe twice, and idempotent.
    client.close()


def test_the_platform_client_is_a_context_manager():
    with patch.object(
        AuthenticatedClient, "get_httpx_client", return_value=MagicMock()
    ):
        with _platform_client() as client:
            assert client._transport is not None
        assert client._transport_client is None


def test_both_clients_are_reachable_from_the_package_root():
    """A class only importable from the private module is not a published
    surface, and the sibling is re-exported."""
    from unstract import api_deployments as pkg

    assert pkg.PlatformKeyClient is PlatformKeyClient
    assert pkg.APIDeploymentsClient is APIDeploymentsClient

    # The models these operations answer with, so a caller can type a response
    # without importing from the generated tree.
    assert pkg.WhoAmIResponse is WhoAmIResponse
    assert pkg.PaginatedAPIDeploymentSummaryList is PaginatedAPIDeploymentSummaryList
    assert issubclass(pkg.APIDeploymentError, pkg.UnstractError)
    assert issubclass(pkg.PlatformClientError, pkg.UnstractError)


def test_the_generated_platform_models_read_the_bodies_the_server_sends():
    """`PlatformKeyClient` reads bodies itself, so nothing else here would
    notice a generated model that silently lost a field. They are still public
    surface for anyone importing them, and the parity tests above cover only the
    deployment models.
    """
    from unstract.api_deployments._sdk_docstudio.models import (
        APIDeploymentSummary,
        PaginatedAPIDeploymentSummaryList,
        PlatformKeyError,
        WhoAmIResponse,
    )

    # Only the `Literal` alias is re-exported from `models`; the value set and
    # the validator live in the submodule.
    from unstract.api_deployments._sdk_docstudio.models.api_key_permission import (
        API_KEY_PERMISSION_VALUES,
        check_api_key_permission,
    )

    identity = WhoAmIResponse.from_dict(
        {
            "organization_id": "org-a",
            "organization_name": "Org A",
            "permission": "read",
            "key_name": "cli-key",
        }
    )
    assert identity.organization_id == "org-a"
    assert identity.organization_name == "Org A"
    assert identity.key_name == "cli-key"
    # The spec declares this a ChoiceField, and this generator renders such a
    # field as a `Literal` alias plus a validator -- not an Enum class. So the
    # value stays a plain string and the tier names are pinned separately.
    assert identity.permission == "read"
    assert API_KEY_PERMISSION_VALUES == {"read", "read_write", "full_access"}
    assert check_api_key_permission("read_write") == "read_write"
    with pytest.raises(TypeError):
        check_api_key_permission("superuser")
    assert not identity.additional_properties

    # The middleware's own shape: a bare message, never the handler envelope.
    refusal = PlatformKeyError.from_dict({"message": "the reason"})
    assert refusal.message == "the reason"

    page = PaginatedAPIDeploymentSummaryList.from_dict(_deployment_page())
    assert page.count == 1
    assert page.next_ is None
    row = page.results[0]
    assert isinstance(row, APIDeploymentSummary)
    assert row.api_name == "invoice-parser"
    assert row.is_active is True


def test_the_generated_platform_parsers_read_a_declared_response():
    """The parsers are what a caller reaching for `sync_detailed` gets, and this
    PR generated two of them. Exercised directly rather than through the facade,
    which reads the body itself.
    """
    from unstract.api_deployments._sdk_docstudio.api.deployment import list_deployments
    from unstract.api_deployments._sdk_docstudio.api.identity import whoami
    from unstract.api_deployments._sdk_docstudio.models import (
        PaginatedAPIDeploymentSummaryList,
        PlatformKeyError,
        WhoAmIResponse,
    )

    identity_body = {
        "organization_id": "org-a",
        "organization_name": "Org A",
        "permission": "read_write",
        "key_name": "k",
    }
    client = AuthenticatedClient(base_url="https://example.unstract.com", token="pk")

    parsed = whoami._parse_response(
        client=client, response=_httpx_response(200, identity_body)
    )
    assert isinstance(parsed, WhoAmIResponse)
    assert parsed.organization_id == "org-a"

    refused = whoami._parse_response(
        client=client, response=_httpx_response(401, {"message": "nope"})
    )
    assert isinstance(refused, PlatformKeyError)
    assert refused.message == "nope"

    listing = list_deployments._parse_response(
        client=client, response=_httpx_response(200, _deployment_page())
    )
    assert isinstance(listing, PaginatedAPIDeploymentSummaryList)
    assert listing.results[0].api_name == "invoice-parser"


def test_the_generated_parsers_raise_on_an_undeclared_error_body():
    """The reason `PlatformKeyClient` does not use them. `from_dict` indexes
    required keys with no default and `response.json()` is unguarded, so a
    gateway's HTML 401 or a DRF-shaped body reaches a caller of `sync_detailed`
    as an exception rather than a refusal. Pinned so the facade's decision to
    read the body itself stays justified rather than looking arbitrary.
    """
    from unstract.api_deployments._sdk_docstudio.api.identity import whoami

    client = AuthenticatedClient(base_url="https://example.unstract.com", token="pk")

    with pytest.raises(ValueError):
        whoami._parse_response(
            client=client, response=httpx.Response(401, text="<html>401</html>")
        )
    with pytest.raises(KeyError):
        whoami._parse_response(
            client=client, response=_httpx_response(401, {"detail": "Invalid token."})
        )


def test_the_generated_request_builders_still_return_what_the_facade_splats():
    """The facade builds requests from the generated `_get_kwargs`, which is
    private to the generator. A generator upgrade that renames it or changes
    the keys it returns has to fail here rather than at a customer's call."""
    from unstract.api_deployments._sdk_docstudio.api.deployment import (
        list_deployments as list_deployments_op,
    )
    from unstract.api_deployments._sdk_docstudio.api.identity import (
        whoami as whoami_op,
    )

    identity_kwargs = whoami_op._get_kwargs()
    assert identity_kwargs["method"] == "get"
    assert identity_kwargs["url"] == "/api/v1/unstract/whoami/"

    listing_kwargs = list_deployments_op._get_kwargs("org-a", api_name="x")
    assert listing_kwargs["method"] == "get"
    assert "/org-a/" in listing_kwargs["url"]
    assert listing_kwargs["params"] == {"api_name": "x"}
    # Unset parameters are dropped rather than sent as a sentinel.
    assert list_deployments_op._get_kwargs("org-a")["params"] == {}


def test_a_platform_request_carries_the_current_key_over_a_real_transport():
    """Asserted on the request as httpx composed it, not on a mock's recorded
    kwargs: `AuthenticatedClient` bakes a header of its own at construction, so
    which one wins is httpx's merge behaviour rather than this client's."""
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=_identity_body())

    client = _platform_client()
    transport = client._transport
    transport.get_httpx_client()._transport = httpx.MockTransport(handler)

    client.whoami()
    assert seen[-1].headers["Authorization"] == "Bearer pk-test"

    client.api_key = "pk-rotated"
    client.whoami()
    assert seen[-1].headers["Authorization"] == "Bearer pk-rotated"
    assert str(seen[-1].url).endswith("/api/v1/unstract/whoami/")


def test_closing_the_platform_client_releases_the_pool_and_the_next_call_rebuilds():
    """The mock-based check cannot see a pool that was dropped rather than
    closed, nor that the rebuild path still works."""
    client = _platform_client()
    httpx_client = client._transport.get_httpx_client()
    client.close()
    assert httpx_client.is_closed
    assert client._transport_client is None
    client.close()
    assert client._transport.get_httpx_client() is not httpx_client
    client.close()


def test_the_platform_transport_is_built_once_under_contention():
    """Both the wrapper and the pool inside it are built under the lock; a pool
    built twice leaves one holding sockets that nothing closes."""
    client = _platform_client()
    barrier = threading.Barrier(8)
    seen = []

    def build():
        barrier.wait()
        seen.append(client._transport)

    threads = [threading.Thread(target=build) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len({id(transport) for transport in seen}) == 1
    client.close()


def test_the_platform_client_retries_a_retryable_status():
    """Two idempotent GETs, and the README promises those are always retried.
    Without this the sibling retries and this client does not."""
    replies = [
        _httpx_response(503, None),
        _httpx_response(503, None),
        _httpx_response(200, _identity_body()),
    ]
    transport = MagicMock()
    transport.request.side_effect = replies
    with patch.object(AuthenticatedClient, "get_httpx_client", return_value=transport):
        result = _platform_client(max_retries=2, initial_delay=0.01).whoami()

    assert result == _identity_body()
    assert transport.request.call_count == 3


def test_the_platform_transport_uses_the_settings_it_was_given():
    """A dropped `verify_ssl` disables certificate checking silently."""
    client = _platform_client(transport_timeout=7.5, verify=False)
    httpx_client = client._transport.get_httpx_client()
    assert httpx_client.timeout.connect == 7.5
    assert client._transport_client._verify_ssl is False
    client.close()


def test_a_json_body_that_is_not_an_object_is_refused():
    """Nothing else checks the shape, so a bare list would reach the caller as
    a `dict` and fail on their first subscript instead of here."""
    with _platform_reply(200, [{"id": 1}]):
        with pytest.raises(APIDeploymentsClientException) as caught:
            _platform_client().list_deployments("org-a")
    assert "list" in str(caught.value)


def test_a_2xx_body_that_is_not_json_reports_what_arrived():
    """An SSO or maintenance page answering 200 is the everyday cause, and the
    status alone does not distinguish it from a wrong host."""
    response = httpx.Response(
        200,
        text="<html>login</html>",
        headers={"content-type": "text/html"},
        request=httpx.Request("GET", "https://example.unstract.com/"),
    )
    transport = MagicMock()
    transport.request.return_value = response
    with patch.object(AuthenticatedClient, "get_httpx_client", return_value=transport):
        with pytest.raises(APIDeploymentsClientException) as caught:
            _platform_client().whoami()
    message = str(caught.value)
    assert "text/html" in message
    assert "login" in message


def test_an_unfiltered_listing_sends_no_filters_at_all():
    """The builder renders `workflow` with `str()` before it drops the
    parameters that are None, so a None default reaches the server as the
    literal string "None" -- a filter matching no workflow, on every otherwise
    unfiltered call."""
    with _platform_reply(200, _deployment_page()) as transport:
        _platform_client().list_deployments("org-a")

    assert transport.request.call_args.kwargs["params"] == {}

    with _platform_reply(200, _deployment_page()) as transport:
        _platform_client().list_deployments(
            "org-a", workflow="22222222-2222-2222-2222-222222222222"
        )

    params = transport.request.call_args.kwargs["params"]
    assert params == {"workflow": "22222222-2222-2222-2222-222222222222"}


def test_a_close_during_a_call_arrives_as_the_documented_exception():
    """httpx answers a send on a closed client with a bare RuntimeError, which
    is not in the subtree the translator covers. A caller catching the
    documented `requests` classes would not catch it."""
    client = _platform_client()
    httpx_client = client._transport.get_httpx_client()

    def close_then_send(*args, **kwargs):
        httpx_client.close()
        return original(*args, **kwargs)

    original = httpx_client.request
    with patch.object(httpx_client, "request", side_effect=close_then_send):
        with pytest.raises(ConnectionError):
            client.whoami()


def test_an_unreadable_body_is_bounded_in_the_log_as_well_as_the_error():
    """The error truncates it and the log did not, so the default level was the
    wider disclosure of the two."""
    body = "x" * 4000
    response = httpx.Response(
        200,
        text=body,
        headers={"content-type": "text/plain"},
        request=httpx.Request("GET", "https://example.unstract.com/"),
    )
    transport = MagicMock()
    transport.request.return_value = response
    with caplog_at_error() as records:
        with patch.object(
            AuthenticatedClient, "get_httpx_client", return_value=transport
        ):
            with pytest.raises(APIDeploymentsClientException):
                _platform_client().whoami()

    logged = "".join(record.getMessage() for record in records)
    assert "x" in logged
    assert len(logged) < len(body)


def test_a_whitespace_organisation_is_refused_before_the_request():
    """It is not empty, so the emptiness check passed it, and `quote` then
    encoded it into the path as %20 segments."""
    with pytest.raises(APIDeploymentsClientException) as caught:
        _platform_client().list_deployments("   ")
    assert "whoami()" in str(caught.value)


def test_an_empty_organisation_is_refused_before_the_request():
    """An empty segment builds a path the router answers for something else."""
    with pytest.raises(APIDeploymentsClientException) as caught:
        _platform_client().list_deployments("")
    assert "whoami()" in str(caught.value)


def test_a_path_on_the_base_url_is_discarded_and_the_drop_is_reported(caplog):
    """Discarding it is deliberate -- these operations carry their own paths, and
    a pasted deployment URL would otherwise build one no deployment serves. But
    an install served under a path prefix becomes unreachable that way, and a
    bare 404 from the proxy does not say so."""
    client = _platform_client(
        base_url="https://example.unstract.com/deployment/api/x/y/"
    )
    assert client.base_url == "https://example.unstract.com"

    with caplog.at_level(logging.WARNING):
        _platform_client(
            base_url="https://internal.corp/unstract/", logging_level="WARNING"
        )
    assert "/unstract/" in caplog.text


def test_the_published_exception_name_still_catches_both_clients():
    """It is the name callers already catch, so it has to stay the widest one."""
    assert APIDeploymentsClientException is UnstractError
    assert issubclass(APIDeploymentError, UnstractError)
    assert issubclass(PlatformClientError, UnstractError)

    with _platform_reply(401, {"message": "bad key"}):
        with pytest.raises(APIDeploymentsClientException):
            _platform_client().whoami()

    with pytest.raises(APIDeploymentsClientException):
        _client(api_url="https://example.com/").check_execution_status("")


def test_the_exception_carries_its_message():
    """The released class accepted a message and dropped it, leaving `str()`
    working only through `BaseException.args`."""
    error = UnstractError("something went wrong")
    assert str(error) == "something went wrong"
    assert error.args == ("something went wrong",)


def test_the_two_clients_do_not_share_a_logger():
    """`APIDeploymentsClient.logger` is the module logger. Levelling that one
    from here would re-level a live instance of the sibling, turning its debug
    output -- which includes response bodies -- on or off as a side effect."""
    deployment = _client(logging_level="DEBUG")
    assert deployment.logger.level == logging.DEBUG

    platform = _platform_client(logging_level="ERROR")
    assert platform.logger is not deployment.logger
    assert deployment.logger.level == logging.DEBUG
    assert platform.logger.level == logging.ERROR
