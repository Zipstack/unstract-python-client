"""`AgenticExtractClient` — the facade over the generated agentic operations.

Two things here are not style, and are the reason this file exists rather than a
few cases appended to `test_compat.py`:

- **The generated model materialises the spec's declared defaults.** A bare
  `AgenticExtractSubmit(extractors=...)` sends `hitl_queue_name=""` and
  `hitl_packet_id=""` as real multipart parts, and the server declares both
  `allow_blank=False` -- so a submit built that way is a 400 every time. The
  facade omits them, and `test_an_unset_optional_is_not_sent` is what keeps it
  omitting them.
- **`to_multipart` sends values through `str()`.** A dict reaches the wire as its
  Python repr, `{'a': 1}`, which is not JSON and which the server cannot parse.
  The facade JSON-encodes those fields itself.

Both were measured against the generated code, not inferred: see
`test_the_generated_model_would_send_a_blank_hitl_queue_name`, which pins the
generator behaviour the facade is working around, so the workaround can be
removed when the generator stops needing it.
"""

import json
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
import pytest

from unstract.api_deployments._sdk_docstudio.models.agentic_extract_submit import (
    AgenticExtractSubmit,
)
from unstract.api_deployments._sdk_docstudio.types import UNSET, File
from unstract.api_deployments.client import (
    AGENTIC_EXTRACT_TERMINAL_STATUSES,
    AgenticExtractClient,
    AgenticExtractError,
    AgenticExtractQueueTimeout,
    UnstractError,
)

BASE_URL = "https://us-central.unstract.com"
JOB_ID = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"


def _client(**kwargs):
    kwargs.setdefault("base_url", BASE_URL)
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("logging_level", "ERROR")
    kwargs.setdefault("max_retries", 0)
    return AgenticExtractClient(**kwargs)


def _response(status_code=200, json_data=None, text=None):
    if text is not None:
        return httpx.Response(status_code, text=text)
    return httpx.Response(status_code, json=json_data if json_data is not None else {})


def _sent(method_name, *args, status_code=200, json_data=None, text=None, **kwargs):
    """Call one method with the transport mocked, and return what it sent.

    Returns `(captured_kwargs, result)`. Patching `_send` rather than the
    network keeps the retry policy, the auth header and the URL building in the
    path under test -- a mock one layer up would test none of them.
    """
    captured = {}
    client = _client()

    def _fake(method, url, **send_kwargs):
        captured.update(method=method, url=url, **send_kwargs)
        return _response(status_code, json_data, text)

    with patch.object(AgenticExtractClient, "_send", side_effect=_fake):
        result = getattr(client, method_name)(*args, **kwargs)
    return captured, result


def _parts(captured):
    """The multipart field names sent, in order."""
    return [name for name, _ in captured.get("files") or []]


def _part(captured, name):
    """One multipart field's value, decoded."""
    for field, value in captured.get("files") or []:
        if field == name:
            payload = value[1]
            return payload.decode() if isinstance(payload, bytes) else payload
    raise AssertionError(f"{name!r} was not sent; sent {_parts(captured)}")


# --------------------------------------------------------------------------- #
# The generator behaviour the facade works around
# --------------------------------------------------------------------------- #


def test_the_generated_model_would_send_a_blank_hitl_queue_name():
    """Pins the generator behaviour, so the workaround has a reason on record.

    `hitl_queue_name` and `hitl_packet_id` are declared `default: ''` in the
    spec -- which is the SERVER's default, correctly described -- and the
    generator turns a declared default into a value it always sends. The server
    declares both `allow_blank=False`, so what the model sends unprompted is
    rejected. When a generator upgrade stops doing this, this test fails and the
    facade's omission can be simplified away.
    """
    bare = AgenticExtractSubmit(extractors='["kv"]')
    names = [name for name, _ in bare.to_multipart()]
    assert "hitl_queue_name" in names
    assert "hitl_packet_id" in names
    # And UNSET is the escape the facade uses.
    with_unset = AgenticExtractSubmit(
        extractors='["kv"]', hitl_queue_name=UNSET, hitl_packet_id=UNSET
    )
    sent = [name for name, _ in with_unset.to_multipart()]
    assert "hitl_queue_name" not in sent
    assert "hitl_packet_id" not in sent


def test_the_generated_model_would_send_a_dict_as_a_python_repr():
    """The other half of the same problem: `to_multipart` calls `str()`.

    `{'a': 1}` is not JSON -- single quotes -- so a server parsing the part as
    JSON rejects it. Pinned for the same reason as above.
    """
    model = AgenticExtractSubmit(extractors='["kv"]', custom_data={"a": 1})
    value = next(v for n, v in model.to_multipart() if n == "custom_data")[1]
    assert value == b"{'a': 1}"
    with pytest.raises(json.JSONDecodeError):
        json.loads(value)


# --------------------------------------------------------------------------- #
# submit
# --------------------------------------------------------------------------- #


def test_an_unset_optional_is_not_sent(tmp_path):
    """The facade's answer to both tests above, at the level that matters."""
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent("submit", ["kv"], files=str(document))
    assert "hitl_queue_name" not in _parts(captured)
    assert "hitl_packet_id" not in _parts(captured)
    assert "custom_data" not in _parts(captured)
    # `page_start`, `timeout` and `extraction_priority` are materialised by the
    # model too, and are omitted by the same rule -- asserted because they are
    # harmless (they equal the server's own defaults), so nothing else would
    # notice them coming back.
    assert "page_start" not in _parts(captured)
    assert "timeout" not in _parts(captured)
    assert "extraction_priority" not in _parts(captured)
    assert _parts(captured) == ["extractors", "file"]


def test_the_extraction_priority_is_sent_only_when_the_caller_sets_it(tmp_path):
    """New in the spec with `default: "text"`, so it materialises like the rest.

    Sending the server's own default on every submit pins it: a later change to
    what `text` means, or to which priority is default, would never reach a
    caller of this client. The sibling above asserts the unset half.
    """
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent(
        "submit", ["kv"], files=str(document), extraction_priority="image"
    )
    assert _part(captured, "extraction_priority") == "image"


def test_a_set_optional_is_sent(tmp_path):
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent(
        "submit",
        ["kv"],
        files=str(document),
        hitl_queue_name="review",
        page_start=2,
        page_end=5,
        timeout=30,
        tags=["x", "y"],
        webhook_url="https://example.com/hook",
    )
    assert _part(captured, "hitl_queue_name") == "review"
    assert _part(captured, "page_start") == "2"
    assert _part(captured, "page_end") == "5"
    assert _part(captured, "timeout") == "30"
    assert _part(captured, "webhook_url") == "https://example.com/hook"
    assert [v for n, v in captured["files"] if n == "tags"] == [
        (None, b"x", "text/plain"),
        (None, b"y", "text/plain"),
    ]


def test_a_json_field_is_sent_as_json(tmp_path):
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent(
        "submit",
        ["kv"],
        files=str(document),
        custom_data={"invoice": "A-1", "n": 2},
        hitl_rules={"all": [{"field": "total", "op": "gt", "value": 10}]},
    )
    # Parsed back, not string-compared: the assertion is that the server can
    # read it, not that the keys came out in a particular order.
    assert json.loads(_part(captured, "custom_data")) == {"invoice": "A-1", "n": 2}
    assert json.loads(_part(captured, "hitl_rules")) == {
        "all": [{"field": "total", "op": "gt", "value": 10}]
    }


def test_a_json_field_already_a_string_is_passed_through(tmp_path):
    """A caller who encoded it themselves must not get it double-encoded."""
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent(
        "submit", ["kv"], files=str(document), custom_data='{"invoice": "A-1"}'
    )
    assert json.loads(_part(captured, "custom_data")) == {"invoice": "A-1"}


def test_extractors_is_json_encoded_from_a_list(tmp_path):
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent("submit", ["kv", "classify"], files=str(document))
    assert json.loads(_part(captured, "extractors")) == ["kv", "classify"]


def test_extractors_as_a_string_is_sent_verbatim(tmp_path):
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent("submit", '["kv"]', files=str(document))
    assert _part(captured, "extractors") == '["kv"]'


def test_one_document_is_sent_as_file_and_several_as_files(tmp_path):
    """Which part name is used decides the RESPONSE shape, not just the request.

    A single-document submit answers with a bare job handle; a `files` submit
    answers with a batch handle. Routing one document through `files` would
    change what `submit` returns for the commonest case.
    """
    first = tmp_path / "a.pdf"
    first.write_bytes(b"%PDF-1.4")
    second = tmp_path / "b.pdf"
    second.write_bytes(b"%PDF-1.4")

    captured, _ = _sent("submit", ["kv"], files=[str(first)])
    assert _parts(captured) == ["extractors", "file"]

    captured, _ = _sent("submit", ["kv"], files=[str(first), str(second)])
    assert _parts(captured) == ["extractors", "files", "files"]


def test_presigned_urls_submit_with_no_file_part(tmp_path):
    captured, _ = _sent(
        "submit",
        ["kv"],
        presigned_urls=["https://bucket.s3.amazonaws.com/a.pdf?X-Amz-Signature=x"],
    )
    assert _parts(captured) == ["extractors", "presigned_urls"]
    assert "file" not in _parts(captured)


def test_a_file_like_keeps_only_its_basename(tmp_path):
    """`ntpath.basename`, so a Windows path does not become the filename.

    Matches `APIDeploymentsClient`, which strips the same way for the same
    reason -- `os.path.basename` on POSIX leaves `C:\\docs\\a.pdf` intact.
    """
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent("submit", ["kv"], files=str(document))
    name = next(v for n, v in captured["files"] if n == "file")[0]
    assert name == "a.pdf"


def test_a_File_the_caller_built_is_used_as_is():
    import io

    handle = io.BytesIO(b"%PDF-1.4")
    given = File(payload=handle, file_name="named.pdf", mime_type="application/pdf")
    captured, _ = _sent("submit", ["kv"], files=given)
    assert next(v for n, v in captured["files"] if n == "file") == (
        "named.pdf",
        handle,
        "application/pdf",
    )


def test_the_submit_url_keeps_its_trailing_slash(tmp_path):
    """A slashless POST 301s, httpx re-issues it as GET, and submit answers 405.

    `follow_redirects=True` on the shared transport is what makes that silent
    rather than an error, so the slash is load-bearing.
    """
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent("submit", ["kv"], files=str(document))
    assert captured["url"] == "/api/v1/agentic-extract/"
    assert captured["method"] == "post"


def test_the_shaping_flags_go_on_the_query_not_the_body(tmp_path):
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.4")
    captured, _ = _sent(
        "submit",
        ["kv"],
        files=str(document),
        include_extracted_text=True,
        include_metadata=False,
    )
    assert captured["params"] == {
        "include_extracted_text": True,
        "include_metadata": False,
    }
    assert "include_extracted_text" not in _parts(captured)


# --------------------------------------------------------------------------- #
# The read operations
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "method,expected_url,expected_verb",
    [
        ("status", f"/api/v1/agentic-extract/{JOB_ID}", "get"),
        ("result", f"/api/v1/agentic-extract/{JOB_ID}/result", "get"),
        ("logs", f"/api/v1/agentic-extract/{JOB_ID}/logs", "get"),
        ("cancel", f"/api/v1/agentic-extract/{JOB_ID}/cancel", "post"),
        ("delete", f"/api/v1/agentic-extract/{JOB_ID}", "delete"),
    ],
)
def test_each_operation_addresses_its_own_route(method, expected_url, expected_verb):
    captured, _ = _sent(method, JOB_ID)
    assert captured["url"] == expected_url
    assert captured["method"] == expected_verb


def test_the_batch_route_takes_the_batch_id():
    batch_id = str(uuid4())
    captured, _ = _sent("batch_status", batch_id)
    assert captured["url"] == f"/api/v1/agentic-extract/batches/{batch_id}"


def test_a_uuid_object_is_accepted_as_well_as_a_string():
    captured, _ = _sent("status", UUID(JOB_ID))
    assert captured["url"] == f"/api/v1/agentic-extract/{JOB_ID}"


def test_a_malformed_id_fails_locally_naming_the_argument():
    """Rather than reaching the server as a 404 that says nothing about which
    argument was wrong."""
    with pytest.raises(AgenticExtractError, match="job_id is not a UUID"):
        _client().status("not-a-uuid")
    with pytest.raises(AgenticExtractError, match="batch_id is not a UUID"):
        _client().batch_status("nope")


def test_an_unset_log_filter_is_not_sent():
    captured, _ = _sent("logs", JOB_ID)
    assert not captured.get("params")
    captured, _ = _sent("logs", JOB_ID, after=12, level="WARNING")
    assert captured["params"] == {"after": 12, "level": "WARNING"}


def test_the_result_shaping_flags_are_omitted_unless_given():
    captured, _ = _sent("result", JOB_ID)
    assert not captured.get("params")
    captured, _ = _sent("result", JOB_ID, include_extracted_text=True)
    assert captured["params"] == {"include_extracted_text": True}


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


def test_a_refusal_carries_the_servers_own_reason():
    with pytest.raises(AgenticExtractError, match="schema is not valid"):
        _sent(
            "status",
            JOB_ID,
            status_code=400,
            json_data={
                "type": "validation_error",
                "errors": [{"code": "invalid", "detail": "schema is not valid"}],
            },
        )


def test_the_error_type_is_catchable_as_the_package_base():
    """So a caller already catching `UnstractError` around the sibling clients
    does not have to learn a new name to keep working."""
    assert issubclass(AgenticExtractError, UnstractError)
    assert issubclass(AgenticExtractQueueTimeout, AgenticExtractError)


def test_a_missing_key_is_refused_before_any_request():
    with pytest.raises(AgenticExtractError, match="Agent-KV API key is required"):
        AgenticExtractClient(base_url=BASE_URL, api_key="   ")


def test_the_key_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("UNSTRACT_AGENT_KV_KEY", "from-env")
    assert AgenticExtractClient(base_url=BASE_URL).api_key == "from-env"


def test_a_base_url_without_a_host_is_refused():
    with pytest.raises(AgenticExtractError, match="scheme and host"):
        AgenticExtractClient(base_url="us-central.unstract.com", api_key="k")


def test_a_path_on_the_base_url_is_dropped_and_warned_about(caplog):
    """Dropped because these operations carry their own paths, and warned about
    because an install served under a prefix is then unreachable -- silence
    there would read as working."""
    import logging

    with caplog.at_level(logging.WARNING):
        client = AgenticExtractClient(
            base_url=f"{BASE_URL}/prefix", api_key="k", logging_level="WARNING"
        )
    assert client.base_url == BASE_URL
    assert "Ignoring path" in caplog.text


# --------------------------------------------------------------------------- #
# wait_for
# --------------------------------------------------------------------------- #


def _poll_client(documents):
    """A client whose `status` returns each given document in turn."""
    client = _client()
    remaining = list(documents)

    def _status(job_id):
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    client.status = _status
    return client


@pytest.mark.parametrize("state", sorted(AGENTIC_EXTRACT_TERMINAL_STATUSES))
def test_the_poll_loop_stops_on_every_terminal_status(state):
    document = _poll_client([{"status": state}]).wait_for(JOB_ID, poll_interval=0)
    assert document["status"] == state


def test_the_poll_loop_keeps_going_while_the_job_runs():
    client = _poll_client(
        [{"status": "PENDING"}, {"status": "EXECUTING"}, {"status": "COMPLETED"}]
    )
    assert client.wait_for(JOB_ID, poll_interval=0)["status"] == "COMPLETED"


def test_a_queue_timeout_is_its_own_error():
    """A job the server failed for waiting too long is not a bad request: the
    remedy is to resubmit later, so a caller must be able to tell it apart."""
    client = _poll_client(
        [
            {
                "status": "FAILED",
                "error": "Job waited too long for a free concurrency slot",
            }
        ]
    )
    with pytest.raises(AgenticExtractQueueTimeout, match="free concurrency slot"):
        client.wait_for(JOB_ID, poll_interval=0)


def test_any_other_failure_is_returned_not_raised():
    """`wait_for` reports a job that ran and failed; it only raises when the
    WAIT could not be completed. A caller reads `error` off the document."""
    client = _poll_client([{"status": "FAILED", "error": "extraction crashed"}])
    document = client.wait_for(JOB_ID, poll_interval=0)
    assert document["error"] == "extraction crashed"


def test_running_out_of_wait_says_the_job_is_still_running():
    """Worded so a caller does not read it as "the job failed" and abandon work
    that is still being paid for."""
    client = _poll_client([{"status": "EXECUTING"}])
    with pytest.raises(AgenticExtractError, match="still running"):
        client.wait_for(JOB_ID, poll_interval=0, max_wait=0)


# --------------------------------------------------------------------------- #
# bounded_submit
# --------------------------------------------------------------------------- #


def test_the_pool_returns_results_in_input_order():
    """`map`, not `as_completed`: with 200 submits a caller has no other way to
    pair a response with the document it came from."""
    client = _client()
    client.submit = lambda **kwargs: {"job_id": kwargs["files"]}
    results = client.bounded_submit(
        [{"extractors": ["kv"], "files": name} for name in "abcdef"], slots=3
    )
    assert [r["job_id"] for r in results] == list("abcdef")


def test_one_refused_submit_does_not_discard_the_accepted_ones():
    client = _client()

    def _submit(**kwargs):
        if kwargs["files"] == "bad":
            raise AgenticExtractError("that schema does not exist")
        return {"job_id": kwargs["files"]}

    client.submit = _submit
    results = client.bounded_submit(
        [{"files": name} for name in ["ok1", "bad", "ok2"]], slots=2
    )
    assert results[0] == {"job_id": "ok1"}
    assert results[1] == {"error": "that schema does not exist"}
    assert results[2] == {"job_id": "ok2"}


def test_a_transport_failure_is_not_swallowed_per_item():
    """The caller's network is not one item's problem, and turning it into 200
    identical error dicts would hide it."""
    from requests.exceptions import ConnectionError as RequestsConnectionError

    client = _client()

    def _submit(**kwargs):
        raise RequestsConnectionError("host unreachable")

    client.submit = _submit
    with pytest.raises(RequestsConnectionError):
        client.bounded_submit([{"files": "a"}], slots=1)


def test_a_pool_of_no_slots_is_refused():
    with pytest.raises(AgenticExtractError, match="at least 1"):
        _client().bounded_submit([], slots=0)


# --------------------------------------------------------------------------- #
# Six ways the facade mis-sent or mis-read a request that the server handled
# correctly. Reported by greptile on #32.
# --------------------------------------------------------------------------- #


def test_a_successful_delete_does_not_raise():
    """The server answers 204 with no body, by its own published contract. Read
    as an unreadable body, every successful deletion raised -- telling the caller
    their request failed after the documents were already destroyed, and sending
    them to retry a delete that had worked.
    """
    captured, result = _sent("delete", JOB_ID, status_code=204, text="")
    assert result == {}
    assert captured["method"].lower() == "delete"


def test_a_two_hundred_with_an_unreadable_body_still_raises():
    """The 204 above is admitted on its STATUS, not on the missing body: a 200
    whose body did not parse is a broken response, and reading it as an empty
    success would hand the caller `{}` where a result was promised.
    """
    with pytest.raises(AgenticExtractError, match="unreadable body"):
        _sent("delete", JOB_ID, status_code=200, text="<html>gateway</html>")


def test_one_upload_beside_a_presigned_url_is_sent_as_a_batch(tmp_path):
    """The server refuses `file` outright when anything else names a document --
    "`file` takes one document and combines with nothing" -- so a single upload
    alongside a URL was a 400 at the door. It IS a batch: two documents, and a
    batch handle is the shape the server answers in.
    """
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"%PDF-1.4")
    captured, _ = _sent(
        "submit",
        ["kv"],
        files=str(doc),
        presigned_urls=["https://b.s3.amazonaws.com/x?sig=1"],
    )
    assert "files" in _parts(captured)
    assert "file" not in _parts(captured)


def test_one_upload_alone_is_still_sent_as_a_single_document(tmp_path):
    """The exception above is scoped to a mixed submit. A lone document must keep
    using `file`, because that is what makes the server answer a bare job handle
    rather than a batch -- this method's documented return for the common case.
    """
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"%PDF-1.4")
    captured, _ = _sent("submit", ["kv"], files=str(doc))
    assert "file" in _parts(captured)
    assert "files" not in _parts(captured)


def test_the_pinned_multipart_boundary_is_not_sent(tmp_path):
    """The generated builder pins `boundary=+++`. A document carrying those
    delimiter bytes would split into extra parts or truncate mid-upload, with the
    server none the wiser -- so the header is dropped and the transport picks a
    random boundary, as the deployment upload path already did.
    """
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b'\r\n--+++\r\nContent-Disposition: form-data; name="x"\r\n\r\n')
    captured, _ = _sent("submit", ["kv"], files=str(doc))
    assert "Content-Type" not in (captured.get("headers") or {})


def test_a_sync_submit_is_not_retried_after_an_uncertain_failure(tmp_path):
    """A `timeout` above zero holds the request open while the extraction RUNS,
    so a 5xx may mean it ran and the response was lost. Retrying pays for every
    document again -- the rule `structure_file` already follows.
    """
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"%PDF-1.4")
    calls = []

    def _fake(method, url, **kwargs):
        calls.append(method)
        return _response(502, text="bad gateway")

    client = _client(max_retries=3)
    with patch.object(AgenticExtractClient, "_send", side_effect=_fake):
        with pytest.raises(AgenticExtractError):
            client.submit(["kv"], files=str(doc), timeout=30)
    assert len(calls) == 1, calls


def test_a_queued_submit_is_still_retried(tmp_path):
    """The converse, and the reason the branch is on `timeout` rather than off:
    without one the request only ENQUEUES, so a 5xx means the enqueue failed and
    a retry cannot duplicate anything. Dropping the retry there would surface
    every transient 502 to the caller.
    """
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"%PDF-1.4")
    calls = []

    def _fake(method, url, **kwargs):
        calls.append(method)
        return _response(502, text="bad gateway")

    client = _client(max_retries=2, initial_delay=0, max_delay=0, jitter=0)
    with patch.object(AgenticExtractClient, "_send", side_effect=_fake):
        with pytest.raises(AgenticExtractError):
            client.submit(["kv"], files=str(doc))
    assert len(calls) > 1, calls


def test_a_refusal_code_is_readable_on_the_exception():
    """The class docstring tells a caller to branch on the 429's code rather than
    retry blind -- `queue_full` asks them to drain, `key_rate_limit_exceeded`
    carries a `Retry-After`. With only the formatted message they had to match on
    prose.
    """
    with pytest.raises(AgenticExtractError) as caught:
        _sent(
            "status",
            JOB_ID,
            status_code=429,
            json_data={
                "type": "client_error",
                "errors": [
                    {
                        "code": "queue_full",
                        "detail": "too many jobs waiting",
                        "attr": None,
                    }
                ],
            },
        )
    assert caught.value.code == "queue_full"
    assert caught.value.status_code == 429


def test_a_refusal_with_no_envelope_reads_as_no_code():
    """A proxy's 502 carries no `errors[]`, so there is no code to report. `None`
    rather than a guess: a caller branching on the value must be able to tell
    "the server named a reason" from "something in front of it answered".
    """
    with pytest.raises(AgenticExtractError) as caught:
        _sent("status", JOB_ID, status_code=502, text="bad gateway")
    assert caught.value.code is None
    assert caught.value.status_code == 502


def test_a_document_that_cannot_be_opened_is_one_items_failure(tmp_path):
    """`submit` opens the path, so a typo raises BEFORE any request. Uncaught it
    came out of `pool.map` and discarded every entry -- including submits that
    had already run and were already billed, whose job ids the caller then had no
    way to poll or cancel.
    """
    good = tmp_path / "a.pdf"
    good.write_bytes(b"%PDF-1.4")
    client = _client()
    submitted = []

    def _submit(**kwargs):
        submitted.append(kwargs["files"])
        return {"job_id": kwargs["files"]}

    real_submit = client.submit
    client.submit = lambda **kw: (
        real_submit(**kw) if "missing" in str(kw["files"]) else _submit(**kw)
    )
    results = client.bounded_submit(
        [
            {"extractors": ["kv"], "files": str(good)},
            {"extractors": ["kv"], "files": str(tmp_path / "missing.pdf")},
        ],
        slots=1,
    )
    assert results[0] == {"job_id": str(good)}
    assert "missing.pdf" in results[1]["error"]


def test_a_sync_submit_is_still_retried_after_a_refusal(tmp_path):
    """The rule is about UNCERTAINTY, not about the inline form: a 429 says the
    request was not accepted, so there is no extraction to pay for twice.
    """
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"%PDF-1.4")
    calls = []

    def _fake(method, url, **kwargs):
        calls.append(method)
        return _response(
            429, json_data={"errors": [{"code": "key_rate_limit_exceeded"}]}
        )

    client = _client(max_retries=2)
    with patch.object(AgenticExtractClient, "_send", side_effect=_fake):
        with pytest.raises(AgenticExtractError) as caught:
            client.submit(["kv"], files=str(doc), timeout=30)

    assert len(calls) == 3, calls
    assert caught.value.code == "key_rate_limit_exceeded"


def test_a_sync_submit_is_not_retried_after_a_dropped_connection(tmp_path):
    """The other half of the narrowing: a transport failure on the inline form
    leaves it unknown whether the extraction ran, so it keeps the no-retry rule
    that the 429 above is the exception to.
    """
    # `requests`', not the builtin: that is the class the retry predicate names.
    from requests.exceptions import ConnectionError as RequestsConnectionError

    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"%PDF-1.4")
    calls = []

    def _fake(method, url, **kwargs):
        calls.append(method)
        raise RequestsConnectionError("dropped")

    client = _client(max_retries=3)
    with patch.object(AgenticExtractClient, "_send", side_effect=_fake):
        with pytest.raises(RequestsConnectionError):
            client.submit(["kv"], files=str(doc), timeout=30)
    assert len(calls) == 1, calls


def test_malformed_batch_arguments_do_not_discard_accepted_jobs(tmp_path):
    doc = tmp_path / "sample.pdf"
    doc.write_bytes(b"%PDF-1.4")
    client = _client()
    valid = {"extractors": ["kv"], "files": str(doc)}
    with patch.object(
        AgenticExtractClient,
        "_send",
        side_effect=[
            _response(202, {"job_id": "first", "status": "PENDING"}),
            _response(202, {"job_id": "last", "status": "PENDING"}),
        ],
    ) as send:
        results = client.bounded_submit(
            [
                valid,
                {"files": str(doc)},  # Missing required extractors.
                {**valid, "unknown_option": True},
                valid,
            ],
            slots=1,
        )

    assert len(results) == 4
    assert results[0]["job_id"] == "first"
    assert "extractors" in results[1]["error"]
    assert "unknown_option" in results[2]["error"]
    assert results[3]["job_id"] == "last"
    assert send.call_count == 2


def test_internal_type_error_is_not_treated_as_bad_batch_arguments():
    client = _client()

    def broken_submit(**kwargs):
        raise TypeError("internal error")

    client.submit = broken_submit
    with pytest.raises(TypeError, match="internal error"):
        client.bounded_submit([{"extractors": ["kv"]}], slots=1)
