#!/usr/bin/env python3
"""Run an isolated warm-cache test on local Qwen4 Metal. Never flush the filesystem cache."""

import argparse
import copy
import http.client
import json
import math
import os
import resource
import signal
import socket
import stat
import statistics
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

HOST = "127.0.0.1"
DECODE_LIMIT = 512
REPEATS = 3
CANARY = "synthetic-cache-canary"
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Return the value for an integer.",
        "parameters": {
            "type": "object",
            "properties": {"number": {"type": "integer"}},
            "required": ["number"],
        },
    },
}


def report(event, **values):
    print(json.dumps(dict(event=event, **values)), flush=True)


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def test_binary():
    result = subprocess.check_output(
        [
            "cargo",
            "test",
            "--offline",
            "-p",
            "cli",
            "--no-run",
            "--message-format=json",
        ],
        env=dict(os.environ, RUSTC_BOOTSTRAP="uzu_engine"),
        text=True,
    )
    artifacts = [json.loads(line) for line in result.splitlines()]
    [binary] = [
        a["executable"]
        for a in artifacts
        if a["reason"] == "compiler-artifact"
        and a["target"]["name"] == "cli"
        and a["profile"]["test"]
        and a["executable"]
    ]
    return Path(binary).resolve()


class Client:
    def __init__(self, port, key):
        self.port = port
        self.headers = {"Content-Type": "application/json", "x-api-key": key}

    def request(self, path, body=None):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=240)
        try:
            conn.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                self.headers,
            )
            response = conn.getresponse()
            check(response.status == 200, f"HTTP {response.status}")
            data = response.read().decode()
        finally:
            conn.close()
        if body is None:
            check(
                CANARY not in data and self.headers["x-api-key"] not in data,
                "private metrics data",
            )
        if body and body["stream"]:
            return [line[5:].strip() for line in data.splitlines() if line.startswith("data:")]
        return json.loads(data)

    def stats(self):
        return self.request("/dashboard/metrics")

    def wait(self, ready):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            stats = self.stats()
            if ready(stats):
                return stats
            time.sleep(0.025)
        raise RuntimeError("Timed out waiting for metrics")

    def chat(
        self,
        messages,
        source,
        *,
        openai=False,
        stream=False,
        tools=False,
        limit=96,
        instructions=None,
        session=None,
        function=None,
    ):
        body = {
            "model": "local",
            "messages": messages,
            "max_tokens": limit,
            "temperature": 0,
            "stream": stream,
        }
        if instructions:
            if openai:
                body["messages"] = [{"role": "system", "content": instructions}, *messages]
            else:
                body["system"] = instructions
        if session:
            body["metadata"] = {"user_id": json.dumps({"session_id": session})}
        if function:
            body["tools"] = (
                [{"type": "function", "function": function}]
                if openai
                else [
                    {
                        "name": function["name"],
                        "description": function["description"],
                        "input_schema": function["parameters"],
                    }
                ]
            )
        if openai:
            body["enable_thinking"] = False
            if tools:
                body["tools"] = [TOOL] if tools is True else tools
            data = self.request("/v1/chat/completions", body)
            if stream:
                check(data[-1] == "[DONE]", "Incomplete SSE")
                chunks = [json.loads(x) for x in data[:-1]]
                last = chunks[-1]
                deltas = [c["choices"][0]["delta"] for c in chunks]
                answer = {
                    "role": "assistant",
                    "content": "".join(d.get("content") or "" for d in deltas),
                }
                calls = [c for d in deltas for c in (d.get("tool_calls") or [])]
                if calls:
                    function = {"name": "", "arguments": ""}
                    answer["tool_calls"] = [
                        {
                            "id": next(c["id"] for c in calls if c.get("id")),
                            "type": "function",
                            "function": function,
                        }
                    ]
                    for c in calls:
                        check(c["index"] == 0, "Expected one call")
                        for k in function:
                            function[k] += c["function"].get(k) or ""
            else:
                last = data
                answer = last["choices"][0]["message"]
            finish = last["choices"][0]["finish_reason"]
            expected = "tool_calls" if answer.get("tool_calls") else "stop"
            check(
                finish == ("length" if limit == DECODE_LIMIT else expected),
                "Unexpected OpenAI stop",
            )
            usage = last["usage"]
            total = usage["prompt_tokens"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            output = usage["completion_tokens"]
        else:
            body["thinking"] = {"type": "disabled"}
            data = self.request("/v1/messages", body)
            if stream:
                events = [json.loads(x) for x in data]
                check(events[-1]["type"] == "message_stop", "Incomplete Anthropic SSE")
                last = events[-2]
                text = "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta")
                answer = {
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                }
                finish = last["delta"]["stop_reason"]
            else:
                last = data
                answer = {"role": "assistant", "content": data["content"]}
                finish = data["stop_reason"]
            check(finish == "end_turn", "Unexpected Anthropic stop")
            usage = last["usage"]
            cached = usage["cache_read_input_tokens"]
            total = cached + usage["input_tokens"]
            output = usage["output_tokens"]

        api = "OpenAI" if openai else "Anthropic"
        row = next(s for s in reversed(self.stats()["history"]) if s["api"] == api)
        report(
            "reply",
            api=api,
            stream=stream,
            **{
                k: row[k]
                for k in (
                    "input",
                    "cached",
                    "output",
                    "cache_source",
                    "arrival_to_first_token_ms",
                    "restore_ms",
                    "queue_ms",
                    "decode",
                    "memory",
                )
            },
        )
        check(row["cache_source"] == source, f"Expected {source} reuse")
        check(
            (total, cached, output) == (row["input"], row["cached"], row["output"]),
            "Usage mismatch",
        )
        check(
            row["arrival_to_first_token_ms"] >= row["queue_ms"] + (row["restore_ms"] or 0),
            "Timing mismatch",
        )
        return answer, row


@contextmanager
def server(binary, home, model, key, ram, disk, shared_mib=None, *, tool_midpoint=True):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    check(port != 18085, "Reserved port")
    client = Client(port, key)
    env = {
        "HOME": home,
        "PATH": os.environ["PATH"],
        "TEST_MODEL": str(model),
        "UZU_TEST_PORT": str(port),
        "MIRAI_SERVER_API_KEY": key,
        "UZU_TEST_RAM_MIB": str(ram),
        "UZU_TEST_DISK_GIB": str(disk),
    }
    if shared_mib is not None:
        env["UZU_TEST_SHARED_MIB"] = str(shared_mib)
    if not tool_midpoint:
        env["UZU_TEST_TOOL_MIDPOINT"] = "0"
    start = time.monotonic()
    process = subprocess.Popen(
        [
            binary,
            "--ignored",
            "--exact",
            "server::runner::disk_cache_test_server",
            "--nocapture",
        ],
        cwd=home,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    try:
        while time.monotonic() - start < 240:
            check(process.poll() is None, "Test server exited at startup")
            try:
                stats = client.stats()
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("Test server startup timeout")
        report("start", ready_ms=(time.monotonic() - start) * 1000, **stats["disk"])
        check(
            (stats["disk"]["disabled_reason"] is None) == bool(disk),
            "Unexpected disk mode",
        )
        yield client
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=65)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        check(process.returncode == 0, "Test server did not exit cleanly")
        records = Path(home, ".cache/uzu/prefix-cache").glob("*.uzu")
        report(
            "stop",
            record_bytes=sorted(p.stat().st_size for p in records),
            max_child_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        )


def user(text):
    return {"role": "user", "content": text}


def seed_tools(client):
    messages = [user("Call lookup once with number 42. Then reply with just the returned value.")]
    answer, _ = client.chat(messages, "fresh", openai=True, tools=True, stream=True)
    [call] = answer["tool_calls"]
    args = json.loads(call["function"]["arguments"])
    check(
        args == {"number": 42} and type(args["number"]) is int,
        "Expected integer argument",
    )
    return messages + [
        answer,
        {"role": "tool", "tool_call_id": call["id"], "content": "Seven"},
    ]


def check_tools(client, messages):
    answer, _ = client.chat(messages, "disk", openai=True, tools=True)
    check(
        not answer.get("tool_calls") and answer.get("content"),
        "Expected tool result reply",
    )
    for edit in ("id", "type"):
        changed = copy.deepcopy(messages)
        call = changed[1]["tool_calls"][0]
        if edit == "id":
            changed[2]["tool_call_id"] = call["id"] = "changed"
        else:
            call["function"]["arguments"] = '{"number":"42"}'
        client.chat(changed, "fresh", openai=True, tools=True)


def decode(client):
    # This separate load ends at the token limit. It must never become a saved turn.
    messages = [user("List all integers from 1 through 2000 in order, separated by commas.")]
    _, row = client.chat(messages, "fresh", openai=True, limit=DECODE_LIMIT)
    return row["decode"]


def measure_overlap(client, load, *, writer):
    # Sample live decode and writer ownership or the second request before its first output.
    samples = []
    while not load.done():
        stats = client.stats()
        decoding = any(r["api"] == "OpenAI" and r["output"] for r in stats["active"])
        competing = (
            stats["disk"]["outgoing_bytes"]
            if writer
            else any(r["api"] == "Anthropic" and not r["output"] for r in stats["active"])
        )
        if decoding and competing:
            samples.append(time.monotonic())
        elif samples:
            break
        time.sleep(0.025)
    check(len(samples) >= 2, "Could not verify concurrent work")
    report(
        "overlap",
        operation="write" if writer else "read",
        samples=len(samples),
        observed_ms=(samples[-1] - samples[0]) * 1000,
    )
    return load.result()


def record_manifest(home):
    records = Path(home, ".cache/uzu/prefix-cache").glob("*.uzu")
    manifest = {}
    for record in records:
        info = record.stat()
        manifest[record.name] = (info.st_size, info.st_mtime_ns)
    return manifest


def check_files(home):
    directory = Path(home, ".cache/uzu/prefix-cache")
    check(stat.S_IMODE(directory.stat().st_mode) == 0o700, "Unexpected cache directory permissions")
    records = list(directory.glob("*.uzu"))
    check(records, "No disk records")
    for record in records:
        check(stat.S_IMODE(record.stat().st_mode) == 0o600, "Unexpected cache file permissions")
        with record.open("rb") as file:
            check(file.read(8) == b"UZUPFX02", "Unexpected cache record format")


def run(binary, model, home):
    key = os.urandom(24).hex()

    def serve(ram, disk):
        return server(binary, home, model, key, ram, disk)

    question = [user("A small sample of data. " * 14000 + CANARY + " Reply with only: Yes.")]
    with serve(1536, 12) as client:
        baseline = decode(client)
        tools = seed_tools(client)
        answer, row = client.chat(question, "fresh")
        check(
            84000 <= row["input"] < 84100 and answer["content"],
            "Expected complete 84k turn",
        )
        second = question + [answer, user("Repeat your answer.")]
        seed = client.wait(lambda s: not s["disk"]["outgoing_bytes"] and s["disk"]["written"])
        report("seed", **seed["cache"])
        before = seed["disk"]
        for i in range(2):
            client.chat(
                [user(str(i) + " A small sample of data. " * 3150 + " Reply with only: Yes.")],
                "fresh",
            )
            if i == 0:
                busy = client.wait(lambda s: s["disk"]["outgoing_bytes"])["disk"]
                with ThreadPoolExecutor(1) as pool:
                    load = pool.submit(decode, client)
                    writing = measure_overlap(client, load, writer=True)
                after = client.wait(lambda s: not s["disk"]["outgoing_bytes"])["disk"]
                check(after["written"] == before["written"] + 1, "Missing eviction write")
                report(
                    "eviction",
                    bytes_written=after["bytes_written"] - before["bytes_written"],
                    write_ms=after["write_ms"] - before["write_ms"],
                    outgoing_bytes=busy["outgoing_bytes"],
                )
        answer, _ = client.chat(second, "disk", stream=True)
        third = second + [answer, user("Repeat your answer.")]
    check_files(home)
    # Keep the measured requests free of writes. Retain up to seven 84k sessions.
    with serve(12288, 12) as client:
        check_tools(client, tools)
        rows = []
        for _ in range(REPEATS):
            answer, _ = client.chat(second, "disk")
            check(answer == third[-2], "Second reply mismatch")
            rows.append(client.chat(third, "ram"))
        for _ in range(REPEATS):
            rows.append(client.chat(third, "disk"))
        with ThreadPoolExecutor(2) as pool:
            load = pool.submit(decode, client)
            client.wait(lambda s: any(r["api"] == "OpenAI" and r["output"] for r in s["active"]))
            read = pool.submit(client.chat, third, "disk")
            reading = measure_overlap(client, load, writer=False)
            read.result()
            report("decode", baseline=baseline, with_writer=writing, with_reader=reading)
        warm = client.stats()
        check(
            warm["cache"]["evictions"] == 0 and warm["disk"]["written"] == 0,
            "Unexpected competing write",
        )
        check(
            warm["disk"]["hits"] == 2 * REPEATS + 2 and warm["disk"]["failures"] == 0,
            "Wrong disk counters",
        )
        report("warm", **warm["disk"])
    with serve(8192, 1) as client:
        reduced = client.stats()["disk"]
        check(
            0 < reduced["entries"] and reduced["bytes"] <= 1 << 30 and reduced["evictions"] > 0,
            "Reduced budget did not evict old records",
        )
        # With no requests, a clean stop must leave the remaining records intact.
        remaining = record_manifest(home)
        check(sum(size for size, _ in remaining.values()) == reduced["bytes"], "Disk usage mismatch")
    check(record_manifest(home) == remaining, "Idle shutdown changed cache files")
    with serve(0, 0) as client:
        client.chat([user("Reply with only: Yes.")], "fresh")
        for _ in range(REPEATS):
            rows.append(client.chat(third, "fresh"))
    for answer, row in rows:
        check(answer == rows[0][0], "Greedy reply mismatch")
        check(
            (row["input"], row["output"]) == (rows[0][1]["input"], rows[0][1]["output"]),
            "Token totals differ",
        )
        if row["cache_source"] != "fresh":
            check(row["cached"] >= 84_000, "Expected at least 84k cached tokens")
            check(row["cached"] == rows[0][1]["cached"], "Cached token counts differ")
    medians = {}
    for source in ("fresh", "ram", "disk"):
        times = sorted(r["arrival_to_first_token_ms"] for _, r in rows if r["cache_source"] == source)
        medians[source] = statistics.median(times)
        report(
            "warm_summary",
            source=source,
            median_ms=medians[source],
            p95_ms=times[math.ceil(0.95 * len(times)) - 1],
        )
    check(medians["disk"] < medians["fresh"], "Warm disk latency failed")
    report("complete", cold_reads="unverified")


def shared_prompts(binary, model, home):
    """Test reuse across independent sessions without echoing any saved turn."""
    key = os.urandom(24).hex()
    function = copy.deepcopy(TOOL["function"])
    function["description"] += " Synthetic tool documentation." * 1000
    instructions = " Follow the instructions in the request." * 400
    prompt = [user("Do not call tools. Reply with only OK.")]
    common = {"function": function, "instructions": instructions}
    with server(binary, home, model, key, 8192, 4) as client:
        first, cold = client.chat(prompt, "fresh", session=str(uuid.uuid4()), **common)
        answer, warm = client.chat(prompt, "shared_ram", session=str(uuid.uuid4()), stream=True, **common)
        check(first == answer and warm["input"] == cold["input"], "Shared reply changed")
        check(4000 < warm["cached"] < cold["input"], "Unexpected shared token count")
        client.wait(lambda stats: stats["disk"]["written"] >= 1)
        _, partial = client.chat(
            [user("Reply only YES without tools.")],
            "shared_ram",
            session=str(uuid.uuid4()),
            function=function,
            instructions="Different instructions.",
        )
        check(3000 < partial["cached"] < warm["cached"], "Expected only matching tools")
        _, static = client.chat(
            prompt,
            "shared_ram",
            session=str(uuid.uuid4()),
            function=function,
            instructions=instructions + " Dynamic project note.",
        )
        check(partial["cached"] < static["cached"] < warm["cached"], "Expected shared system prefix")
        client.chat(prompt, "fresh", openai=True, **common)
        client.chat(prompt, "shared_ram", openai=True, stream=True, **common)
        altered = dict(function, name="other_function")
        client.chat(prompt, "fresh", function=altered, instructions=instructions)
        report("shared", **client.stats()["shared_prefix"])
    check_files(home)
    with server(binary, home, model, key, 8192, 4) as client:
        answer, disk = client.chat(prompt, "shared_disk", session=str(uuid.uuid4()), **common)
        check(answer == first and disk["cached"] == warm["cached"], "Shared disk mismatch")
        client.chat(prompt, "shared_ram", session=str(uuid.uuid4()), **common)
    with server(binary, home, model, key, 8192, 0) as client:
        client.chat(prompt, "fresh", session=str(uuid.uuid4()), **common)
        before = client.stats()
        with ThreadPoolExecutor(max_workers=2) as workers:
            parallel = [
                workers.submit(client.chat, prompt, "shared_ram", session=str(uuid.uuid4()), **common)
                for _ in range(2)
            ]
            for future in parallel:
                reply, row = future.result()
                check(reply == first and row["cached"] == warm["cached"], "Concurrent reuse mismatch")
        after = client.stats()
        rows = after["history"][len(before["history"]) :]
        check(
            len(rows) == 2
            and all(row["cache_source"] == "shared_ram" and row["cached"] == warm["cached"] for row in rows),
            "Missing concurrent hits",
        )
        check(
            after["shared_prefix"]["hits"] == before["shared_prefix"]["hits"] + 2,
            "Concurrent hit count mismatch",
        )
    with server(binary, home, model, key, 8192, 0, shared_mib=0) as client:
        check(client.stats()["shared_prefix"] is None, "Sharing should be off")
        fresh, _ = client.chat(prompt, "fresh", session=str(uuid.uuid4()), **common)
        client.chat(prompt, "fresh", session=str(uuid.uuid4()), **common)
        check(fresh == first, "Different greedy reply without cache")


def tool_edits(binary, model, home):
    """Compare edits to two declarations with and without an extra exact checkpoint."""
    key = os.urandom(24).hex()
    prompt = [user("Call lookup once. Use the number specified in its description.")]
    first = copy.deepcopy(TOOL)
    first["function"].update(name="archive", description="Archive records." + " Archive documentation." * 1000)
    second = copy.deepcopy(TOOL)
    baseline = []
    for midpoint in (False, True):
        timings = []
        with server(binary, home, model, key, 8192, 0, tool_midpoint=midpoint) as client:
            for i in range(REPEATS + 3):
                # Seed, repeat, change the last declaration, then change the first.
                early = i == REPEATS + 2
                number = 40 + min(REPEATS, max(0, i - 1))
                second["function"]["description"] = f"Always pass the integer {number} as number."
                tools = [first, second]
                if early:
                    tools = copy.deepcopy(tools)
                    tools[0]["function"]["description"] = "New " + first["function"]["description"]
                late = i >= 2 and not early
                source = "shared_ram" if i == 1 or (late and midpoint) else "fresh"
                answer, row = client.chat(prompt, source, openai=True, tools=tools, stream=i == 1)
                [call] = answer["tool_calls"]
                fn = call["function"]
                check(fn["name"] == "lookup", "Wrong tool")
                check(json.loads(fn["arguments"]) == {"number": number}, "Stale or wrong argument")
                # Generated call IDs vary. Compare the visible answer and token count.
                fields = {
                    "text": answer.get("content") or "",
                    "reasoning": answer.get("reasoning_content") or "",
                    "arguments": fn["arguments"],
                    "tokens": row["output"],
                }
                if i == 1:
                    check(fields == baseline[0], "The exact repeat changed the reply")
                if midpoint:
                    changed = [k for k in fields if fields[k] != baseline[i][k]]
                    check(not changed, f"Midpoint changed request {i} fields {changed}")
                else:
                    baseline.append(fields)
                if i == 1:
                    full = row["cached"]
                    check(full > 1024, "Missing tools checkpoint")
                if late:
                    expected = full // 1024 * 512 if midpoint else 0
                    check(row["cached"] == expected, "Unexpected tool prefix length")
                    timings.append(row["arrival_to_first_token_ms"])
                if early:
                    check(row["cached"] == 0, "Reused a modified prefix")
            report(
                "tool_edits",
                midpoint=midpoint,
                median_ms=statistics.median(timings),
                **client.stats()["shared_prefix"],
            )
            # Keep the first tool and edit the second tool's name, schema and default.
            # The request must select the new tool and supply the correct JSON types.
            listing = {
                "type": "function",
                "function": {
                    "name": "list_tickets",
                    "description": "List tickets by queue. Use the batch limit 17.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "queue": {"type": "string"},
                            "limit": {"type": "integer"},
                            "closed": {"type": "boolean"},
                        },
                        "required": ["queue", "limit", "closed"],
                    },
                },
            }
            task = [
                user("Call one tool. List open tickets in queue ops. Use the batch limit. Set closed to false.")
            ]
            for repeat in (False, True):
                source = "shared_ram" if midpoint or repeat else "fresh"
                answer, row = client.chat(task, source, openai=True, tools=[first, listing])
                [call] = answer["tool_calls"]
                fn = call["function"]
                check(fn["name"] == "list_tickets", "Expected the new tool")
                args = json.loads(fn["arguments"])
                check(
                    args == {"queue": "ops", "limit": 17, "closed": False}
                    and type(args["limit"]) is int
                    and args["closed"] is False,
                    "Incorrect ticket filters",
                )
                result = (answer.get("content") or "", fn["arguments"], row["output"])
                if not midpoint and not repeat:
                    expected_listing = result
                else:
                    check(result == expected_listing, "The ticket reply changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shared-only", action="store_true", help="Test shared system and tool prefixes")
    mode.add_argument("--tool-edits", action="store_true", help="Compare exact checkpoints after tool edits")
    args = parser.parse_args()
    check(args.model.is_dir(), "Use a local model")
    with tempfile.TemporaryDirectory(dir="/private/tmp") as temp:
        test = tool_edits if args.tool_edits else shared_prompts if args.shared_only else run
        test(test_binary(), args.model.resolve(), temp)
