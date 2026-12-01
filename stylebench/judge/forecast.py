"""Issue a fixed binary judgment and retain each parsed response or format failure."""

import hashlib
import json
import os
import urllib.request


def request_body(config, packet):
    schema = {
        "type": "object",
        "properties": {"p_improved": {"type": "number"}},
        "required": ["p_improved"],
        "additionalProperties": False,
    }
    return {
        "model": config["model"],
        "reasoning": {"effort": config["reasoning_effort"]},
        "instructions": config["system"],
        "input": packet,
        "store": False,
        "max_output_tokens": config["max_output_tokens"],
        "truncation": "disabled",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "quality",
                "strict": True,
                "schema": schema,
            }
        },
    }


def digest(body):
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def probability(reply):
    if reply["status"] != "completed":
        raise ValueError(
            f"Response {reply['status']}: {reply.get('incomplete_details')}"
        )
    text = "".join(
        c["text"]
        for m in reply["output"]
        if m["type"] == "message"
        for c in m["content"]
        if c["type"] == "output_text"
    )
    value = json.loads(text)["p_improved"]
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("p_improved must be a number from zero to one")
    return float(value)


def forecast(db, key, body):
    signature = digest(body)
    attempts = db.execute(
        "SELECT request_hash,p FROM attempts WHERE pair_key=? ORDER BY attempt", (key,)
    ).fetchall()
    if any(row[0] != signature for row in attempts):
        raise ValueError(
            f"Prompt changed for {key}. Use a separate prediction database."
        )
    if any(row[1] is not None for row in attempts):
        return
    for index in range(len(attempts), 2):
        req = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=600) as response:
            reply = json.load(response)
        try:
            p, error = probability(reply), None
        except (KeyError, ValueError, TypeError) as exc:
            p, error = None, str(exc)
        if (reply.get("reasoning") or {}).get("effort") != body["reasoning"]["effort"]:
            raise ValueError("Served reasoning effort differs from the frozen request")
        previous = db.execute("SELECT model FROM attempts LIMIT 1").fetchone()
        if previous and previous[0] != reply["model"]:
            raise ValueError("Served model version changed during the study")
        with db:
            db.execute(
                "INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    index + 1,
                    signature,
                    reply["model"],
                    reply["id"],
                    json.dumps(reply.get("usage")),
                    p,
                    error,
                    json.dumps(reply),
                ),
            )
        if p is not None:
            break
