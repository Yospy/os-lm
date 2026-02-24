from __future__ import annotations

import json

import typer

from oslm.serve.runtime import LocalRuntime

app = typer.Typer(help="OS-LM local CLI")
runtime = LocalRuntime()


@app.command()
def ask(message: str, confirm: bool = False, max_tool_hops: int = 2) -> None:
    result = runtime.chat(message, confirmed=confirm, max_tool_hops=max_tool_hops)
    typer.echo(result.answer)
    typer.echo(f"status={result.status}")
    typer.echo(f"safety={result.safety}")
    if result.tool_trace:
        trace_payload = [
            {
                "tool_name": event.tool_name,
                "arguments": event.arguments,
                "policy_decision": event.policy_decision,
                "result": event.result,
                "timestamp": event.timestamp,
            }
            for event in result.tool_trace
        ]
        typer.echo(json.dumps(trace_payload, ensure_ascii=True))


@app.command()
def simulate(command: str, confirm: bool = False) -> None:
    result = runtime.chat(command, confirmed=confirm)
    typer.echo(result.answer)
    typer.echo(f"status={result.status}")
    typer.echo(f"safety={result.safety}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run("oslm.serve.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
