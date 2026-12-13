import contextlib
import sys
import json


def dispatch(q):
    if q.get("version") != 1 or not isinstance(q.get("id"), str):
        raise ValueError("Incompatible request")
    if q["op"] == "download":
        from models import download

        return download()
    if q["op"] == "procedure":
        from vision import procedure

        return procedure(q)
    if q["op"] == "agent":
        from agent import agent

        return agent(q)
    if q["op"] == "predict":
        from vision import predict

        return predict(q)
    if q["op"] == "research":
        if q.get("experiment") == "learning":
            from learning import learning

            return learning(q)
        if q.get("experiment") == "rounds":
            from rounds import rounds

            return rounds(q)
        from research import run

        return run(q)
    raise ValueError("Unsupported operation")


if __name__ == "__main__":
    for line in sys.stdin.buffer:
        request = None
        try:
            if len(line) > 56_000_000:
                raise ValueError("Request too large")
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                reply = {"result": dispatch(request)}
        except Exception as e:
            reply = {"error": str(e)[:360]}
        reply.update(
            version=1, id=request.get("id") if isinstance(request, dict) else None
        )
        print(json.dumps(reply, allow_nan=False), flush=True)
