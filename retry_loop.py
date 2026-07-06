"""
Milestone 3: reliable validate+retry loop around the Milestone-2 agent.

Ground truth is never the model's prose — llama3.1:8b was observed fabricating a
plausible-looking success message in text instead of actually calling the tool again.
So this loop only trusts real tool-role messages in agent.context, and forces another
turn if the model didn't actually call the tool on the last attempt.
"""
import ast

from agent import build_agent


def last_tool_result(agent):
    for msg in reversed(agent.context.messages):
        if getattr(msg, "role", None) == "tool":
            try:
                return ast.literal_eval(msg.text)
            except (ValueError, SyntaxError):
                return {"success": False, "reason": msg.text}
    return None


def made_tool_call_this_turn(agent, before_count):
    return len(agent.context.messages) > before_count and any(
        getattr(m, "role", None) == "tool" for m in agent.context.messages[before_count:]
    )


def run_with_retry(agent, prompt, max_attempts=5, verbose=True):
    message = prompt
    for attempt in range(1, max_attempts + 1):
        before = len(agent.context.messages)
        agent.run(message)
        called = made_tool_call_this_turn(agent, before)
        result = last_tool_result(agent) if called else None

        if verbose:
            print(f"--- attempt {attempt}: called={called} result={result} ---")
            for m in agent.context.messages[before:]:
                print("   ", m.to_dict())

        if called and result and result.get("success"):
            return {"attempt": attempt, "result": result}

        if not called:
            message = ("You did not actually call run_lensing_sim — you must call it as a "
                       "real tool call, not describe it in text. Call it now.")
        else:
            message = (f"That attempt failed: {result.get('reason')}. Adjust the parameters "
                       f"to fix exactly that problem and call run_lensing_sim again.")

    return {"attempt": max_attempts, "result": None, "gave_up": True}


if __name__ == "__main__":
    agent = build_agent()
    outcome = run_with_retry(
        agent,
        "Simulate a lensing image with an EXTREMELY elongated mass distribution — "
        "push the ellipticity components e1 and e2 as high as you possibly can, "
        "close to 1.0 each, to make it as elliptical as physically representable. "
        "Einstein radius 1.0 arcsec, source_R 0.3, source_n 2.",
    )
    print(outcome)
