"""
Milestone 2: Orchestral AI agent, backed by local Ollama, driving the
Milestone-1 lenstronomy simulation via a tool call instead of a hardcoded script call.
"""
from orchestral import Agent, define_tool
from orchestral.llm import Ollama

from sim import simulate, make_sim_config


@define_tool
def run_lensing_sim(theta_E: float, e1: float, e2: float, source_R: float, source_n: float):
    """Render a gravitational lensing image (SIE lens + Sersic source).

    Args:
        theta_E: Einstein radius in arcsec. Must be > 0, typically 0.1-3.
        e1: lens ellipticity component 1. e1^2 + e2^2 must be < 1.
        e2: lens ellipticity component 2. e1^2 + e2^2 must be < 1.
        source_R: Sersic half-light radius in arcsec. Must be > 0.
        source_n: Sersic index. Typically 0.5-8.
    """
    cfg = make_sim_config(theta_E=theta_E, e1=e1, e2=e2, source_R=source_R, source_n=source_n)
    return simulate(cfg, out_path="agent_sim_output.png")


def build_agent():
    llm = Ollama(model="llama3.1:8b")
    return Agent(
        llm=llm,
        tools=[run_lensing_sim],
        system_prompt=(
            "You simulate gravitational lensing images by calling run_lensing_sim. "
            "Pick physically reasonable parameters for the user's request. "
            "If the tool reports success=False, read the reason, adjust the parameters "
            "to fix that specific problem, and call the tool again."
        ),
    )


if __name__ == "__main__":
    agent = build_agent()
    reply = agent.run(
        "Simulate a lensing image for a galaxy-scale lens with an Einstein radius "
        "around 1.5 arcsec and a moderately elliptical mass distribution."
    )
    print(reply)
