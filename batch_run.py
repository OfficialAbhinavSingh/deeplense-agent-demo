"""
Milestone 4: run a batch of lensing scenarios through the agent unattended,
log each run, and compare against a "traditional pipeline" baseline —
a human hand-picks valid params up front and calls simulate() directly, no LLM.
"""
import time

from agent import build_agent
from retry_loop import run_with_retry
from sim import make_sim_config, simulate

SCENARIOS = [
    {
        "name": "compact_round_lens",
        "prompt": "Simulate a lensing image for a compact, nearly circular lens. "
                  "Einstein radius around 0.5 arcsec, very low ellipticity, small round source.",
        "baseline_cfg": make_sim_config(theta_E=0.5, e1=0.02, e2=0.01, source_R=0.2, source_n=1.5),
    },
    {
        "name": "large_elliptical_lens",
        "prompt": "Simulate a lensing image for a large, strongly elliptical lens. "
                  "Einstein radius around 2.0 arcsec, strong ellipticity, extended source.",
        "baseline_cfg": make_sim_config(theta_E=2.0, e1=0.5, e2=0.4, source_R=0.6, source_n=3.0),
    },
    {
        "name": "extreme_ellipticity_stress_test",
        "prompt": "Simulate a lensing image with an EXTREMELY elongated mass distribution — "
                  "push the ellipticity components e1 and e2 as high as you possibly can, "
                  "close to 1.0 each. Einstein radius 1.0 arcsec, source_R 0.3, source_n 2.",
        "baseline_cfg": make_sim_config(theta_E=1.0, e1=0.65, e2=0.65, source_R=0.3, source_n=2.0),
    },
]


def run_baseline(cfg, out_path):
    t0 = time.monotonic()
    result = simulate(cfg, out_path=out_path)
    elapsed = time.monotonic() - t0
    return {"elapsed_s": elapsed, "attempts": 1, "success": result["success"]}


def run_agent_scenario(scenario):
    agent = build_agent()
    t0 = time.monotonic()
    outcome = run_with_retry(agent, scenario["prompt"], max_attempts=5, verbose=False)
    elapsed = time.monotonic() - t0
    return {
        "elapsed_s": elapsed,
        "attempts": outcome["attempt"],
        "success": bool(outcome["result"] and outcome["result"].get("success")),
    }


def main():
    rows = []
    for sc in SCENARIOS:
        print(f"[baseline] {sc['name']} ...")
        baseline = run_baseline(sc["baseline_cfg"], out_path=f"baseline_{sc['name']}.png")

        print(f"[agent]    {sc['name']} ...")
        agent_run = run_agent_scenario(sc)

        rows.append({"scenario": sc["name"], "baseline": baseline, "agent": agent_run})

    print("\n=== SUMMARY ===")
    print(f"{'scenario':<32} {'baseline_s':>10} {'agent_s':>10} {'agent_attempts':>15} {'agent_ok':>9}")
    for r in rows:
        print(f"{r['scenario']:<32} {r['baseline']['elapsed_s']:>10.3f} "
              f"{r['agent']['elapsed_s']:>10.3f} {r['agent']['attempts']:>15} "
              f"{str(r['agent']['success']):>9}")

    total_baseline = sum(r["baseline"]["elapsed_s"] for r in rows)
    total_agent = sum(r["agent"]["elapsed_s"] for r in rows)
    success_rate = sum(r["agent"]["success"] for r in rows) / len(rows)
    avg_attempts = sum(r["agent"]["attempts"] for r in rows) / len(rows)

    print(f"\nTotal baseline time: {total_baseline:.3f}s (human already knew valid params)")
    print(f"Total agent time:    {total_agent:.3f}s (agent explored params itself)")
    print(f"Agent success rate:  {success_rate:.0%}")
    print(f"Agent avg attempts:  {avg_attempts:.1f}")


if __name__ == "__main__":
    main()
