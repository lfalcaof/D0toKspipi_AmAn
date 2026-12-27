"""Write the invented maps of examples/custom_effects.yaml (any TH1, TH2 or TH3 works the same way).

Usage:  uv run python examples/make_custom_maps.py
        EFFECTS=examples/custom_effects.yaml CAMPAIGN=custom ./run_campaign.sh
"""

from pathlib import Path

import numpy as np
import uproot

OUTPUT = Path(__file__).resolve().parent / "maps" / "custom.root"


def main() -> None:
    OUTPUT.parent.mkdir(exist_ok=True)
    m2 = np.linspace(0.3, 3.1, 57)  # m2(KS pi) [GeV^2]
    t = np.linspace(0.5, 8.0, 76)  # t/tau
    m2_pipi, cos = np.linspace(0.0, 2.0, 21), np.linspace(0.0, 1.0, 11)
    c, tc = (0.5 * (e[1:] + e[:-1]) for e in (m2, t))
    pc = 0.5 * (cos[1:] + cos[:-1])
    with uproot.recreate(OUTPUT) as f:
        f["dalitz"] = (0.9 - 0.1 * np.add.outer(c, c) / 2, m2, m2)
        f["time"] = (1 - np.exp(-2 * tc), t)
        f["asymmetry"] = (np.outer(np.full(20, 0.01), pc), m2_pipi, cos)
    print(f"-> {OUTPUT}")


if __name__ == "__main__":
    main()
