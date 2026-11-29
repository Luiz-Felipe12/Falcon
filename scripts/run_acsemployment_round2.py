"""CLI entry point for the ACSEmployment round-two runner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reward_ablation_round2.run_acsemployment_round2 import main


if __name__ == "__main__":
    main()
