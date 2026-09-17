"""Public GEPNet training entry point; internal checkpoint keys are preserved."""
from .fip_training_v21 import run_cli


def main() -> None:
    run_cli("dosage", "GEPNet", "gepnet_fip")

if __name__ == "__main__":
    main()
