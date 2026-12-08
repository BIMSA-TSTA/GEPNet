"""Public GEPNet training entry point; internal checkpoint keys are preserved."""
from fip_training import run_cli

if __name__ == "__main__":
    run_cli("dosage", "GEPNet", "gepnet_fip")
