"""Full 427,478-SNP G2F GEPNet training implementation."""

MODEL_VARIANT = "full_snp_gepnet"
EXPECTED_SNPS = 427_478
SEED = 3407
TASKS = 55
TRAITS = ("GY", "PH", "FT", "GTW", "GM")

__all__ = ["EXPECTED_SNPS", "MODEL_VARIANT", "SEED", "TASKS", "TRAITS"]
