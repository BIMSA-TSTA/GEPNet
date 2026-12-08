suppressPackageStartupMessages({
  library(lme4)
})

arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) != 4L) {
  stop("Usage: Rscript fit_variance_components.R FIP_PLOT_CSV FIP_HGR_CSV G2F_TRAIT_MASTER_DIR OUTPUT_DIR")
}
OUT_DIR <- arguments[[4L]]
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)


# ============================================================
# Utilities
# ============================================================

harmonic_mean <- function(x) {
  x <- x[is.finite(x) & x > 0]
  if (length(x) == 0) return(NA_real_)
  length(x) / sum(1 / x)
}


# ============================================================
# Reconstruct plot-level observations from sufficient stats
#
# For each GxE cell we preserve exactly:
#   n
#   mean
#   sample variance / SSE
#
# Used only for height_max_growth_rate.
# ============================================================

reconstruct_from_summary <- function(dat) {

  required <- c(
    "material_id",
    "environment_id",
    "phenotype",
    "n_replicates",
    "phenotype_std"
  )

  miss <- setdiff(required, colnames(dat))
  if (length(miss) > 0) {
    stop(
      paste(
        "Missing columns:",
        paste(miss, collapse = ", ")
      )
    )
  }

  # n>1 but missing SD would make exact residual reconstruction impossible
  bad <- dat[
    dat$n_replicates > 1 &
    (
      is.na(dat$phenotype_std) |
      !is.finite(dat$phenotype_std)
    ),
  ]

  if (nrow(bad) > 0) {
    cat(
      "WARNING: n>1 but missing phenotype_std:",
      nrow(bad),
      "\n"
    )

    stop(
      "Cannot exactly reconstruct some replicated HGR cells."
    )
  }

  out <- vector(
    "list",
    nrow(dat)
  )

  for (i in seq_len(nrow(dat))) {

    mu <- as.numeric(
      dat$phenotype[i]
    )

    n <- as.integer(
      round(dat$n_replicates[i])
    )

    if (!is.finite(mu) || n < 1) {
      next
    }

    if (n == 1) {

      vals <- mu

    } else {

      s <- as.numeric(
        dat$phenotype_std[i]
      )

      # Construct deviations:
      #
      # first n-1 observations: +s/sqrt(n)
      # last observation:      -(n-1)s/sqrt(n)
      #
      # This gives:
      #   mean deviation = 0
      #   sample variance = s^2

      a <- s / sqrt(n)

      vals <- c(
        rep(
          mu + a,
          n - 1
        ),
        mu - (n - 1) * a
      )
    }

    out[[i]] <- data.frame(
      material_id = rep(
        dat$material_id[i],
        length(vals)
      ),
      environment_id = rep(
        dat$environment_id[i],
        length(vals)
      ),
      phenotype = vals,
      stringsAsFactors = FALSE
    )
  }

  out <- do.call(
    rbind,
    out
  )

  rownames(out) <- NULL

  out
}


# ============================================================
# Variance-component model
#
# phenotype =
#   mu
# + G
# + E
# + GxE
# + residual
#
# All terms except intercept are random.
# ============================================================

fit_variance_components <- function(
    dat,
    dataset,
    trait,
    g_col,
    e_col,
    y_col,
    source_file,
    source_mode
) {

  d <- data.frame(
    G = as.factor(
      dat[[g_col]]
    ),
    E = as.factor(
      dat[[e_col]]
    ),
    y = suppressWarnings(
      as.numeric(dat[[y_col]])
    )
  )

  d <- d[
    !is.na(d$G) &
    !is.na(d$E) &
    is.finite(d$y),
  ]

  d$GE <- interaction(
    d$G,
    d$E,
    drop = TRUE
  )


  # --------------------------------------------------------
  # Data structure
  # --------------------------------------------------------

  ge_counts <- table(
    d$GE
  )

  envs_per_genotype <- tapply(
    d$E,
    d$G,
    function(z) {
      length(unique(z))
    }
  )

  nE_eff <- harmonic_mean(
    as.numeric(
      envs_per_genotype
    )
  )

  nR_eff <- harmonic_mean(
    as.numeric(
      ge_counts
    )
  )


  cat("\n")
  cat(
    "======================================================================\n"
  )
  cat(
    dataset,
    "|",
    trait,
    "\n"
  )
  cat(
    "======================================================================\n"
  )

  cat(
    "source mode       =",
    source_mode,
    "\n"
  )

  cat(
    "records           =",
    nrow(d),
    "\n"
  )

  cat(
    "genotypes         =",
    nlevels(d$G),
    "\n"
  )

  cat(
    "environments      =",
    nlevels(d$E),
    "\n"
  )

  cat(
    "GxE cells         =",
    nlevels(d$GE),
    "\n"
  )

  cat(
    "replicated cells  =",
    sum(ge_counts > 1),
    "\n"
  )

  cat(
    "effective nE      =",
    round(nE_eff, 4),
    "\n"
  )

  cat(
    "effective nR      =",
    round(nR_eff, 4),
    "\n"
  )


  # --------------------------------------------------------
  # REML
  # --------------------------------------------------------

  model <- lmer(
    y ~ 1 +
      (1 | G) +
      (1 | E) +
      (1 | GE),

    data = d,

    REML = TRUE,

    control = lmerControl(
      optimizer = "bobyqa",

      optCtrl = list(
        maxfun = 300000
      ),

      check.nobs.vs.nRE = "ignore"
    )
  )


  # --------------------------------------------------------
  # Extract variance components
  # --------------------------------------------------------

  vc <- as.data.frame(
    VarCorr(model)
  )

  get_var <- function(group) {

    x <- vc$vcov[
      vc$grp == group
    ]

    if (length(x) == 0) {
      return(NA_real_)
    }

    as.numeric(
      x[1]
    )
  }


  sigma2_G <- get_var(
    "G"
  )

  sigma2_E <- get_var(
    "E"
  )

  sigma2_GxE <- get_var(
    "GE"
  )

  sigma2_e <- get_var(
    "Residual"
  )


  total <- (
    sigma2_G +
    sigma2_E +
    sigma2_GxE +
    sigma2_e
  )


  G_prop <- (
    sigma2_G /
    total
  )

  E_prop <- (
    sigma2_E /
    total
  )

  GxE_prop <- (
    sigma2_GxE /
    total
  )

  e_prop <- (
    sigma2_e /
    total
  )


  # --------------------------------------------------------
  # Heritability
  #
  # Observation-level broad-sense proportion:
  #
  #   H2_obs = sigmaG / total
  #
  # Entry-mean broad-sense H2 for unbalanced data is
  # approximated using harmonic effective nE and nR.
  # --------------------------------------------------------

  H2_observation <- G_prop

  H2_entry <- (
    sigma2_G /
    (
      sigma2_G +
      sigma2_GxE / nE_eff +
      sigma2_e / (
        nE_eff * nR_eff
      )
    )
  )


  singular <- isSingular(
    model,
    tol = 1e-5
  )


  cat(
    "\nsigma2_G   =",
    sigma2_G,
    "\n"
  )

  cat(
    "sigma2_E   =",
    sigma2_E,
    "\n"
  )

  cat(
    "sigma2_GxE =",
    sigma2_GxE,
    "\n"
  )

  cat(
    "sigma2_e   =",
    sigma2_e,
    "\n"
  )

  cat(
    "\nG proportion   =",
    G_prop,
    "\n"
  )

  cat(
    "E proportion   =",
    E_prop,
    "\n"
  )

  cat(
    "GxE proportion =",
    GxE_prop,
    "\n"
  )

  cat(
    "e proportion   =",
    e_prop,
    "\n"
  )

  cat(
    "SUM            =",
    G_prop +
      E_prop +
      GxE_prop +
      e_prop,
    "\n"
  )

  cat(
    "H2 entry       =",
    H2_entry,
    "\n"
  )

  cat(
    "singular       =",
    singular,
    "\n"
  )


  # --------------------------------------------------------
  # Return
  # --------------------------------------------------------

  data.frame(

    dataset = dataset,
    trait = trait,

    source_mode = source_mode,

    n_records = nrow(d),

    n_genotypes = nlevels(
      d$G
    ),

    n_environments = nlevels(
      d$E
    ),

    n_GxE_cells = nlevels(
      d$GE
    ),

    n_replicated_GxE_cells = sum(
      ge_counts > 1
    ),

    mean_replication = mean(
      ge_counts
    ),

    median_replication = median(
      ge_counts
    ),

    max_replication = max(
      ge_counts
    ),

    effective_n_environments = nE_eff,
    effective_n_replicates = nR_eff,

    sigma2_G = sigma2_G,
    sigma2_E = sigma2_E,
    sigma2_GxE = sigma2_GxE,
    sigma2_e = sigma2_e,

    G_prop = G_prop,
    E_prop = E_prop,
    GxE_prop = GxE_prop,
    e_prop = e_prop,

    H2_observation = H2_observation,
    H2_entry = H2_entry,

    singular_fit = singular,

    source_file = source_file,

    stringsAsFactors = FALSE
  )
}


results <- list()


# ============================================================
# PART A
# Wheat / FIP
#
# Four traits use real plot-level observations.
# ============================================================

FIP_PLOT_FILE <- arguments[[1L]]

fip_plot <- read.csv(
  FIP_PLOT_FILE,
  stringsAsFactors = FALSE,
  check.names = FALSE
)


FIP_DIRECT_TRAITS <- c(
  "yield",
  "height",
  "protein",
  "spike_count_final"
)


for (tr in FIP_DIRECT_TRAITS) {

  dd <- fip_plot[
    fip_plot$trait == tr,
  ]

  results[[
    length(results) + 1
  ]] <- fit_variance_components(

    dat = dd,

    dataset = "Wheat",

    trait = tr,

    g_col = "material_id",

    e_col = "environment_id",

    y_col = "phenotype",

    source_file = FIP_PLOT_FILE,

    source_mode =
      "true_plot_level_observations"
  )
}


# ============================================================
# PART B
# Wheat / FIP
#
# Fifth trait:
# height_max_growth_rate
#
# Original per-plot logistic maximum growth rates were already
# summarized into:
#   mean
#   n_replicates
#   phenotype_std
#
# Reconstruct likelihood-equivalent within-cell observations.
# ============================================================

HGR_FILE <- arguments[[2L]]


hgr_master <- read.csv(
  HGR_FILE,
  stringsAsFactors = FALSE,
  check.names = FALSE
)


hgr_plot_equiv <- reconstruct_from_summary(
  hgr_master
)


# ------------------------------------------------------------
# Audit reconstruction
# ------------------------------------------------------------

audit_reconstructed <- aggregate(
  phenotype ~ material_id + environment_id,
  hgr_plot_equiv,

  FUN = function(x) {
    c(
      n = length(x),
      mean = mean(x),
      sd = if (
        length(x) > 1
      ) sd(x) else NA_real_
    )
  }
)


results[[
  length(results) + 1
]] <- fit_variance_components(

  dat = hgr_plot_equiv,

  dataset = "Wheat",

  trait = "height_max_growth_rate",

  g_col = "material_id",

  e_col = "environment_id",

  y_col = "phenotype",

  source_file = HGR_FILE,

  source_mode =
    "reconstructed_from_cell_n_mean_sd"
)


# ============================================================
# PART C
# Maize / G2F
#
# Five formal traits.
#
# Important:
# each trait-specific master stores its response under
# the standardized column name Yield_Mg_ha.
# ============================================================

G2F_ROOT <- arguments[[3L]]


G2F_TRAITS <- c(
  "GY",
  "PH",
  "FT",
  "GTW",
  "GM"
)


for (tr in G2F_TRAITS) {

  ff <- file.path(
    G2F_ROOT,
    paste0(
      tr,
      ".csv"
    )
  )

  dd <- read.csv(
    ff,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )

  required <- c(
    "Hybrid",
    "Env",
    "Yield_Mg_ha"
  )

  miss <- setdiff(
    required,
    colnames(dd)
  )

  if (length(miss) > 0) {

    stop(
      paste(
        "Missing required columns in",
        tr,
        ":",
        paste(
          miss,
          collapse = ", "
        )
      )
    )
  }


  results[[
    length(results) + 1
  ]] <- fit_variance_components(

    dat = dd,

    dataset = "Maize",

    trait = tr,

    g_col = "Hybrid",

    e_col = "Env",

    y_col = "Yield_Mg_ha",

    source_file = ff,

    source_mode =
      "formal_G2F_record_level_master"
  )
}


# ============================================================
# Final table
# ============================================================

out <- do.call(
  rbind,
  results
)


out$prop_sum <- (
  out$G_prop +
  out$E_prop +
  out$GxE_prop +
  out$e_prop
)


if (
  any(
    abs(
      out$prop_sum - 1
    ) > 1e-8
  )
) {

  stop(
    "Variance proportions do not sum to 1."
  )
}


# Exactly 5 + 5
if (
  sum(
    out$dataset == "Wheat"
  ) != 5
) {

  stop(
    "Expected exactly 5 Wheat traits."
  )
}


if (
  sum(
    out$dataset == "Maize"
  ) != 5
) {

  stop(
    "Expected exactly 5 Maize traits."
  )
}


# ------------------------------------------------------------
# Order:
# Wheat first, Maize second.
# Genetic variance ascending inside each dataset.
# ------------------------------------------------------------

dataset_order <- c(
  "Wheat",
  "Maize"
)


out$dataset_order <- match(
  out$dataset,
  dataset_order
)


out <- out[
  order(
    out$dataset_order,
    out$G_prop
  ),
]


out$dataset_order <- NULL


OUT_CSV <- file.path(
  OUT_DIR,
  "variance_components_wheat5_maize5.csv"
)


write.csv(
  out,
  OUT_CSV,
  row.names = FALSE
)


cat("\n\n")
cat(
  "======================================================================\n"
)
cat(
  "FINAL VARIANCE TABLE — 5 WHEAT + 5 MAIZE\n"
)
cat(
  "======================================================================\n"
)


print(
  out[
    ,
    c(
      "dataset",
      "trait",
      "source_mode",

      "n_records",
      "n_genotypes",
      "n_environments",

      "sigma2_G",
      "sigma2_E",
      "sigma2_GxE",
      "sigma2_e",

      "G_prop",
      "E_prop",
      "GxE_prop",
      "e_prop",

      "H2_entry",
      "singular_fit"
    )
  ],

  row.names = FALSE
)


cat("\nSaved:\n")
cat(
  OUT_CSV,
  "\n"
)
