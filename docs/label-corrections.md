# Label corrections

Every label catalogue has its own zero point and trends. This fit puts Teff, log g and
[Fe/H] of all of them on one scale, using only stars that several catalogues share. No
spectrum and no network is involved, so a network trained afterwards cannot hide its own
errors in the corrections.

## Model

Catalogue *c* reports label *l* of a star as

    y = x_l + beta_cl · phi(Teff, log g, [Fe/H]) + noise

`x_l` is the star's value on the common scale, free for every star. `phi` is a quadratic
in the three parameters. The noise is the quoted error times a factor, plus a floor, both
fitted per catalogue and label. Outliers are down-weighted (Student-t).

- **Scale.** Infrared-flux Teff, seismic log g and high-resolution [Fe/H] get no
  correction. All others are measured against them, directly or through a chain of
  shared stars.
- **Same spectra, one vote.** Catalogues that analysed the same spectra are never
  compared with each other. One of them is drawn at random for each star and label.
  Compilations that repeat another catalogue's values are dropped for that star.
- **Co-natal pairs.** Two stars of an open cluster or a wide binary share one [Fe/H], to
  0.05 dex. They tie cool dwarfs to warm ones, and dwarfs to giants.
- **What the data cannot tell.** Each term has a prior centred on zero. A term that the
  shared stars do not constrain keeps the prior's width, and the error of the correction
  grows accordingly. Outside the range of its shared stars a correction stays at its
  value at the edge.
- **Grid ends.** A pipeline's value is dropped where the star's other catalogues put it
  below the pipeline's [Fe/H] limit (`valid` in the config).

Some catalogues get no correction. `unlinked`: too few shared stars. `held`: metal-poor
stars only and no direct comparison with the [Fe/H] scale, because its offset could then
stand for a metallicity trend of all the others.

## Run

    python scripts/fit_label_corrections.py \
        --config configs/label-corrections-20261225.yaml --out OUT

On CANFAR it is the step `label-corrections` of
`scripts/launch_master_label_training_chain.py`. The fit uses the FIT stars of
msa-split-v1, and the checks its DEV stars.

Read `report.md` in this order:

1. **Reach of the scale**: kinds of stars where no scale catalogue is shared. Corrections
   there rest on pairs or on the smoothness of the quadratic.
2. **Corrections on DEV stars**: the difference left after the correction should be
   within its error, and the width close to 1.
3. **Leaving a catalogue out**: the others should predict its correction.

In code:

    from masked_stellar_autoencoder.training import label_corrections as L
    f = L.load(OUT)
    correction, error = f.correction(unit, teff, logg, fe_h)  # unit: row of f.units
    value_on_scale = value - correction

The correction is a function of the star's parameters on the common scale, not of the
catalogue's own values.

## What the tests show

`tests/test_label_corrections.py` uses made-up catalogues with known corrections.

- Two surveys and three references with 12,000 stars: corrections come back to about 10 K
  and 0.01 dex, and errors that were quoted a factor of 2 too small are found.
- A reference with noisy values does not flatten the slopes, as a direct regression does.
- When all surveys share a trend for cool dwarfs that no reference star reaches, the fit
  without pairs reports a large error there, and with pairs it recovers the trend.

The error bars come out too small by a factor of up to 1.4 when 3% of the values are
gross outliers.

## Not covered

[alpha/Fe], and corrections that depend on S/N or position. Dust or crowding effects that
all catalogues share are invisible to any comparison between them.
