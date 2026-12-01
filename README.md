NonPrompt
====

Global fit of the fake ratios f_e, f_mu (per pT/eta bin) from the tight/loose patterns
Nt00, Nt01, Nt10, Nt11 of dilepton categories (eq. 17 of CMS AN-2010/261).

Model, for a category with leg1 (bin a) and leg2 (bin b):

    mu_xy = Npp_txy + Npf q(x,p_a) q(y,f_b) + Nfp q(x,f_a) q(y,p_b) + Nff q(x,f_a) q(y,f_b)
    q(1,r) = r, q(0,r) = 1 - r

f shared among categories (parameters of interest), Npf, Nfp, Nff free per category (profiled).

Input json, prompt-prompt component per category, either:

    "Npp_t00", "Npp_t01", "Npp_t10", "Npp_t11"           (known per tight pattern, e.g. from MC)
    "Npp" + top level "prompt_ratio": {lepton: p}          (Npp_txy = Npp q(x,p_a) q(y,p_b))

Test inputs (toy, 3 pT bins, same events in the two formats):

    test/test_Npp_t.json
    test/test_Npp.json
    test/test_Npp_t_noTruth.json    (same, without "truth", as for real data)
    test/test_Npp_noTruth.json

Create a test input from a "complete" truth json (p, f per lepton bin, Npp, Npf, Nfp, Nff per category, e.g. test/truth.json):

    python3 makeTestInput.py -i test/truth.json -o test_Npp_t.json
    python3 makeTestInput.py -i test/truth.json -o test_Npp.json -f Npp -s 42
    python3 makeTestInput.py -i test/truth.json -o asimov.json -a       # data = expected yields
    python3 makeTestInput.py -i test/truth.json -o data_like.json -n    # without "truth"

Run:

    root -l -b -q 'chi2.cxx+("test/test_Npp_t.json")'
    root -l -b -q 'likelihood.cxx+("test/test_Npp.json")'

Where:

    chi2.cxx        Neyman chi2, sum (n - mu)^2 / (n + Npp_err^2)
    likelihood.cxx  Poisson, -2 ln(L/L_saturated) = 2 sum [mu - n + n ln(n/mu)]
    fitFakeRates.cxx  model, minimisation, profile scans (both statistics)

Optional uncertainty on the prompt-prompt component, per tight pattern, uncorrelated among cells:

    "Npp_err_t00", "Npp_err_t01", "Npp_err_t10", "Npp_err_t11"

chi2: added in quadrature to the data statistics, sigma^2 = n + Npp_err^2;
likelihood: additive gaussian nuisance per cell, profiled analytically.

Input checks: at start the input is checked and problematic cases are printed
(Nt = 0 or < 0 is FATAL, Npp_t < 0 or > Nt by more than 3 sigma, p not in (0, 1], prompt_ratio inconsistent with Npp_t,
duplicated names, ...): WARNING = fit run anyway, FATAL = fit not run.

Plots (third argument = plot directory, "" = no plots):

    root -l -b -q 'likelihood.cxx+("test/test_Npp_t.json", "fit_likelihood.json", "plots_likelihood")'

    scan_<f>.png          1D profile scan of each f, likelihood and chi2
    scanAll_<stat>.png    all the 1D profile scans on the same canvas (legend: muons, then electrons, by bin)
    scan2D_<stat>.png     2D profile scans, 68% CL contours (Delta = 2.30) of all the pairs of f on the same canvas,
                          one colour per pair, all the other parameters profiled (as fig. 9 of arXiv:2108.03199)
    summary_f_<e/mu>.png  f vs bin

NB: the 2D scans use npoints2D x npoints2D points per pair of f (last argument, default 15, 0 = no 2D scans).

"truth" (f, p, and Npp, Npf, Nfp, Nff per category) is optional, only for toys: without it (real data) no truth in output and plots.

NB: requires nlohmann/json.
