//
// global fit of the fake ratios with the Poisson likelihood: -2 ln(L/L_saturated) = 2 sum [mu - n + n ln(n/mu)]
// (model and input formats: see fitFakeRates.cxx)
//
//   root -l -b -q 'likelihood.cxx+("test/test_Npp_t.json")'
//   root -l -b -q 'likelihood.cxx+("test/test_Npp.json", "fit_likelihood_Npp.json", "plots_likelihood")'
//
// arguments: input json, output json, plot directory ("" = no plots),
//            nff0 (fix Nff = 0), ewkUnc (relative normalisation uncertainty of ewk, 0 = fixed),
//            number of scan points (0 = no scans, hesse errors only)
//

#include "fitFakeRates.cxx"

void likelihood(std::string input = "test/test_Npp_t.json", std::string output = "fit_likelihood.json", std::string plotDir = "",
        bool nff0 = false, double ewkUnc = 0., int npoints = 31) {
  fitFakeRates(input, output, plotDir, nff0, ewkUnc, npoints, "lik");
}
