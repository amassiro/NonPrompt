//
// global fit of the fake ratios with the Neyman chi2: sum (n - mu)^2 / (max(n, 1) + Npp_err^2)
// (model and input formats: see fitFakeRates.cxx)
//
//   root -l -b -q 'chi2.cxx+("test/test_Npp_t.json")'
//   root -l -b -q 'chi2.cxx+("test/test_Npp.json", "fit_chi2_Npp.json", "plots_chi2")'
//
// arguments: input json, output json, plot directory ("" = no plots),
//            nff0 (fix Nff = 0), ewkUnc (relative normalisation uncertainty of ewk, 0 = fixed),
//            number of scan points (0 = no scans, hesse errors only)
//

#include "fitFakeRates.cxx"

void chi2(std::string input = "test/test_Npp_t.json", std::string output = "fit_chi2.json", std::string plotDir = "",
        bool nff0 = false, double ewkUnc = 0., int npoints = 31) {
  fitFakeRates(input, output, plotDir, nff0, ewkUnc, npoints, "chi2");
}
