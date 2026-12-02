//
// global fit of the fake ratios f_<flavour>_cat<N> from the tight/loose patterns
// of dilepton categories (eq. 17 of CMS AN-2010/261)
//
//   root -l -b -q 'fitFakeRates.cxx+("toy.json")'
//   root -l -b -q 'fitFakeRates.cxx+("toy.json", "fitResults.json", "plots", false, 0.05, 31, "both")'
//
// arguments: input json, output json, plot directory ("" = no plots),
//            nff0 (fix Nff = 0), ewkUnc (relative normalisation uncertainty of ewk, 0 = fixed),
//            number of scan points (0 = no scans, hesse errors only, for toy ensembles), "lik" / "chi2" / "both"
//
// model, for a category with leg1 (bin a) and leg2 (bin b), x/y = 1 if leg1/leg2 is tight:
//
//   mu_xy = k * Npp_xy + Npf q(x,p_a) q(y,f_b) + Nfp q(x,f_a) q(y,p_b) + Nff q(x,f_a) q(y,f_b)
//   q(1,r) = r , q(0,r) = 1 - r
//
// f_a, f_b: shared among all categories (parameters of interest)
// Npf, Nfp, Nff: free per category (nuisances, >= 0)
// Npp_xy: prompt-prompt component per category, three input formats:
//   "Npp_t00", "Npp_t01", "Npp_t10", "Npp_t11"  (known per tight pattern, e.g. from MC)
//   "ewk": {"Nt00", "Nt01", "Nt10", "Nt11"}     (same, old format)
//   "Npp" + top level "prompt_ratio": {lepton: p}  -> Npp_xy = Npp q(x,p_a) q(y,p_b)   (eq. 17)
// p_a, p_b: from Npp_xy itself, p_a = (Npp_10 + Npp_11) / sum(Npp), unless "prompt_ratio" is given in the json
// k (k_ewk): common Npp normalisation, gaussian constraint ewkUnc (only if ewkUnc > 0)
//
// statistics: the 4 patterns are disjoint subsets of the loose-loose events (tight is a subset of loose),
// so they are independent Poisson = Poisson(N_loose) x multinomial, whose probabilities are
// the products of the per-leg binomial tight/loose probabilities above.
//   lik:  -2 ln(L/L_saturated) = 2 sum [mu - n + n ln(n/mu)]
//   chi2: sum (n - mu)^2 / (n + Npp_err^2)   (Neyman)
// empty cells (Nt = 0) are not allowed (FATAL in the input checks)
// Npp_err (optional, "Npp_err_t00", ... or old "ewk_err": {"Nt00", ...}): uncertainty on Npp_xy, uncorrelated among cells,
//   chi2: in quadrature in the denominator;
//   lik:  additive gaussian nuisance per cell, profiled analytically (no extra fit parameters)
// both have errordef 1: intervals from profile scans at Delta = 1
//

#include <nlohmann/json.hpp>
#include "Math/Minimizer.h"
#include "Math/Factory.h"
#include "Math/IFunction.h"
#include "TGraph.h"
#include "TGraphAsymmErrors.h"
#include "TMultiGraph.h"
#include "TH2F.h"
#include "TMarker.h"
#include "TCanvas.h"
#include "TLegend.h"
#include "TLine.h"
#include "TH1F.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TROOT.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <vector>
#include <map>
#include <tuple>
#include <algorithm>
#include <string>
#include <memory>
#include <algorithm>

struct Category {
  std::string name;
  int iFa;            // index of f of leg1 (bin a)
  int iFb;            // index of f of leg2 (bin b)
  double Nt[4];       // data: Nt00, Nt01, Nt10, Nt11
  double Npp[4];      // known prompt-prompt component per tight pattern (Npp_t00, ...)
  double NppErr2[4];  // its uncertainty^2 (Npp_err_t00, ..., 0 if not given)
  double pa;          // prompt ratio leg1
  double pb;          // prompt ratio leg2
};

// tight pattern of leg1 / leg2 for the cells 00, 01, 10, 11
const int tightA[4] = {0, 0, 1, 1};
const int tightB[4] = {0, 1, 0, 1};

// q(1,r) = r, q(0,r) = 1 - r and its derivative wrt r
inline double qLeg(int tight, double r) { return tight == 1 ? r : 1. - r; }
inline double dqLeg(int tight) { return tight == 1 ? 1. : -1.; }


//---- -2lnL or chi2 with analytic gradient
//
// how the analytic gradient reaches Minuit2:
//   - FakeNLL derives from ROOT::Math::IGradientFunctionMultiDim (= IMultiGradFunction), which declares
//     Gradient, FdF (virtual, with a default implementation) and DoDerivative (pure virtual)
//   - runFit calls minimizer->SetFunction(fcn): since fcn is an IMultiGradFunction, the overload
//     Minuit2Minimizer::SetFunction(const IMultiGradFunction&) is chosen (it is decided by the C++ type,
//     not by the name of the method), which wraps fcn in FCNGradAdapter (an FCNGradientBase)
//   - Minuit2Minimizer::Minimize: dynamic_cast of the FCN to FCNGradientBase succeeds -> Migrad uses the
//     analytic gradient, FCNGradAdapter::Gradient calls fcn.Gradient(x, grad) through the base class
//     (virtual call), i.e. our Gradient -> evalAll. Same for every fit of the profile scans (Migrad)
//   - Hesse does NOT use it: MnHesse computes the second derivatives (and the gradient) numerically
//     from the function values only
//   - if FakeNLL derived only from IMultiGenFunction (DoEval only), Minuit2 would use finite differences,
//     even with a method called Gradient
//   (checked in the ROOT 6.24/06 sources: math/minuit2/src/Minuit2Minimizer.cxx, MnHesse.cxx,
//    inc/Minuit2/FCNGradAdapter.h)
//
class FakeNLL : public ROOT::Math::IGradientFunctionMultiDim {
 public:
  // parameters: nF f, then Npf, Nfp, (Nff) per category, then k_ewk (only if ewkUnc > 0)
  FakeNLL(const std::vector<Category>* cats, int nF, bool nff0, double ewkUnc, bool useChi2) :
    _cats(cats), _nF(nF), _nff0(nff0), _ewkUnc(ewkUnc), _useChi2(useChi2) {
    _nCat = cats->size();
    _nPar = _nF + (_nff0 ? 2 : 3) * _nCat + (_ewkUnc > 0 ? 1 : 0);
  }

  ROOT::Math::IMultiGenFunction* Clone() const { return new FakeNLL(*this); }
  unsigned int NDim() const { return _nPar; }

  // parameter index, -1 if not a parameter
  int iNpf(int iCat) const { return _nF + iCat; }
  int iNfp(int iCat) const { return _nF + _nCat + iCat; }
  int iNff(int iCat) const { return _nff0 ? -1 : _nF + 2 * _nCat + iCat; }
  int iKewk() const { return _ewkUnc > 0 ? _nPar - 1 : -1; }

  double evalAll(const double* x, double* grad) const {
    int iK = iKewk();
    double k = iK >= 0 ? x[iK] : 1.;
    double nll = 0.;
    if (grad) std::fill(grad, grad + _nPar, 0.);

    for (int iCat = 0; iCat < _nCat; iCat++) {
      const Category& cat = (*_cats)[iCat];
      double Npf = x[iNpf(iCat)];
      double Nfp = x[iNfp(iCat)];
      double Nff = _nff0 ? 0. : x[iNff(iCat)];
      double fa = x[cat.iFa];
      double fb = x[cat.iFb];

      for (int iCell = 0; iCell < 4; iCell++) {
        int ta = tightA[iCell];
        int tb = tightB[iCell];
        double qpa = qLeg(ta, cat.pa);
        double qpb = qLeg(tb, cat.pb);
        double qfa = qLeg(ta, fa);
        double qfb = qLeg(tb, fb);
        double mu = k * cat.Npp[iCell] + Npf * qpa * qfb + Nfp * qfa * qpb + Nff * qfa * qfb;
        if (mu < 1e-9) mu = 1e-9;
        double n = cat.Nt[iCell];
        double dnll = 0.;   // d nll / d mu
        if (!_useChi2) {
          // uncertainty on the prompt-prompt component: additive gaussian nuisance delta per cell,
          // mu -> mu + delta, + delta^2 / sigma^2, profiled analytically:
          //   delta^2 + delta (sigma^2 + mu) + sigma^2 (mu - n) = 0
          // gradient unchanged (d nll / d delta = 0 at the minimum)
          double sigma2 = cat.NppErr2[iCell];
          if (sigma2 > 0) {
            double b = mu - sigma2;
            double muNew = 0.5 * (b + std::sqrt(b * b + 4. * sigma2 * n));
            if (muNew < 1e-9) muNew = 1e-9;
            double delta = muNew - mu;
            nll += delta * delta / sigma2;
            mu = muNew;
          }
          nll += 2. * (mu - n + n * std::log(n / mu));
          dnll = 2. * (1. - n / mu);
        }
        else {
          double sigma2 = n + cat.NppErr2[iCell];
          nll += (n - mu) * (n - mu) / sigma2;
          dnll = -2. * (n - mu) / sigma2;
        }
        if (grad) {
          grad[cat.iFa] += dnll * (Nfp * dqLeg(ta) * qpb + Nff * dqLeg(ta) * qfb);
          grad[cat.iFb] += dnll * (Npf * qpa * dqLeg(tb) + Nff * qfa * dqLeg(tb));
          grad[iNpf(iCat)] += dnll * qpa * qfb;
          grad[iNfp(iCat)] += dnll * qfa * qpb;
          if (!_nff0) grad[iNff(iCat)] += dnll * qfa * qfb;
          if (iK >= 0) grad[iK] += dnll * cat.Npp[iCell];
        }
      }
    }

    if (iK >= 0) {
      nll += (k - 1.) * (k - 1.) / (_ewkUnc * _ewkUnc);
      if (grad) grad[iK] += 2. * (k - 1.) / (_ewkUnc * _ewkUnc);
    }
    return nll;
  }

  void Gradient(const double* x, double* grad) const { evalAll(x, grad); }
  void FdF(const double* x, double& f, double* df) const { f = evalAll(x, df); }

 private:
  double DoEval(const double* x) const { return evalAll(x, 0); }
  // pure virtual in the base class: it must be defined, otherwise FakeNLL is abstract and does not compile.
  // Not called by Minuit2 (it calls Gradient); it would be called by the default Gradient of the base class,
  // one coordinate at a time, if Gradient were not overridden here
  // (FdF is not called by Minuit2 either: kept since it is cheap and consistent)
  double DoDerivative(const double* x, unsigned int icoord) const {
    std::vector<double> grad(_nPar);
    evalAll(x, &grad[0]);
    return grad[icoord];
  }

  const std::vector<Category>* _cats;
  int _nF;
  int _nCat;
  int _nPar;
  bool _nff0;
  double _ewkUnc;
  bool _useChi2;
};


struct FitOut {
  std::vector<double> x;
  std::vector<double> err;
  double fmin;
  int status;
};

//---- Migrad (+ Hesse) from xStart, parameters in fixed kept constant;
// f limited to [0, 1], nuisances (and k_ewk) >= 0
FitOut runFit(const FakeNLL& fcn, const std::vector<std::string>& names, const std::vector<double>& xStart,
              int nF, const std::map<int, double>& fixed, int strategy, bool doHesse) {
  std::unique_ptr<ROOT::Math::Minimizer> minimizer(ROOT::Math::Factory::CreateMinimizer("Minuit2", "Migrad"));
  minimizer->SetMaxFunctionCalls(10000000);
  minimizer->SetMaxIterations(10000000);
  minimizer->SetTolerance(0.001);
  minimizer->SetStrategy(strategy);
  minimizer->SetPrintLevel(0);
  minimizer->SetErrorDef(1.);
  minimizer->SetFunction(fcn);

  int nPar = fcn.NDim();
  for (int i = 0; i < nPar; i++) {
    if (fixed.count(i)) {
      minimizer->SetFixedVariable(i, names[i], fixed.at(i));
    }
    else if (i < nF) {
      double v = std::min(std::max(xStart[i], 1e-4), 0.99);
      minimizer->SetLimitedVariable(i, names[i], v, 0.01, 0., 1.);
    }
    else {
      double v = std::max(xStart[i], 1e-4);
      minimizer->SetLowerLimitedVariable(i, names[i], v, 0.1 * std::max(v, 0.01), 0.);
    }
  }

  minimizer->Minimize();
  if (doHesse) minimizer->Hesse();

  FitOut out;
  out.x.assign(minimizer->X(), minimizer->X() + nPar);
  out.fmin = minimizer->MinValue();
  out.status = minimizer->Status();
  if (doHesse) out.err.assign(minimizer->Errors(), minimizer->Errors() + nPar);
  return out;
}

// one fixed parameter (fixIdx = -1: none)
FitOut runFit(const FakeNLL& fcn, const std::vector<std::string>& names, const std::vector<double>& xStart,
              int nF, int fixIdx, double fixVal, int strategy, bool doHesse) {
  std::map<int, double> fixed;
  if (fixIdx >= 0) fixed[fixIdx] = fixVal;
  return runFit(fcn, names, xStart, nF, fixed, strategy, doHesse);
}


//---- crossing of Delta = 1 by linear interpolation, moving from iMin in direction (+1 / -1), -1 if not found
double findCrossing(const std::vector<double>& vals, const std::vector<double>& delta, int iMin, int direction) {
  for (int i = iMin; i + direction >= 0 && i + direction < (int) vals.size(); i += direction) {
    int j = i + direction;
    if (delta[i] <= 1. && delta[j] > 1.) {
      return vals[i] + (1. - delta[i]) * (vals[j] - vals[i]) / (delta[j] - delta[i]);
    }
  }
  return -1.;
}


//---- 2D profile scan of the parameters (iX, iY) on a grid, all the others profiled: nll[ix][iy]
// warm start: the row closest to the best fit first, from the best fit outwards,
// then each other row starting from the fits of the previous row
std::vector<std::vector<double> > profileScan2D(const FakeNLL& fcn, const std::vector<std::string>& names, const FitOut& best, int nF,
                                                int iX, const std::vector<double>& xVals, int iY, const std::vector<double>& yVals) {
  int nx = xVals.size();
  int ny = yVals.size();
  std::vector<std::vector<double> > nll(nx, std::vector<double>(ny));
  std::vector<std::vector<std::vector<double> > > xFit(nx, std::vector<std::vector<double> >(ny));
  auto closest = [](const std::vector<double>& v, double x) {
    int i0 = 0;
    for (int i = 0; i < (int) v.size(); i++) if (std::fabs(v[i] - x) < std::fabs(v[i0] - x)) i0 = i;
    return i0;
  };
  int ix0 = closest(xVals, best.x[iX]);
  int iy0 = closest(yVals, best.x[iY]);
  for (int dirY : {+1, -1}) {
    for (int iy = (dirY > 0 ? iy0 : iy0 - 1); iy >= 0 && iy < ny; iy += dirY) {
      for (int dirX : {+1, -1}) {
        for (int ix = (dirX > 0 ? ix0 : ix0 - 1); ix >= 0 && ix < nx; ix += dirX) {
          std::vector<double> xStart = best.x;
          if (iy != iy0) xStart = xFit[ix][iy - dirY];
          else if (ix != ix0) xStart = xFit[ix - dirX][iy];
          std::map<int, double> fixed = {{iX, xVals[ix]}, {iY, yVals[iy]}};
          FitOut fit = runFit(fcn, names, xStart, nF, fixed, 0, false);
          nll[ix][iy] = fit.fmin;
          xFit[ix][iy] = fit.x;
        }
      }
    }
  }
  return nll;
}


//---- "f_e_cat0" -> "f_{e} bin 0", "f_mu_cat1" -> "f_{#mu} bin 1" (other names unchanged)
std::string prettyName(const std::string& name) {
  for (std::string flavour : {"e", "mu"}) {
    std::string prefix = "f_" + flavour + "_cat";
    if (name.compare(0, prefix.size(), prefix) == 0) {
      return "f_{" + std::string(flavour == "e" ? "e" : "#mu") + "} bin " + name.substr(prefix.size());
    }
  }
  return name;
}

//---- order of the f in the plots and legends: muons, then electrons, each by bin (others at the end)
std::vector<int> plotOrder(const std::vector<std::string>& names, int nF) {
  auto key = [&](int iF) {
    const std::string& name = names[iF];
    int flavour = 2;
    int bin = 0;
    if (name.compare(0, 8, "f_mu_cat") == 0) { flavour = 0; bin = std::atoi(name.substr(8).c_str()); }
    else if (name.compare(0, 7, "f_e_cat") == 0) { flavour = 1; bin = std::atoi(name.substr(7).c_str()); }
    return std::make_tuple(flavour, bin, name);
  };
  std::vector<int> idx(nF);
  for (int iF = 0; iF < nF; iF++) idx[iF] = iF;
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return key(a) < key(b); });
  return idx;
}

const int plotColors[16] = {kBlue, kRed, kGreen + 2, kMagenta, kOrange + 7, kCyan + 2, kViolet - 1, kGray + 2,
                            kAzure + 7, kPink + 9, kSpring - 6, kYellow + 3, kBlack, kOrange + 3, kTeal + 3, kRed - 7};


//---- read the input json: f names (first nF entries of names), categories, truth (toys only)
bool readInput(std::string input, std::vector<std::string>& names, std::vector<Category>& cats,
               std::map<std::string, double>& truth) {
  std::ifstream fin(input);
  nlohmann::json js;
  fin >> js;

  const char* cells[4] = {"Nt00", "Nt01", "Nt10", "Nt11"};

  std::map<std::string, int> fIndex;   // lepton name -> index
  std::vector<std::string> problems;   // problematic cases, printed at the end
  bool fatal = false;                  // the fit cannot be run
  std::map<std::string, int> nameCount;

  for (auto& jc : js["categories"]) {
    Category cat;
    cat.name = jc["name"].get<std::string>();
    // name: label of the category, used for the nuisance names (Npf_<name>, ...), that must be unique for Minuit
    if (++nameCount[cat.name] == 2) {
      problems.push_back("FATAL " + cat.name + ": category name used more than once (nuisance names must be unique)");
      fatal = true;
    }
    if (jc["leptons"].size() != 2) {
      problems.push_back("FATAL " + cat.name + ": \"leptons\" has " + std::to_string(jc["leptons"].size()) + " entries instead of 2");
      fatal = true;
      continue;
    }
    int nFormats = jc.count("Npp") + jc.count("Npp_t00") + jc.count("ewk");
    if (nFormats == 0) problems.push_back(cat.name + ": no prompt-prompt component (\"Npp_t00\", ..., \"Npp\" or \"ewk\")");
    if (nFormats > 1) problems.push_back(cat.name + ": more than one prompt-prompt format given, priority Npp > Npp_t > ewk");
    std::string l1 = jc["leptons"][0].get<std::string>();
    std::string l2 = jc["leptons"][1].get<std::string>();
    for (auto& l : {l1, l2}) {
      if (fIndex.find(l) == fIndex.end()) {
        fIndex[l] = names.size();
        names.push_back("f_" + l);
      }
    }
    cat.iFa = fIndex[l1];
    cat.iFb = fIndex[l2];
    double NppTot = 0.;
    for (int iCell = 0; iCell < 4; iCell++) {
      cat.Nt[iCell] = jc["data"][cells[iCell]].get<double>();
      // prompt-prompt component per tight pattern: "Npp_t00", ... or (old format) "ewk": {"Nt00", ...}
      // or a single "Npp" per category (then split below with the prompt ratios)
      std::string nppKey = "Npp_t" + std::string(cells[iCell]).substr(2);
      if (jc.count("Npp")) cat.Npp[iCell] = jc["Npp"].get<double>() / 4.;   // only to get NppTot > 0, overwritten below
      else if (jc.count(nppKey)) cat.Npp[iCell] = jc[nppKey].get<double>();
      else cat.Npp[iCell] = jc["ewk"][cells[iCell]].get<double>();
      cat.NppErr2[iCell] = 0.;
      std::string errKey = "Npp_err_t" + std::string(cells[iCell]).substr(2);
      if (jc.count(errKey)) cat.NppErr2[iCell] = std::pow(jc[errKey].get<double>(), 2);
      else if (jc.count("ewk_err")) cat.NppErr2[iCell] = std::pow(jc["ewk_err"][cells[iCell]].get<double>(), 2);
      NppTot += cat.Npp[iCell];
    }
    // prompt ratios: from the json if given, otherwise from Npp_t itself
    if (js.count("prompt_ratio") && js["prompt_ratio"].count(l1)) cat.pa = js["prompt_ratio"][l1].get<double>();
    else cat.pa = (cat.Npp[2] + cat.Npp[3]) / NppTot;
    if (js.count("prompt_ratio") && js["prompt_ratio"].count(l2)) cat.pb = js["prompt_ratio"][l2].get<double>();
    else cat.pb = (cat.Npp[1] + cat.Npp[3]) / NppTot;
    // prompt_ratio given together with a per pattern Npp_t: the two must agree
    if (!jc.count("Npp") && NppTot > 0) {
      double paNpp = (cat.Npp[2] + cat.Npp[3]) / NppTot;
      double pbNpp = (cat.Npp[1] + cat.Npp[3]) / NppTot;
      if (std::abs(cat.pa - paNpp) > 0.01 || std::abs(cat.pb - pbNpp) > 0.01) {
        std::ostringstream os;
        os << cat.name << ": prompt_ratio (" << cat.pa << ", " << cat.pb << ") differs from the one implied by Npp_t ("
           << paNpp << ", " << pbNpp << "), Npp_t used in mu, prompt_ratio in the pf/fp terms";
        problems.push_back(os.str());
      }
    }
    if (!jc.count("Npp") && NppTot <= 0 && (!js.count("prompt_ratio") || !js["prompt_ratio"].count(l1) || !js["prompt_ratio"].count(l2))) {
      problems.push_back("FATAL " + cat.name + ": sum of Npp_t = 0 and no prompt_ratio, p undefined (0/0)");
      fatal = true;
    }
    // single Npp: prompt ratios must be given in "prompt_ratio"
    if (jc.count("Npp")) {
      if (!js.count("prompt_ratio") || !js["prompt_ratio"].count(l1) || !js["prompt_ratio"].count(l2)) {
        problems.push_back("FATAL " + cat.name + ": Npp given but no prompt_ratio for its leptons");
        fatal = true;
        continue;
      }
      double Npp = jc["Npp"].get<double>();
      for (int iCell = 0; iCell < 4; iCell++) cat.Npp[iCell] = Npp * qLeg(tightA[iCell], cat.pa) * qLeg(tightB[iCell], cat.pb);
    }

    //---- checks on the numbers
    std::ostringstream os;
    for (int iCell = 0; iCell < 4; iCell++) {
      std::string cell = std::string(cells[iCell]);
      double n = cat.Nt[iCell];
      if (n <= 0) {
        os << " FATAL " << cell << " = " << n << " (empty or negative cell);";
        fatal = true;
      }
      if (cat.Npp[iCell] < 0) os << " Npp_t" << cell.substr(2) << " = " << cat.Npp[iCell] << " < 0;";
      if (cat.Npp[iCell] > n + 3. * std::sqrt(std::max(n, 0.) + cat.NppErr2[iCell])) {
        os << " Npp_t" << cell.substr(2) << " = " << cat.Npp[iCell] << " > " << cell << " = " << n << " by more than 3 sigma;";
      }
    }
    if (!(cat.pa > 0 && cat.pa <= 1)) os << " p(" << l1 << ") = " << cat.pa << " not in (0, 1];";
    if (!(cat.pb > 0 && cat.pb <= 1)) os << " p(" << l2 << ") = " << cat.pb << " not in (0, 1];";
    if (os.str().size()) problems.push_back(cat.name + ":" + os.str());

    cats.push_back(cat);
  }

  if (cats.size() == 0) {
    problems.push_back("FATAL no categories in the input");
    fatal = true;
  }
  std::cout << std::endl << " input checks (" << input << "): " << cats.size() << " categories, " << names.size() << " f, ";
  if (problems.size() == 0) std::cout << "no problematic cases" << std::endl;
  else {
    std::cout << problems.size() << " problematic cases:" << std::endl;
    for (auto& p : problems) std::cout << "   " << (p.find("FATAL") != std::string::npos ? "" : "WARNING ") << p << std::endl;
  }
  if (fatal) std::cout << " FATAL problems in the input: fit not run" << std::endl;
  std::cout << std::endl;

  if (js.count("truth") && js["truth"].count("f")) {
    for (auto it = js["truth"]["f"].begin(); it != js["truth"]["f"].end(); ++it) {
      truth["f_" + it.key()] = it.value().get<double>();
    }
  }
  return !fatal;
}


//---- initial values: all f = f0, fake yield (N_loose - Npp) split evenly among the nuisances
// (nff0, ewkUnc unused, taken from fcn: kept in the signature for the external callers)
std::vector<double> startValues(const FakeNLL& fcn, const std::vector<Category>& cats, int nF, bool nff0, double ewkUnc, double f0) {
  std::vector<double> xStart(fcn.NDim());
  int nCat = cats.size();
  for (int i = 0; i < nF; i++) xStart[i] = f0;
  for (int iCat = 0; iCat < nCat; iCat++) {
    double Nloose = 0.;
    double NppTot = 0.;
    for (int iCell = 0; iCell < 4; iCell++) {
      Nloose += cats[iCat].Nt[iCell];
      NppTot += cats[iCat].Npp[iCell];
    }
    double Nfake = std::max(Nloose - NppTot, 0.01 * Nloose);
    xStart[fcn.iNpf(iCat)] = Nfake / 2.;
    xStart[fcn.iNfp(iCat)] = Nfake / 2.;
    if (fcn.iNff(iCat) >= 0) xStart[fcn.iNff(iCat)] = Nfake / 10.;
  }
  if (fcn.iKewk() >= 0) xStart[fcn.iKewk()] = 1.;
  return xStart;
}


void fitFakeRates(std::string input = "toy.json", std::string output = "fitResults.json", std::string plotDir = "plots",
                  bool nff0 = false, double ewkUnc = 0., int npoints = 31, std::string stats = "both", int npoints2D = 15) {

  gROOT->SetBatch(true);
  gStyle->SetOptStat(0);

  //---- read input
  std::vector<std::string> names;      // f parameters first
  std::vector<Category> cats;
  std::map<std::string, double> truth;
  if (!readInput(input, names, cats, truth)) return;
  if (npoints > 0 && npoints < 11) {
    std::cout << "   WARNING npoints = " << npoints << " too small for a reliable profile scan, set to 11" << std::endl;
    npoints = 11;
  }

  int nF = names.size();
  int nCat = cats.size();
  int nNuisPerCat = nff0 ? 2 : 3;

  // nuisance names
  for (int iCat = 0; iCat < nCat; iCat++) names.push_back("Npf_" + cats[iCat].name);
  for (int iCat = 0; iCat < nCat; iCat++) names.push_back("Nfp_" + cats[iCat].name);
  if (!nff0) for (int iCat = 0; iCat < nCat; iCat++) names.push_back("Nff_" + cats[iCat].name);
  if (ewkUnc > 0) names.push_back("k_ewk");

  int ndof = 4 * nCat - nF - nNuisPerCat * nCat;
  std::cout << "categories      = " << nCat << std::endl;
  std::cout << "f parameters    = " << nF << std::endl;
  std::cout << "parameters      = " << names.size() << std::endl;
  std::cout << "ndof            = " << ndof << std::endl;
  if (ndof <= 0) std::cout << "   WARNING ndof = " << ndof << " <= 0: more parameters than measurements" << std::endl;

  std::vector<std::string> statList;
  if (stats == "both" || stats == "lik")  statList.push_back("lik");
  if (stats == "both" || stats == "chi2") statList.push_back("chi2");

  nlohmann::json results;
  // scans[stat][ipar] = (values, delta)
  std::map<std::string, std::vector<std::pair<std::vector<double>, std::vector<double> > > > scans;
  std::map<std::string, std::vector<double> > bestVal, errLo, errHi;
  // scans2D[stat][(iX, iY)] = Delta on the grid, iX < iY (only with plots)
  std::map<std::string, std::map<std::pair<int, int>, TH2F*> > scans2D;
  std::map<std::string, std::vector<double> > bestFit;   // best fit point of the f (2D plots)
  bool do2D = plotDir != "" && npoints > 0 && npoints2D > 0;
  if (do2D && npoints2D < 5) {
    std::cout << "   WARNING npoints2D = " << npoints2D << " too small, set to 5" << std::endl;
    npoints2D = 5;
  }

  for (auto& stat : statList) {
    FakeNLL fcn(&cats, nF, nff0, ewkUnc, stat == "chi2");

    //---- best fit, few starting points (the problem is bilinear, not convex)
    FitOut best;
    best.fmin = 1e99;
    for (double f0 : {0.05, 0.15, 0.30}) {
      std::vector<double> xStart = startValues(fcn, cats, nF, nff0, ewkUnc, f0);
      FitOut fit = runFit(fcn, names, xStart, nF, -1, 0., 1, false);
      std::cout << " [" << stat << "] start f0 = " << f0 << " -> min = " << fit.fmin << " status = " << fit.status << std::endl;
      if (fit.fmin < best.fmin) best = fit;
    }
    best = runFit(fcn, names, best.x, nF, -1, 0., 2, true);
    std::cout << " [" << stat << "] best fit: min = " << best.fmin << " / ndof = " << ndof << "  status = " << best.status << std::endl;

    results[stat]["min"] = best.fmin;
    results[stat]["ndof"] = ndof;
    results[stat]["status"] = best.status;
    if (ewkUnc > 0) {
      results[stat]["k_ewk"]["best"]  = best.x[fcn.iKewk()];
      results[stat]["k_ewk"]["hesse"] = best.err[fcn.iKewk()];
    }

    //---- profile scans of each f
    scans[stat].resize(nF);
    bestVal[stat].resize(nF);
    errLo[stat].resize(nF);
    errHi[stat].resize(nF);

    for (int iF = 0; iF < nF; iF++) {
      double fhat = best.x[iF];
      double sigma = (best.err[iF] > 0 && std::isfinite(best.err[iF])) ? best.err[iF] : 0.02;   // hesse, scan range

      // no scans: hesse errors only (-1 if hesse failed)
      if (npoints <= 0) {
        double hesse = (best.err[iF] > 0 && std::isfinite(best.err[iF])) ? best.err[iF] : -1.;
        if (hesse < 0) std::cout << "   WARNING [" << stat << "] " << names[iF] << ": hesse error not valid (" << best.err[iF] << "), written as -1" << std::endl;
        bestVal[stat][iF] = fhat;
        errLo[stat][iF] = hesse;
        errHi[stat][iF] = hesse;
        results[stat]["f"][names[iF]]["best"]    = fhat;
        results[stat]["f"][names[iF]]["errDown"] = hesse;
        results[stat]["f"][names[iF]]["errUp"]   = hesse;
        results[stat]["f"][names[iF]]["hesse"]   = hesse;
        if (truth.count(names[iF])) results[stat]["f"][names[iF]]["truth"] = truth[names[iF]];
        continue;
      }

      double lo = std::max(1e-4, fhat - 4. * sigma);
      double hi = std::min(0.999, fhat + 4. * sigma);
      std::vector<double> vals(npoints);      // scanned f values
      std::vector<double> nllScan(npoints);   // profiled -2lnL or chi2
      for (int ip = 0; ip < npoints; ip++) vals[ip] = lo + (hi - lo) * ip / (npoints - 1);

      // start close to the minimum and move outwards, warm start from the previous point
      int iStart = 0;
      for (int ip = 0; ip < npoints; ip++) if (std::fabs(vals[ip] - fhat) < std::fabs(vals[iStart] - fhat)) iStart = ip;
      for (int direction : {+1, -1}) {
        std::vector<double> xPrev = best.x;
        for (int ip = (direction > 0 ? iStart : iStart - 1); ip >= 0 && ip < npoints; ip += direction) {
          FitOut fit = runFit(fcn, names, xPrev, nF, iF, vals[ip], 0, false);
          nllScan[ip] = fit.fmin;
          xPrev = fit.x;
        }
      }

      // the scan can find a lower minimum than the best fit
      int iMin = std::min_element(nllScan.begin(), nllScan.end()) - nllScan.begin();
      double nllMin = std::min(best.fmin, nllScan[iMin]);
      std::vector<double> delta(npoints);
      for (int ip = 0; ip < npoints; ip++) delta[ip] = nllScan[ip] - nllMin;
      double central = (best.fmin <= nllScan[iMin]) ? fhat : vals[iMin];
      double xlo = findCrossing(vals, delta, iMin, -1);
      double xhi = findCrossing(vals, delta, iMin, +1);

      scans[stat][iF] = std::make_pair(vals, delta);
      bestVal[stat][iF] = central;
      errLo[stat][iF] = xlo >= 0 ? central - xlo : -1.;
      errHi[stat][iF] = xhi >= 0 ? xhi - central : -1.;

      results[stat]["f"][names[iF]]["best"]    = central;
      results[stat]["f"][names[iF]]["errDown"] = errLo[stat][iF];
      results[stat]["f"][names[iF]]["errUp"]   = errHi[stat][iF];
      results[stat]["f"][names[iF]]["hesse"]   = best.err[iF];
      if (truth.count(names[iF])) results[stat]["f"][names[iF]]["truth"] = truth[names[iF]];
    }

    //---- 2D profile scans of each pair of f (only for the plots)
    bestFit[stat].assign(best.x.begin(), best.x.begin() + nF);
    if (do2D) {
      // grid: central value -3 / +3 sigma (scan errors, hesse if the crossing was not found)
      std::vector<std::vector<double> > grid(nF);
      for (int iF = 0; iF < nF; iF++) {
        double eLo = errLo[stat][iF] > 0 ? errLo[stat][iF] : best.err[iF];
        double eHi = errHi[stat][iF] > 0 ? errHi[stat][iF] : best.err[iF];
        if (!(eLo > 0 && std::isfinite(eLo))) eLo = 0.02;
        if (!(eHi > 0 && std::isfinite(eHi))) eHi = 0.02;
        double lo = std::max(1e-4, bestVal[stat][iF] - 3. * eLo);
        double hi = std::min(0.999, bestVal[stat][iF] + 3. * eHi);
        for (int ip = 0; ip < npoints2D; ip++) grid[iF].push_back(lo + (hi - lo) * ip / (npoints2D - 1));
      }
      for (int iX = 0; iX < nF; iX++) {
        for (int iY = iX + 1; iY < nF; iY++) {
          std::cout << " [" << stat << "] 2D scan " << names[iX] << " vs " << names[iY] << " (" << npoints2D << " x " << npoints2D << ")" << std::endl;
          std::vector<std::vector<double> > nll = profileScan2D(fcn, names, best, nF, iX, grid[iX], iY, grid[iY]);
          double nllMin = best.fmin;
          for (auto& row : nll) for (double v : row) nllMin = std::min(nllMin, v);
          // bin centres = grid points
          double dx = grid[iX][1] - grid[iX][0];
          double dy = grid[iY][1] - grid[iY][0];
          TH2F* h = new TH2F(("h2_" + stat + "_" + names[iX] + "_" + names[iY]).c_str(), "",
                             npoints2D, grid[iX].front() - dx / 2., grid[iX].back() + dx / 2.,
                             npoints2D, grid[iY].front() - dy / 2., grid[iY].back() + dy / 2.);
          h->SetDirectory(0);
          for (int ix = 0; ix < npoints2D; ix++) {
            for (int iy = 0; iy < npoints2D; iy++) h->SetBinContent(ix + 1, iy + 1, nll[ix][iy] - nllMin);
          }
          scans2D[stat][std::make_pair(iX, iY)] = h;
        }
      }
    }

    //---- print
    std::cout << std::endl << " [" << stat << "] results (errors from profile scan, -1 = crossing not found)" << std::endl;
    std::cout << std::setw(16) << "parameter" << std::setw(10) << "best" << std::setw(10) << "-err" << std::setw(10) << "+err"
              << std::setw(10) << "hesse" << std::setw(10) << "truth" << std::setw(10) << "pull" << std::endl;
    for (int iF = 0; iF < nF; iF++) {
      std::cout << std::setw(16) << names[iF] << std::fixed << std::setprecision(4)
                << std::setw(10) << bestVal[stat][iF] << std::setw(10) << errLo[stat][iF] << std::setw(10) << errHi[stat][iF]
                << std::setw(10) << best.err[iF];
      if (truth.count(names[iF])) {
        double t = truth[names[iF]];
        double e = (t > bestVal[stat][iF]) ? errHi[stat][iF] : errLo[stat][iF];
        std::cout << std::setw(10) << t << std::setw(10) << std::setprecision(2) << (e > 0 ? (bestVal[stat][iF] - t) / e : 0.);
      }
      std::cout.unsetf(std::ios::floatfield);
      std::cout << std::endl;
    }
    std::cout << std::endl;
  }

  std::ofstream fout(output);
  fout << results.dump(1) << std::endl;
  std::cout << "written " << output << std::endl;

  //---- plots
  if (plotDir == "" || npoints <= 0) return;
  gSystem->mkdir(plotDir.c_str(), true);

  std::map<std::string, int> color = {{"lik", kBlue}, {"chi2", kRed}};
  std::map<std::string, std::string> label = {{"lik", "-2#Deltaln L"}, {"chi2", "#Delta#chi^{2}"}};

  // one scan plot per parameter
  for (int iF = 0; iF < nF; iF++) {
    TCanvas* cc = new TCanvas("cc", "", 800, 600);
    std::vector<TGraph*> graphs;
    double ymax = 4.;
    double xminPlot = 1e9;
    double xmaxPlot = -1e9;
    for (auto& stat : statList) {
      auto& sc = scans[stat][iF];
      TGraph* gr = new TGraph(sc.first.size(), &sc.first[0], &sc.second[0]);
      gr->SetLineColor(color[stat]);
      gr->SetMarkerColor(color[stat]);
      gr->SetLineWidth(2);
      gr->SetMarkerStyle(20);
      gr->SetMarkerSize(0.6);
      graphs.push_back(gr);
      xminPlot = std::min(xminPlot, sc.first.front());
      xmaxPlot = std::max(xmaxPlot, sc.first.back());
    }
    TH1F* frame = new TH1F("frame", (";" + names[iF] + ";#Delta").c_str(), 100, xminPlot, xmaxPlot);
    frame->SetMinimum(0.);
    frame->SetMaximum(ymax);
    frame->Draw();
    for (auto gr : graphs) gr->Draw("LP same");

    TLine* l1 = new TLine(xminPlot, 1., xmaxPlot, 1.);
    l1->SetLineStyle(2);
    l1->Draw();

    TLegend* leg = new TLegend(0.60, 0.70, 0.88, 0.88);
    leg->SetBorderSize(1);
    leg->SetTextSize(0.04);
    leg->SetFillColor(kWhite);
    for (unsigned int is = 0; is < statList.size(); is++) leg->AddEntry(graphs[is], label[statList[is]].c_str(), "lp");
    if (truth.count(names[iF])) {
      TLine* lt = new TLine(truth[names[iF]], 0., truth[names[iF]], ymax);
      lt->SetLineColor(kGreen + 2);
      lt->SetLineWidth(2);
      lt->SetLineStyle(7);
      lt->Draw();
      leg->AddEntry(lt, "truth", "l");
    }
    leg->Draw();
    cc->SaveAs((plotDir + "/scan_" + names[iF] + ".png").c_str());
    delete cc;
    delete frame;
  }

  // f in the order of the legends, same colour for the same f in all the plots
  std::vector<int> order = plotOrder(names, nF);
  std::vector<int> fColor(nF);
  for (int io = 0; io < nF; io++) fColor[order[io]] = plotColors[io % 16];

  // all the 1D profile scans on the same canvas, one per statistic
  for (auto& stat : statList) {
    TCanvas* cc = new TCanvas("cc", "", 900, 600);
    cc->SetRightMargin(0.25);
    TMultiGraph* mg = new TMultiGraph();
    mg->SetTitle((";f;" + label[stat]).c_str());
    TLegend* leg = new TLegend(0.77, 0.30, 0.98, 0.90);
    leg->SetBorderSize(1);
    leg->SetFillColor(kWhite);
    leg->SetTextSize(0.04);
    leg->SetHeader(stat == "lik" ? "likelihood" : "#chi^{2}");
    std::vector<TMarker*> truthMarkers;
    double xminPlot = 1e9;
    double xmaxPlot = -1e9;
    for (int iF : order) {
      auto& sc = scans[stat][iF];
      TGraph* gr = new TGraph(sc.first.size(), &sc.first[0], &sc.second[0]);
      int col = fColor[iF];
      gr->SetLineColor(col);
      gr->SetMarkerColor(col);
      gr->SetLineWidth(2);
      gr->SetMarkerStyle(20);
      gr->SetMarkerSize(0.5);
      mg->Add(gr, "LP");
      leg->AddEntry(gr, prettyName(names[iF]).c_str(), "lp");
      xminPlot = std::min(xminPlot, sc.first.front());
      xmaxPlot = std::max(xmaxPlot, sc.first.back());
      if (truth.count(names[iF])) {
        TMarker* m = new TMarker(truth[names[iF]], 0.1, 29);
        m->SetMarkerColor(col);
        m->SetMarkerSize(2);
        truthMarkers.push_back(m);
      }
    }
    mg->SetMinimum(0.);
    mg->SetMaximum(4.);
    mg->Draw("A");
    TLine* l1 = new TLine(mg->GetXaxis()->GetXmin(), 1., mg->GetXaxis()->GetXmax(), 1.);
    l1->SetLineStyle(2);
    l1->Draw();
    for (auto m : truthMarkers) m->Draw();
    if (truthMarkers.size()) {
      TMarker* mLeg = new TMarker(0., 0., 29);
      mLeg->SetMarkerColor(kBlack);
      mLeg->SetMarkerSize(2);
      leg->AddEntry(mLeg, "truth", "p");
    }
    leg->Draw();
    cc->SaveAs((plotDir + "/scanAll_" + stat + ".png").c_str());
    delete cc;
  }

  // 2D profile scans, all the pairs of f on the same canvas (one per statistic), as fig. 9 of arXiv:2108.03199:
  // 68% CL contour (Delta = 2.30), all the other parameters profiled; x = first f of the pair in the legend order
  for (auto& stat : statList) {
    if (scans2D[stat].size() == 0) continue;
    std::vector<TH2F*> hists;
    std::vector<std::pair<int, int> > pairs;   // (x, y)
    double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
    for (int io = 0; io < nF; io++) {
      for (int jo = io + 1; jo < nF; jo++) {
        int iX = order[io];
        int iY = order[jo];
        TH2F* h = 0;
        if (iX < iY) h = (TH2F*) scans2D[stat][std::make_pair(iX, iY)]->Clone();
        else {
          // stored as (iY, iX): transpose
          TH2F* hs = scans2D[stat][std::make_pair(iY, iX)];
          h = new TH2F("", "", hs->GetNbinsY(), hs->GetYaxis()->GetXmin(), hs->GetYaxis()->GetXmax(),
                       hs->GetNbinsX(), hs->GetXaxis()->GetXmin(), hs->GetXaxis()->GetXmax());
          for (int bx = 1; bx <= hs->GetNbinsX(); bx++) {
            for (int by = 1; by <= hs->GetNbinsY(); by++) h->SetBinContent(by, bx, hs->GetBinContent(bx, by));
          }
        }
        h->SetName(("h2plot_" + std::to_string(hists.size())).c_str());
        h->SetDirectory(0);
        hists.push_back(h);
        pairs.push_back(std::make_pair(iX, iY));
        xmin = std::min(xmin, h->GetXaxis()->GetXmin());
        xmax = std::max(xmax, h->GetXaxis()->GetXmax());
        ymin = std::min(ymin, h->GetYaxis()->GetXmin());
        ymax = std::max(ymax, h->GetYaxis()->GetXmax());
      }
    }

    TCanvas* cc = new TCanvas("cc", "", 1000, 700);
    cc->SetRightMargin(0.30);
    cc->SetLeftMargin(0.11);
    TH2F* frame = new TH2F("frame2D", ";f (x, see legend);f (y, see legend)", 100, xmin, xmax, 100, ymin, ymax);
    frame->SetDirectory(0);
    frame->Draw("axis");

    TLegend* leg = new TLegend(0.72, 0.10, 0.99, 0.90);
    leg->SetBorderSize(1);
    leg->SetFillColor(kWhite);
    leg->SetTextSize(0.03);
    leg->SetHeader((std::string(stat == "lik" ? "likelihood" : "#chi^{2}") + ", 68% CL:  x  vs  y").c_str());
    bool anyTruth = false;
    for (unsigned int ih = 0; ih < hists.size(); ih++) {
      int iX = pairs[ih].first;
      int iY = pairs[ih].second;
      int col = plotColors[ih % 16];
      double levels[1] = {2.30};
      hists[ih]->SetContour(1, levels);
      hists[ih]->SetLineColor(col);
      hists[ih]->SetLineWidth(2);
      hists[ih]->Draw("cont3 same");

      TMarker* mBest = new TMarker(bestFit[stat][iX], bestFit[stat][iY], 20);
      mBest->SetMarkerColor(col);
      mBest->Draw();
      if (truth.count(names[iX]) && truth.count(names[iY])) {
        TMarker* mTruth = new TMarker(truth[names[iX]], truth[names[iY]], 29);
        mTruth->SetMarkerColor(col);
        mTruth->SetMarkerSize(2);
        mTruth->Draw();
        anyTruth = true;
      }

      // legend entry: contour line + best fit marker
      TGraph* gLeg = new TGraph();
      gLeg->SetLineColor(col);
      gLeg->SetLineWidth(2);
      gLeg->SetMarkerColor(col);
      gLeg->SetMarkerStyle(20);
      leg->AddEntry(gLeg, (prettyName(names[iX]) + "  vs  " + prettyName(names[iY])).c_str(), "lp");
    }
    if (anyTruth) {
      TMarker* mLeg = new TMarker(0., 0., 29);
      mLeg->SetMarkerSize(2);
      leg->AddEntry(mLeg, "truth", "p");
    }
    leg->Draw();
    cc->SaveAs((plotDir + "/scan2D_" + stat + ".png").c_str());
    delete cc;
    delete frame;
    for (auto h : hists) delete h;
  }

  // summary per flavour: f vs bin
  for (std::string flavour : {"e", "mu"}) {
    std::string prefix = "f_" + flavour + "_cat";
    std::vector<int> idx;
    for (int iF = 0; iF < nF; iF++) if (names[iF].compare(0, prefix.size(), prefix) == 0) idx.push_back(iF);
    if (idx.size() == 0) continue;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      return std::stoi(names[a].substr(prefix.size())) < std::stoi(names[b].substr(prefix.size()));
    });

    int nBin = idx.size();
    TCanvas* cc = new TCanvas("cc", "", 800, 600);
    double ymax = 0.;
    TH1F* frame = new TH1F("frame", (";;f_{" + std::string(flavour == "e" ? "e" : "#mu") + "}").c_str(), nBin, -0.5, nBin - 0.5);
    for (int iBin = 0; iBin < nBin; iBin++) frame->GetXaxis()->SetBinLabel(iBin + 1, names[idx[iBin]].substr(prefix.size() - 3).c_str());

    TLegend* leg = new TLegend(0.15, 0.70, 0.45, 0.88);
    leg->SetBorderSize(1);
    leg->SetTextSize(0.04);
    leg->SetFillColor(kWhite);

    std::vector<TGraphAsymmErrors*> graphs;
    double shift = -0.1;
    for (auto& stat : statList) {
      TGraphAsymmErrors* gr = new TGraphAsymmErrors();
      for (int iBin = 0; iBin < nBin; iBin++) {
        int iF = idx[iBin];
        gr->SetPoint(iBin, iBin + shift, bestVal[stat][iF]);
        gr->SetPointError(iBin, 0., 0., std::max(errLo[stat][iF], 0.), std::max(errHi[stat][iF], 0.));
        ymax = std::max(ymax, bestVal[stat][iF] + std::max(errHi[stat][iF], 0.));
      }
      gr->SetLineColor(color[stat]);
      gr->SetMarkerColor(color[stat]);
      gr->SetMarkerStyle(20);
      gr->SetLineWidth(2);
      graphs.push_back(gr);
      leg->AddEntry(gr, stat == "lik" ? "likelihood" : "#chi^{2}", "lp");
      shift += 0.2;
    }
    TGraph* grTruth = 0;
    if (truth.size()) {
      grTruth = new TGraph();
      for (int iBin = 0; iBin < nBin; iBin++) {
        if (!truth.count(names[idx[iBin]])) continue;   // truth not given for this f
        grTruth->SetPoint(grTruth->GetN(), iBin, truth[names[idx[iBin]]]);
        ymax = std::max(ymax, truth[names[idx[iBin]]]);
      }
      grTruth->SetMarkerStyle(29);
      grTruth->SetMarkerSize(2);
      grTruth->SetMarkerColor(kGreen + 2);
      leg->AddEntry(grTruth, "truth", "p");
    }
    frame->SetMinimum(0.);
    frame->SetMaximum(1.5 * ymax);
    frame->Draw();
    for (auto gr : graphs) gr->Draw("P same");
    if (grTruth) grTruth->Draw("P same");
    leg->Draw();
    cc->SaveAs((plotDir + "/summary_f_" + flavour + ".png").c_str());
    delete cc;
    delete frame;
  }
}
