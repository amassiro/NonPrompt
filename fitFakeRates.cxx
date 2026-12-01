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
//   mu_xy = k * ewk_xy + Npf q(x,p_a) q(y,f_b) + Nfp q(x,f_a) q(y,p_b) + Nff q(x,f_a) q(y,f_b)
//   q(1,r) = r , q(0,r) = 1 - r
//
// f_a, f_b: shared among all categories (parameters of interest)
// Npf, Nfp, Nff: free per category (nuisances, >= 0)
// ewk_xy: prompt-prompt component per category, three input formats:
//   "Npp_t00", "Npp_t01", "Npp_t10", "Npp_t11"  (known per tight pattern, e.g. from MC)
//   "ewk": {"Nt00", "Nt01", "Nt10", "Nt11"}     (same, old format)
//   "Npp" + top level "prompt_ratio": {lepton: p}  -> ewk_xy = Npp q(x,p_a) q(y,p_b)   (eq. 17)
// p_a, p_b: from the ewk input itself, p1 = (ewk10 + ewk11) / sum(ewk), unless "prompt_ratio" is given in the json
// k: common ewk normalisation, gaussian constraint ewkUnc (only if ewkUnc > 0)
//
// statistics: the 4 patterns are disjoint subsets of the loose-loose events (tight is a subset of loose),
// so they are independent Poisson = Poisson(N_loose) x multinomial, whose probabilities are
// the products of the per-leg binomial tight/loose probabilities above.
//   lik:  -2 ln(L/L_saturated) = 2 sum [mu - n + n ln(n/mu)]
//   chi2: sum (n - mu)^2 / (n + ewk_err^2)   (Neyman, n -> 1 if n = 0)
// ewk_err (optional, "Npp_err_t00", ... or old "ewk_err": {"Nt00", ...}): uncertainty on ewk_xy, uncorrelated among cells,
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
#include <string>
#include <memory>
#include <algorithm>

struct Category {
  std::string name;
  int ia;            // index of f of leg1
  int ib;            // index of f of leg2
  double n[4];       // data:  Nt00, Nt01, Nt10, Nt11
  double E[4];       // known prompt-prompt component per tight pattern (Npp_t00, ...)
  double Eerr2[4];   // its uncertainty^2 (Npp_err_t00, ..., 0 if not given)
  double pa;         // prompt ratio leg1
  double pb;         // prompt ratio leg2
  double scale;      // N_loose = sum of the 4 patterns: nuisances are fitted as N / scale
};

const int sxFit[4] = {0, 0, 1, 1};
const int syFit[4] = {0, 1, 0, 1};

inline double qFit(int t, double r) { return t == 1 ? r : 1. - r; }
inline double dqFit(int t) { return t == 1 ? 1. : -1.; }


//---- -2lnL or chi2 with analytic gradient
class FakeNLL : public ROOT::Math::IGradientFunctionMultiDim {
 public:
  FakeNLL(const std::vector<Category>* cats, int nF, bool nff0, double ewkUnc, bool useChi2) :
    _cats(cats), _nF(nF), _nff0(nff0), _ewkUnc(ewkUnc), _useChi2(useChi2) {
    _nC = cats->size();
    _nPar = _nF + (_nff0 ? 2 : 3) * _nC + (_ewkUnc > 0 ? 1 : 0);
  }

  ROOT::Math::IMultiGenFunction* Clone() const { return new FakeNLL(*this); }
  unsigned int NDim() const { return _nPar; }

  int iPf(int c) const { return _nF + c; }
  int iFp(int c) const { return _nF + _nC + c; }
  int iFf(int c) const { return _nff0 ? -1 : _nF + 2 * _nC + c; }
  int iK() const { return _ewkUnc > 0 ? _nPar - 1 : -1; }

  double evalAll(const double* x, double* grad) const {
    double k = iK() >= 0 ? x[iK()] : 1.;
    double L = 0.;
    if (grad) std::fill(grad, grad + _nPar, 0.);

    for (int c = 0; c < _nC; c++) {
      const Category& cat = (*_cats)[c];
      double s = cat.scale;
      double Npf = x[iPf(c)] * s;
      double Nfp = x[iFp(c)] * s;
      double Nff = _nff0 ? 0. : x[iFf(c)] * s;
      double fa = x[cat.ia];
      double fb = x[cat.ib];

      for (int iCell = 0; iCell < 4; iCell++) {
        int tx = sxFit[iCell];
        int ty = syFit[iCell];
        double Qpa = qFit(tx, cat.pa);
        double Qpb = qFit(ty, cat.pb);
        double Qfa = qFit(tx, fa);
        double Qfb = qFit(ty, fb);
        double mu = k * cat.E[iCell] + Npf * Qpa * Qfb + Nfp * Qfa * Qpb + Nff * Qfa * Qfb;
        if (mu < 1e-9) mu = 1e-9;
        double n = cat.n[iCell];
        double g = 0.;   // dL/dmu
        if (!_useChi2) {
          // uncertainty on the prompt-prompt component: additive gaussian nuisance delta per cell,
          // mu -> mu + delta, + delta^2 / sigma^2, profiled analytically:
          //   delta^2 + delta (sigma^2 + mu) + sigma^2 (mu - n) = 0
          // gradient unchanged (dL/ddelta = 0 at the minimum)
          double s2E = cat.Eerr2[iCell];
          if (s2E > 0) {
            double b = mu - s2E;
            double muNew = 0.5 * (b + std::sqrt(b * b + 4. * s2E * n));
            if (muNew < 1e-9) muNew = 1e-9;
            double delta = muNew - mu;
            L += delta * delta / s2E;
            mu = muNew;
          }
          L += 2. * (mu - n + (n > 0 ? n * std::log(n / mu) : 0.));
          g = 2. * (1. - n / mu);
        }
        else {
          double s2 = std::max(n, 1.) + cat.Eerr2[iCell];
          L += (n - mu) * (n - mu) / s2;
          g = -2. * (n - mu) / s2;
        }
        if (grad) {
          grad[cat.ia] += g * (Nfp * dqFit(tx) * Qpb + Nff * dqFit(tx) * Qfb);
          grad[cat.ib] += g * (Npf * Qpa * dqFit(ty) + Nff * Qfa * dqFit(ty));
          grad[iPf(c)] += g * Qpa * Qfb * s;
          grad[iFp(c)] += g * Qfa * Qpb * s;
          if (!_nff0) grad[iFf(c)] += g * Qfa * Qfb * s;
          if (iK() >= 0) grad[iK()] += g * cat.E[iCell];
        }
      }
    }

    if (iK() >= 0) {
      L += (k - 1.) * (k - 1.) / (_ewkUnc * _ewkUnc);
      if (grad) grad[iK()] += 2. * (k - 1.) / (_ewkUnc * _ewkUnc);
    }
    return L;
  }

  void Gradient(const double* x, double* grad) const { evalAll(x, grad); }
  void FdF(const double* x, double& f, double* df) const { f = evalAll(x, df); }

 private:
  double DoEval(const double* x) const { return evalAll(x, 0); }
  double DoDerivative(const double* x, unsigned int icoord) const {
    std::vector<double> g(_nPar);
    evalAll(x, &g[0]);
    return g[icoord];
  }

  const std::vector<Category>* _cats;
  int _nF;
  int _nC;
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

FitOut runFit(const FakeNLL& fcn, const std::vector<std::string>& names, const std::vector<double>& x0,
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
      double v = std::min(std::max(x0[i], 1e-4), 0.99);
      minimizer->SetLimitedVariable(i, names[i], v, 0.01, 0., 1.);
    }
    else {
      double v = std::max(x0[i], 1e-4);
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
FitOut runFit(const FakeNLL& fcn, const std::vector<std::string>& names, const std::vector<double>& x0,
              int nF, int fixIdx, double fixVal, int strategy, bool doHesse) {
  std::map<int, double> fixed;
  if (fixIdx >= 0) fixed[fixIdx] = fixVal;
  return runFit(fcn, names, x0, nF, fixed, strategy, doHesse);
}


//---- crossing of Delta = 1 by linear interpolation, -1 if not found
double findCrossing(const std::vector<double>& v, const std::vector<double>& d, int iMin, int direction) {
  for (int i = iMin; i + direction >= 0 && i + direction < (int) v.size(); i += direction) {
    int j = i + direction;
    if (d[i] <= 1. && d[j] > 1.) {
      return v[i] + (1. - d[i]) * (v[j] - v[i]) / (d[j] - d[i]);
    }
  }
  return -1.;
}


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
    if (++nameCount[cat.name] == 2) problems.push_back(cat.name + ": category name used more than once");
    if (jc["leptons"].size() != 2) problems.push_back(cat.name + ": \"leptons\" has " + std::to_string(jc["leptons"].size()) + " entries instead of 2");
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
    cat.ia = fIndex[l1];
    cat.ib = fIndex[l2];
    double ntot = 0.;
    double Etot = 0.;
    for (int iCell = 0; iCell < 4; iCell++) {
      cat.n[iCell] = jc["data"][cells[iCell]].get<double>();
      // prompt-prompt component per tight pattern: "Npp_t00", ... or (old format) "ewk": {"Nt00", ...}
      // or a single "Npp" per category (then split below with the prompt ratios)
      std::string nppKey = "Npp_t" + std::string(cells[iCell]).substr(2);
      if (jc.count("Npp")) cat.E[iCell] = jc["Npp"].get<double>() / 4.;   // only to get Etot > 0, overwritten below
      else if (jc.count(nppKey)) cat.E[iCell] = jc[nppKey].get<double>();
      else cat.E[iCell] = jc["ewk"][cells[iCell]].get<double>();
      cat.Eerr2[iCell] = 0.;
      std::string errKey = "Npp_err_t" + std::string(cells[iCell]).substr(2);
      if (jc.count(errKey)) cat.Eerr2[iCell] = std::pow(jc[errKey].get<double>(), 2);
      else if (jc.count("ewk_err")) cat.Eerr2[iCell] = std::pow(jc["ewk_err"][cells[iCell]].get<double>(), 2);
      ntot += cat.n[iCell];
      Etot += cat.E[iCell];
    }
    // prompt ratios: from the json if given, otherwise from the ewk component itself
    if (js.count("prompt_ratio") && js["prompt_ratio"].count(l1)) cat.pa = js["prompt_ratio"][l1].get<double>();
    else cat.pa = (cat.E[2] + cat.E[3]) / Etot;
    if (js.count("prompt_ratio") && js["prompt_ratio"].count(l2)) cat.pb = js["prompt_ratio"][l2].get<double>();
    else cat.pb = (cat.E[1] + cat.E[3]) / Etot;
    // prompt_ratio given together with a per pattern Npp_t: the two must agree
    if (!jc.count("Npp") && Etot > 0) {
      double paE = (cat.E[2] + cat.E[3]) / Etot;
      double pbE = (cat.E[1] + cat.E[3]) / Etot;
      if (std::abs(cat.pa - paE) > 0.01 || std::abs(cat.pb - pbE) > 0.01) {
        std::ostringstream os;
        os << cat.name << ": prompt_ratio (" << cat.pa << ", " << cat.pb << ") differs from the one implied by Npp_t ("
           << paE << ", " << pbE << "), Npp_t used in mu, prompt_ratio in the pf/fp terms";
        problems.push_back(os.str());
      }
    }
    if (!jc.count("Npp") && Etot <= 0 && (!js.count("prompt_ratio") || !js["prompt_ratio"].count(l1) || !js["prompt_ratio"].count(l2))) {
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
      for (int iCell = 0; iCell < 4; iCell++) cat.E[iCell] = Npp * qFit(sxFit[iCell], cat.pa) * qFit(syFit[iCell], cat.pb);
    }
    cat.scale = ntot;

    //---- checks on the numbers
    std::ostringstream os;
    if (ntot <= 0) {
      os << " FATAL N_loose = " << ntot << ": nuisances not defined (fitted as N / N_loose);";
      fatal = true;
    }
    for (int iCell = 0; iCell < 4; iCell++) {
      std::string cell = std::string(cells[iCell]);
      double n = cat.n[iCell];
      if (n < 0) os << " " << cell << " = " << n << " < 0;";
      else if (n == 0) os << " " << cell << " = 0 (chi2: sigma^2 = 1);";
      if (cat.E[iCell] < 0) os << " Npp_t" << cell.substr(2) << " = " << cat.E[iCell] << " < 0;";
      if (cat.E[iCell] > n + 3. * std::sqrt(std::max(n, 1.) + cat.Eerr2[iCell])) {
        os << " Npp_t" << cell.substr(2) << " = " << cat.E[iCell] << " > " << cell << " = " << n << " by more than 3 sigma;";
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


//---- initial values of the nuisances: fake yield split evenly
std::vector<double> startValues(const FakeNLL& fcn, const std::vector<Category>& cats, int nF, bool nff0, double ewkUnc, double f0) {
  std::vector<double> x0(fcn.NDim());
  int nC = cats.size();
  for (int i = 0; i < nF; i++) x0[i] = f0;
  for (int c = 0; c < nC; c++) {
    double ntot = 0.;
    double Etot = 0.;
    for (int iCell = 0; iCell < 4; iCell++) {
      ntot += cats[c].n[iCell];
      Etot += cats[c].E[iCell];
    }
    double nfake = std::max(ntot - Etot, 0.01 * ntot) / cats[c].scale;
    x0[fcn.iPf(c)] = nfake / 2.;
    x0[fcn.iFp(c)] = nfake / 2.;
    if (!nff0) x0[fcn.iFf(c)] = nfake / 10.;
  }
  if (ewkUnc > 0) x0[fcn.iK()] = 1.;
  return x0;
}


void fitFakeRates(std::string input = "toy.json", std::string output = "fitResults.json", std::string plotDir = "plots",
                  bool nff0 = false, double ewkUnc = 0., int npoints = 31, std::string stats = "both") {

  gROOT->SetBatch(true);
  gStyle->SetOptStat(0);

  //---- read input
  std::vector<std::string> names;      // f parameters first
  std::vector<Category> cats;
  std::map<std::string, double> truth;
  if (!readInput(input, names, cats, truth)) return;

  int nF = names.size();
  int nC = cats.size();
  int nNuisPerCat = nff0 ? 2 : 3;

  // nuisance names
  for (int c = 0; c < nC; c++) names.push_back("Npf_" + cats[c].name);
  for (int c = 0; c < nC; c++) names.push_back("Nfp_" + cats[c].name);
  if (!nff0) for (int c = 0; c < nC; c++) names.push_back("Nff_" + cats[c].name);
  if (ewkUnc > 0) names.push_back("k_ewk");

  int ndof = 4 * nC - nF - nNuisPerCat * nC;
  std::cout << "categories      = " << nC << std::endl;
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

  for (auto& stat : statList) {
    FakeNLL fcn(&cats, nF, nff0, ewkUnc, stat == "chi2");
    int nPar = fcn.NDim();

    //---- best fit, few starting points (the problem is bilinear, not convex)
    FitOut best;
    best.fmin = 1e99;
    for (double f0 : {0.05, 0.15, 0.30}) {
      std::vector<double> x0 = startValues(fcn, cats, nF, nff0, ewkUnc, f0);
      FitOut fo = runFit(fcn, names, x0, nF, -1, 0., 1, false);
      std::cout << " [" << stat << "] start f0 = " << f0 << " -> min = " << fo.fmin << " status = " << fo.status << std::endl;
      if (fo.fmin < best.fmin) best = fo;
    }
    best = runFit(fcn, names, best.x, nF, -1, 0., 2, true);
    std::cout << " [" << stat << "] best fit: min = " << best.fmin << " / ndof = " << ndof << "  status = " << best.status << std::endl;

    results[stat]["min"] = best.fmin;
    results[stat]["ndof"] = ndof;
    results[stat]["status"] = best.status;
    if (ewkUnc > 0) {
      results[stat]["k_ewk"]["best"]  = best.x[fcn.iK()];
      results[stat]["k_ewk"]["hesse"] = best.err[fcn.iK()];
    }

    //---- profile scans of each f
    scans[stat].resize(nF);
    bestVal[stat].resize(nF);
    errLo[stat].resize(nF);
    errHi[stat].resize(nF);

    for (int iF = 0; iF < nF; iF++) {
      double fhat = best.x[iF];
      double sigma = (best.err.size() && best.err[iF] > 0 && std::isfinite(best.err[iF])) ? best.err[iF] : 0.02;

      // no scans: hesse errors only
      if (npoints <= 0) {
        bestVal[stat][iF] = fhat;
        errLo[stat][iF] = sigma;
        errHi[stat][iF] = sigma;
        results[stat]["f"][names[iF]]["best"]    = fhat;
        results[stat]["f"][names[iF]]["errDown"] = sigma;
        results[stat]["f"][names[iF]]["errUp"]   = sigma;
        results[stat]["f"][names[iF]]["hesse"]   = sigma;
        if (truth.count(names[iF])) results[stat]["f"][names[iF]]["truth"] = truth[names[iF]];
        continue;
      }

      double lo = std::max(1e-4, fhat - 4. * sigma);
      double hi = std::min(0.999, fhat + 4. * sigma);
      std::vector<double> vals(npoints);
      std::vector<double> L(npoints);
      for (int ip = 0; ip < npoints; ip++) vals[ip] = lo + (hi - lo) * ip / (npoints - 1);

      // start close to the minimum and move outwards, warm start from the previous point
      int iStart = 0;
      for (int ip = 0; ip < npoints; ip++) if (std::fabs(vals[ip] - fhat) < std::fabs(vals[iStart] - fhat)) iStart = ip;
      for (int direction : {+1, -1}) {
        std::vector<double> xprev = best.x;
        for (int ip = (direction > 0 ? iStart : iStart - 1); ip >= 0 && ip < npoints; ip += direction) {
          FitOut fo = runFit(fcn, names, xprev, nF, iF, vals[ip], 0, false);
          L[ip] = fo.fmin;
          xprev = fo.x;
        }
      }

      double Lmin = std::min(best.fmin, *std::min_element(L.begin(), L.end()));
      int iMin = std::min_element(L.begin(), L.end()) - L.begin();
      std::vector<double> d(npoints);
      for (int ip = 0; ip < npoints; ip++) d[ip] = L[ip] - Lmin;
      double central = (best.fmin <= L[iMin]) ? fhat : vals[iMin];
      double xlo = findCrossing(vals, d, iMin, -1);
      double xhi = findCrossing(vals, d, iMin, +1);

      scans[stat][iF] = std::make_pair(vals, d);
      bestVal[stat][iF] = central;
      errLo[stat][iF] = xlo >= 0 ? central - xlo : -1.;
      errHi[stat][iF] = xhi >= 0 ? xhi - central : -1.;

      results[stat]["f"][names[iF]]["best"]    = central;
      results[stat]["f"][names[iF]]["errDown"] = errLo[stat][iF];
      results[stat]["f"][names[iF]]["errUp"]   = errHi[stat][iF];
      results[stat]["f"][names[iF]]["hesse"]   = best.err.size() ? best.err[iF] : -1.;
      if (truth.count(names[iF])) results[stat]["f"][names[iF]]["truth"] = truth[names[iF]];
    }

    //---- print
    std::cout << std::endl << " [" << stat << "] results (errors from profile scan, -1 = crossing not found)" << std::endl;
    std::cout << std::setw(16) << "parameter" << std::setw(10) << "best" << std::setw(10) << "-err" << std::setw(10) << "+err"
              << std::setw(10) << "hesse" << std::setw(10) << "truth" << std::setw(10) << "pull" << std::endl;
    for (int iF = 0; iF < nF; iF++) {
      std::cout << std::setw(16) << names[iF] << std::fixed << std::setprecision(4)
                << std::setw(10) << bestVal[stat][iF] << std::setw(10) << errLo[stat][iF] << std::setw(10) << errHi[stat][iF]
                << std::setw(10) << (best.err.size() ? best.err[iF] : -1.);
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

  // summary per flavour: f vs bin
  for (std::string flavour : {"e", "mu"}) {
    std::string prefix = "f_" + flavour + "_cat";
    std::vector<int> idx;
    for (int iF = 0; iF < nF; iF++) if (names[iF].compare(0, prefix.size(), prefix) == 0) idx.push_back(iF);
    if (idx.size() == 0) continue;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      return std::stoi(names[a].substr(prefix.size())) < std::stoi(names[b].substr(prefix.size()));
    });

    int nb = idx.size();
    TCanvas* cc = new TCanvas("cc", "", 800, 600);
    double ymax = 0.;
    TH1F* frame = new TH1F("frame", (";;f_{" + std::string(flavour == "e" ? "e" : "#mu") + "}").c_str(), nb, -0.5, nb - 0.5);
    for (int ib = 0; ib < nb; ib++) frame->GetXaxis()->SetBinLabel(ib + 1, names[idx[ib]].substr(prefix.size() - 3).c_str());

    TLegend* leg = new TLegend(0.15, 0.70, 0.45, 0.88);
    leg->SetBorderSize(1);
    leg->SetTextSize(0.04);
    leg->SetFillColor(kWhite);

    std::vector<TGraphAsymmErrors*> graphs;
    double shift = -0.1;
    for (auto& stat : statList) {
      TGraphAsymmErrors* gr = new TGraphAsymmErrors();
      for (int ib = 0; ib < nb; ib++) {
        int iF = idx[ib];
        gr->SetPoint(ib, ib + shift, bestVal[stat][iF]);
        gr->SetPointError(ib, 0., 0., std::max(errLo[stat][iF], 0.), std::max(errHi[stat][iF], 0.));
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
      for (int ib = 0; ib < nb; ib++) {
        grTruth->SetPoint(ib, ib, truth[names[idx[ib]]]);
        ymax = std::max(ymax, truth[names[idx[ib]]]);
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
